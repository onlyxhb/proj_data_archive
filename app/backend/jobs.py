from __future__ import annotations
from .h3_pipeline import project_h3
from .render_progress import render_owner, render_progress

import re
import secrets
import shutil
import threading
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from pathlib import Path
from typing import Any, Callable

from PIL import Image

from .ai_service import ai_service, ecom_fixed_style_active, is_product_only, is_talking_head
from . import vocal_detect
from .audio import audio_duration, cut_audio, detect_instrumental_spans, detect_silence_midpoints, detect_silences, pad_audio, plan_ecommerce, plan_local
from .comfy import (
    comfy_client, concat_ecom_segments, concat_music_mv_segments, concat_narrative_segments,
    concat_native_av_segments, concat_segments, concat_voiceover_segments,
    h3_generation_duration, trim_video_for_concat, trim_video_with_audio_for_concat,
)
from .h3_timing import (
    H3_CHAIN_CONTEXT_SECONDS,
    h3_chain_generation_seconds,
    h3_chain_sampler_duration,
    h3_chain_visible_duration,
)
from .runtime_limits import image_concurrency_mode, video_gate
from .shot_identity import (
    group_subject_refs,
    narrative_pov_mode,
    project_subject_names,
    shot_subject_selection,
    should_bind_subject_reference,
    storyboard_reference_order,
    storyboard_subject_budget,
    subject_signature,
    video_subject_refs,
    visible_subject_entries,
)
from .store import ensure_basic_image_slots, project_store


def _resolve_video_seed(record: dict[str, Any], legacy_seed: int | None) -> tuple[int | None, bool]:
    """Pick the noise seed for one shot / one e-commerce segment.

    ``seed_locked`` defaults to True so projects created before this option
    existed keep reproducing the exact take they always had: they fall back to
    ``legacy_seed`` (the historical hard-coded value), and ``None`` means "keep
    whatever fixed seed the workflow already carries".

    Unlocking rolls a fresh seed on every generation. The rolled value is
    written back to ``seed_value`` so switching the lock back on pins the take
    the user just liked instead of re-rolling again.
    """
    if bool(record.get("seed_locked", True)):
        value = record.get("seed_value")
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            return int(value), False
        return legacy_seed, False
    return secrets.randbelow(2 ** 63 - 1), True


class JobCancelled(RuntimeError):
    pass


class JobManager:
    # Remote-API work that may run in parallel with each other, with other
    # modules, and with other API jobs on the same project. Local ComfyUI video
    # generation is excluded because the GPU/workflow is a single shared resource.
    PARALLEL_API_KINDS = {
        "basic_image_slot", "basic_video_slot", "basic_video_optimize", "refresh_image",
        "ecommerce_grid", "ecommerce_prepare",
    }
    # 云端 API 任务（调用云端文本模型 / 云端生图，不占用本地 ComfyUI 显卡）：
    # 生成本地视频时也可以与它们并发运行，免去"生视频时其余操作全部排队"的卡顿。
    # 而真正占本地显卡的只有 ComfyUI 视频生成（video / ecommerce_video / basic_video_slot 等）。
    API_KINDS = {
        "analyze", "optimize", "prepare_video_prompts",
        "refresh_static_prompts", "narrative_rewrite", "ecommerce_prepare",
        "ecommerce_optimize", "basic_video_optimize",
        "ecommerce_grid", "basic_image_slot", "refresh_image",
        "storyboards", "basic_image", "same_style_optimize", "same_style_rewrite", "same_style_auto",
    }
    # 本地 ComfyUI 视频生成（占显卡）必须全局互斥：无论哪个项目，同一时间只跑一个，
    # 其余排队（前端显示"排队中"）。这些任务内部也用 video_gate 做一层硬互斥。
    VIDEO_KINDS = {
        "video", "ecommerce_video", "basic_video_slot", "concat", "ecommerce_replicate",
        "auto_pipeline", "ecommerce_auto", "same_style_video", "video_replicate",
        # 长篇剧情的整批生成不在这个 manager 里跑（它有自己的线程），但它同样占本地显卡：
        # 它跑的时候会往这里放一个"占位任务"，好让别的模块的视频任务乖乖显示"排队中"。
        "longstory_video",
        # 超清重塑同理：它跑在自己的 worker 里，靠 hold_video_slot 放一条 upscale_video 占位。
        # 这个 kind 必须列在这里，否则"有没有视频在跑"判定看不见它 ——
        # 别的模块的视频任务会被放行成"运行中"，其实只是卡在显存门外（用户看到过这个假运行）。
        "upscale_video",
        # 智能配音同理：它跑在独立的 tts worker 里，靠 hold_video_slot 放一条 tts_video 占位，
        # 不然配音在跑的时候别的模块会显示"运行中"（其实只是在门外等显存）。
        "tts_video",
    }
    # All local-ComfyUI workloads share the same GPU. MOSS is a local still-image
    # job, but it must enter this queue so the UI shows "排队中" instead of two
    # cards both claiming to run while one waits inside video_gate.
    LOCAL_GPU_KINDS = VIDEO_KINDS | {"moss_image"}

    def __init__(self) -> None:
        self._executor = ThreadPoolExecutor(max_workers=10, thread_name_prefix="shuziren")
        self._lock = threading.RLock()
        self._jobs: dict[str, dict[str, Any]] = {}
        self._stop_flags: dict[str, threading.Event] = {}
        self._queued: dict[str, list[tuple[str, Callable[[str], Any]]]] = {}
        self._scheduled: set[str] = set()
        self._start_waits: dict[str, Callable[[], str | None]] = {}
        # 用户点"取消"时要立刻跑的收尾动作（见 on_cancel / stop）。
        self._cancel_cleanups: dict[str, Callable[[], None]] = {}

    def on_cancel(self, job_id: str, cleanup: Callable[[], None]) -> None:
        """登记"用户一点停止就立刻跑"的收尾动作。

        有些任务在飞的那次网络请求要几十秒才返回（比如远程生四宫格），
        靠它自己发现取消再去复位"生成中"标记，界面会在这几十秒里一直灰着，
        看起来和卡死一模一样（2026-09-28 用户报的就是这个）。
        """
        with self._lock:
            self._cancel_cleanups[job_id] = cleanup

    @property
    def slot_kinds(self) -> set[str]:
        return self.PARALLEL_API_KINDS

    @staticmethod
    def _narrative_rewrite_conflict(left: str | None, right: str | None) -> bool:
        if not left or not right or left.endswith(":all") or right.endswith(":all"):
            return True
        try:
            left_group = int(left.rsplit(":", 1)[-1])
            right_group = int(right.rsplit(":", 1)[-1])
        except ValueError:
            return True
        return abs(left_group - right_group) <= 1

    def _dispatch_locked(self, job_id: str, work: Callable[[str], Any]) -> None:
        self._scheduled.add(job_id)
        self._executor.submit(self._run, job_id, work)

    def _waiting_locked(self, job_id: str) -> bool:
        wait_for = self._start_waits.get(job_id)
        if wait_for is None:
            return False
        # Readiness checks run under the queue lock and must use a read-only
        # snapshot without acquiring a project or canvas lock.
        message = wait_for()
        job = self._jobs[job_id]
        label = message or "任务排队中"
        if job["message"] != label:
            job.update(message=label, updated_at=time.time())
        return message is not None

    def submit(self, project_id: str, kind: str, work: Callable[[str], Any], tag: str | None = None,
               *, wait_for: Callable[[], str | None] | None = None) -> dict[str, Any]:
        with self._lock:
            active = [
                job for job in self._jobs.values()
                if job["project_id"] == project_id and job["status"] in {"queued", "running"}
            ]
            # A slot-style job (basic-image slot, basic-video slot, or prompt
            # optimize) may run in parallel with other slots of the same project,
            # but a second job targeting the exact same slot queues behind it.
            slot_kinds = self.slot_kinds
            same_resource_active = tag is not None and any(
                job.get("tag") == tag and job["status"] in {"queued", "running"}
                for job in self._jobs.values()
                if job["project_id"] == project_id
            )
            if kind == "narrative_rewrite" and same_resource_active:
                existing = next(
                    job for job in self._jobs.values()
                    if job["project_id"] == project_id and job.get("tag") == tag
                    and job["status"] in {"queued", "running"}
                )
                return deepcopy(existing)
            if kind == "storyboards":
                # Parallel storyboard jobs are allowed only across DIFFERENT
                # groups (their writes are merged atomically). A same-group job,
                # or a bulk "generate all" colliding with any storyboard job,
                # must queue so they never rewrite the same shots.
                storyboard_conflict = any(
                    job["kind"] == "storyboards" and job["status"] in {"queued", "running"}
                    and (job.get("tag") == "storyboards:all" or tag == "storyboards:all" or job.get("tag") == tag)
                    for job in self._jobs.values()
                    if job["project_id"] == project_id
                )
                # storyboards 走云端生图 API、不占本地显卡，可与本地视频并发；
                # 只需避免同组/全量冲突导致同一批镜头被重复改写。
                concurrent_ok = not storyboard_conflict
            elif kind == "narrative_rewrite":
                rewrite_conflict = any(
                    job["kind"] == "narrative_rewrite"
                    and self._narrative_rewrite_conflict(tag, job.get("tag"))
                    for job in active
                )
                concurrent_ok = not rewrite_conflict and all(
                    job["kind"] in slot_kinds or job["kind"] == "narrative_rewrite"
                    for job in active
                )
            elif kind in self.API_KINDS:
                # 云端 API 任务（提示词优化 / 分析 / 生图）可与本地视频并发：只在"同一资源"
                # （同 tag）重复时才排队，
                # 否则立即派发，让用户生成视频时仍能继续优化提示词或分析。
                concurrent_ok = not same_resource_active
            elif kind in self.LOCAL_GPU_KINDS:
                # 本地视频占显卡，全局互斥：只要任意项目有视频在跑或排队，就排队。
                global_video_active = any(
                    job["kind"] in self.LOCAL_GPU_KINDS
                    and job["status"] in {"queued", "running"}
                    for job in self._jobs.values()
                )
                concurrent_ok = not global_video_active
            else:
                per_slot_kind = kind in slot_kinds
                concurrent_ok = per_slot_kind and not same_resource_active and all(
                    job["kind"] in slot_kinds for job in active
                )
            job_id = uuid.uuid4().hex[:12]
            timestamp = time.time()
            job = {
                "id": job_id,
                "project_id": project_id,
                "kind": kind,
                "tag": tag,
                "status": "queued",
                "progress": 0,
                "message": "任务已创建",
                "error": "",
                "created_at": timestamp,
                "updated_at": timestamp,
            }
            self._jobs[job_id] = job
            self._stop_flags[job_id] = threading.Event()
            if wait_for is not None:
                self._start_waits[job_id] = wait_for
            # 本地视频需要全局互斥：即使同项目 active 为空，只要全局有视频在跑就必须排队
            # （否则不同项目视频会同时 dispatch、都显示"运行中"）。
            must_queue = kind in self.LOCAL_GPU_KINDS
            if wait_for is not None or ((active or must_queue) and not concurrent_ok):
                job["status"] = "queued"
                job["message"] = "任务排队中"
                self._queued.setdefault(project_id, []).append((job_id, work))
                if wait_for is not None or (must_queue and self._start_waits):
                    self._dequeue(project_id)
            else:
                self._dispatch_locked(job_id, work)
            return deepcopy(job)

    def _run(self, job_id: str, work: Callable[[str], Any]) -> None:
        project_id = None
        try:
            with self._lock:
                project_id = self._jobs[job_id]["project_id"]
                self._scheduled.discard(job_id)
                if self._stop_flags[job_id].is_set():
                    return
                if self._waiting_locked(job_id):
                    self._queued.setdefault(project_id, []).insert(0, (job_id, work))
                    return
                self._start_waits.pop(job_id, None)
                self._jobs[job_id].update({
                    "status": "running",
                    "message": "任务开始",
                    "updated_at": time.time(),
                })
            owner_token = render_owner.set((job_id, str(project_id or "")))
            try:
                result = work(job_id)
            finally:
                render_owner.reset(owner_token)
            if not self.stopped(job_id):
                self.update(job_id, status="complete", progress=100, message="任务完成", result=result)
        except Exception as exc:  # background boundary: persist useful error text
            if self.stopped(job_id):
                return
            traceback.print_exc()
            self.update(job_id, status="error", message="任务失败", error=str(exc))
        finally:
            # A failed or completed job must not leave the last sampler step
            # visible as an active render forever.
            render_progress.finish_owner(job_id)
            with self._lock:
                self._scheduled.discard(job_id)
                # 任务结束（正常 / 报错 / 取消）后收尾回调就作废了，别让它一直挂着。
                self._cancel_cleanups.pop(job_id, None)
                finished_job = self._jobs.get(job_id)
                was_local_gpu = finished_job is not None and finished_job.get("kind") in self.LOCAL_GPU_KINDS
            if was_local_gpu:
                # 本地视频是全局互斥资源：一个视频结束后必须唤醒"所有"有排队视频的项目，
                # 否则跨项目排队的视频永远无人 dispatch。
                for pid in list(self._queued.keys()):
                    self._dequeue(pid)
            elif project_id:
                self._dequeue(project_id)

    def _dequeue(self, project_id: str) -> None:
        """Start the next queued job for a project once its predecessor finishes."""
        with self._lock:
            queue = self._queued.get(project_id)
            if not queue:
                return
            index = 0
            while index < len(queue):
                next_job_id, next_work = queue[index]
                job = self._jobs.get(next_job_id)
                if job is None or job.get("status") != "queued":
                    queue.pop(index)
                    continue
                if self._stop_flags[next_job_id].is_set():
                    job.update({"status": "cancelled", "message": "任务已停止", "error": ""})
                    queue.pop(index)
                    continue
                if self._waiting_locked(next_job_id):
                    index += 1
                    continue
                active = [
                    other for other in self._jobs.values()
                    if other["project_id"] == project_id and other["id"] != next_job_id
                    and (other["status"] == "running" or other["id"] in self._scheduled)
                ]
                if job["kind"] == "narrative_rewrite":
                    blocked = any(
                        other["kind"] != "narrative_rewrite"
                        or self._narrative_rewrite_conflict(job.get("tag"), other.get("tag"))
                        for other in active
                    )
                elif job["kind"] == "storyboards":
                    # 云端生图不占显卡、可与视频并发，但同组/全量分镜不能同时改写同一批镜头。
                    blocked = any(
                        other["kind"] == "storyboards"
                        and (other.get("tag") == "storyboards:all"
                             or job.get("tag") == "storyboards:all"
                             or other.get("tag") == job.get("tag"))
                        for other in active
                    )
                elif job["kind"] in self.LOCAL_GPU_KINDS:
                    # 本地视频全局互斥：任意项目另有视频"正在运行 / 已调度"才排队。
                    # 注意不能把"排队中(queued)的视频"也算阻塞，否则排队视频互相卡死，
                    # 永远轮不到第一个启动。
                    blocked = any(
                        other["kind"] in self.LOCAL_GPU_KINDS
                        and other["id"] != job["id"]
                        and (other["status"] == "running" or other["id"] in self._scheduled)
                        for other in self._jobs.values()
                    )
                elif job["kind"] in self.API_KINDS:
                    # 云端 API 任务（提示词优化 / 分析 / 生图）不占本地显卡，
                    # 可与其他任何任务并发，不被视频阻塞。
                    blocked = False
                else:
                    # Parallel API jobs (image / LLM) may run alongside other
                    # parallel API jobs and other modules' work. Only genuinely
                    # exclusive workloads (local video generation) block.
                    if job["kind"] in self.slot_kinds:
                        exclusive = [
                            other for other in active
                            if other["kind"] not in self.slot_kinds
                        ]
                        blocked = bool(exclusive)
                    else:
                        blocked = bool(active)
                if blocked:
                    index += 1
                    continue
                queue.pop(index)
                self._dispatch_locked(next_job_id, next_work)
                return

    def recheck_waiting(self, project_id: str) -> None:
        with self._lock:
            if any(job_id in self._start_waits for job_id, _ in self._queued.get(project_id, ())):
                self._dequeue(project_id)

    def update(self, job_id: str, **changes: Any) -> None:
        with self._lock:
            job = self._jobs[job_id]
            job.update(changes)
            job["updated_at"] = time.time()

    def progress(self, job_id: str, progress: float, message: str) -> None:
        self.checkpoint(job_id)
        self.update(job_id, progress=max(0, min(100, round(progress, 1))), message=message)

    def get(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            if job_id not in self._jobs:
                raise KeyError("任务不存在或服务已重启")
            return deepcopy(self._jobs[job_id])

    def stop(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            if job_id not in self._jobs:
                raise KeyError("任务不存在")
            self._stop_flags[job_id].set()
            if self._jobs[job_id]["status"] in {"queued", "running"}:
                self._jobs[job_id].update({
                    "status": "cancelled",
                    "message": "任务已停止",
                    "error": "",
                    "updated_at": time.time(),
                })
            snapshot = deepcopy(self._jobs[job_id])
            if self._start_waits.pop(job_id, None) is not None:
                project_id = snapshot['project_id']
                self._queued[project_id] = [item for item in self._queued.get(project_id, ()) if item[0] != job_id]
            cleanup = self._cancel_cleanups.pop(job_id, None)
        # 收尾回调放在锁外跑：它会读写项目文件，不能占着任务锁。
        if cleanup is not None:
            try:
                cleanup()
            except Exception:  # noqa: BLE001 - 取消已经生效，收尾失败不该把"停止"接口打挂
                traceback.print_exc()
        render_progress.finish_owner(job_id)
        return snapshot

    def stopped(self, job_id: str) -> bool:
        event = self._stop_flags.get(job_id)
        return bool(event and event.is_set())

    def checkpoint(self, job_id: str) -> None:
        if self.stopped(job_id):
            raise JobCancelled("用户已停止任务")

    def has_active(self, project_id: str) -> bool:
        with self._lock:
            return any(
                job["project_id"] == project_id and job["status"] in {"queued", "running"}
                for job in self._jobs.values()
            )

    def active(self) -> list[dict[str, Any]]:
        """当前排队 / 运行中的任务，供"生成队列"统一展示（长篇剧情那边也看这一份）。"""
        with self._lock:
            jobs = [
                {
                    "id": job_id,
                    "project_id": job.get("project_id"),
                    "kind": job.get("kind"),
                    "tag": job.get("tag"),
                    "status": job.get("status"),
                    "progress": job.get("progress") or 0,
                    "message": job.get("message") or "",
                    # 占位任务（长篇剧情）不带项目名，队列里靠这个字段显示
                    "name": job.get("name") or "",
                }
                for job_id, job in self._jobs.items()
                if job.get("status") in {"queued", "running"}
            ]
        jobs.sort(key=lambda item: item["status"] != "running")   # 运行中的排前面
        return jobs

    def hold_video_slot(self, project_id: str, name: str = "", *, kind: str = "longstory_video",
                        message: str = "长篇剧情生成中（占用显卡）") -> "_VideoSlotHold":
        """让"不在这个 manager 里跑"的本地视频任务（长篇剧情整批生成、超清重塑）也占住全局视频名额。

        它期间提交的视频任务（六模块生成 / 一键全自动 / 一键同款 / 基础视频）会被判成
        "排队中"（真实原因就是它们在等显卡），而不是先被放行成"运行中"再卡在显存门外。
        返回的句柄用完必须 release()（用 with 也行），异常路径也要放掉。
        """
        job_id = f"{kind}:{project_id}"
        with self._lock:
            self._jobs[job_id] = {
                "id": job_id, "project_id": project_id, "kind": kind,
                "tag": None, "status": "running", "progress": 0.0,
                "message": message, "error": "", "name": name,
            }
        return _VideoSlotHold(self, job_id)

    def release_video_slot(self, job_id: str) -> None:
        with self._lock:
            job = self._jobs.pop(job_id, None)
        if job is None:
            return
        # 名额空出来了：把所有"排队中的视频"都唤醒试一次（和视频任务跑完时的逻辑一致）
        for project_id in list(self._queued.keys()):
            self._dequeue(project_id)

    def has_active_video(self, project_id: str) -> bool:
        with self._lock:
            return any(job["project_id"] == project_id and job["kind"] in self.VIDEO_KINDS
                       and job["status"] in {"queued", "running"} for job in self._jobs.values())


job_manager = JobManager()
storyboard_file_lock = threading.RLock()


class _VideoSlotHold:
    """`JobManager.hold_video_slot()` 的句柄：重复 release 也不会出错。"""

    def __init__(self, manager: JobManager, job_id: str) -> None:
        self._manager = manager
        self._job_id = job_id
        self._released = False

    def release(self) -> None:
        if self._released:
            return
        self._released = True
        self._manager.release_video_slot(self._job_id)

    def __enter__(self) -> "_VideoSlotHold":
        return self

    def __exit__(self, *_: Any) -> None:
        self.release()


def analyze_work(project_id: str) -> Callable[[str], dict[str, Any]]:
    def work(job_id: str) -> dict[str, Any]:
        project = project_store.load(project_id)
        project_dir = project_store.project_dir(project_id)
        audio_info = project.get("audio") or {}
        audio_path = project_dir / str(audio_info.get("path") or "")
        if not audio_path.exists():
            raise ValueError("请先上传 MP3/WAV 旁白")
        if not str(project.get("script") or "").strip():
            raise ValueError("请先填写脚本文案")
        job_manager.progress(job_id, 8, "正在读取音频时长与真实停顿")
        duration = audio_duration(audio_path)
        pauses, silences = detect_silences(audio_path, duration)
        job_manager.checkpoint(job_id)
        project["audio_duration"] = duration
        # Persist the local audio result before any remote LLM call so a model
        # timeout, malformed response, or power loss never discards this work.
        # 只写回这条时长：整份 save 会把任务开始到现在（音频分析也可能几秒）用户在界面上
        # 做的其它改动覆盖掉。
        project_store.update(
            project_id, lambda current: current.update({"audio_duration": duration}),
        )
        style_summary = str(project.get("style_reference_summary") or "").strip()
        style_reference = project.get("style_reference")
        if style_reference:
            style_path = project_dir / str(style_reference)
            if style_path.is_file():
                job_manager.progress(job_id, 20, "正在提取画风参考的色调与材质（不复制背景内容）")
                try:
                    style_summary = ai_service.describe_style_reference(style_path)
                    job_manager.checkpoint(job_id)
                    project["style_reference_summary"] = style_summary
                    # 同一条纪律：这一步刚跑了视觉模型（十几秒），整份 save 会把期间用户的
                    # 改名/改脚本/换音频覆盖掉 —— 只写回这一条风格指纹。
                    project_store.update(
                        project_id,
                        lambda current: current.update({"style_reference_summary": style_summary}),
                    )
                except JobCancelled:
                    raise
                except Exception:
                    # Style analysis is an enhancement; a temporary visual-model
                    # failure must not discard the audio timeline.
                    style_summary = str(project.get("style_description") or "")
        # 音乐MV：先用 Demucs 把人声轨分离出来，拿到"第一个真正开口的时间点"。
        # 检测只是增强，失败时不影响拆镜（会退回拆镜前的行为）。
        mv_vocal_analysis: dict[str, Any] | None = None
        if project.get("module_type") == "music_mv":
            job_manager.progress(job_id, 26, "正在分离人声，识别歌曲前奏/间奏位置")
            try:
                mv_vocal_analysis = vocal_detect.analyze(audio_path, duration, cache_dir=project_dir)
            except Exception:
                mv_vocal_analysis = None
            job_manager.checkpoint(job_id)
        detected_onset = vocal_detect.onset_seconds(mv_vocal_analysis)
        job_manager.progress(job_id, 30, "正在按停顿和句义拆分镜头")
        # 多主体：把"起了名字的主体"（名字+别名）和它们的主体图一起交给拆分里的那次判定，
        # 让模型看着整份脚本逐镜归因（"你/我/主公"到底指谁）。没有多主体时这两个都是空的，
        # 判定过程与以前完全一致。
        roster = visible_subject_entries(project)
        roster_images = [
            project_dir / str(entry["image"]) for entry in roster
            if (project_dir / str(entry["image"])).is_file()
        ][:4]
        global_prompt, shots = ai_service.enrich_plan(
            project["script"], duration, pauses,
            project.get("style_mode", "live_action"),
            project.get("style_description", ""),
            style_summary,
            project.get("module_type", "interactive_avatar"),
            project.get("subject_description", ""),
            pov_mode=(
                project.get("module_type") == "narrative_comic"
                and project.get("narrative_pov_mode") is True
            ),
            subject_names=[str(entry["name"]) for entry in roster],
            subject_roster=roster,
            subject_images=roster_images,
            **(
                {
                    "mv_vocal_start_second": project.get("mv_vocal_start_second"),
                    "detected_onset": detected_onset,
                    "instrumental_spans": (mv_vocal_analysis or {}).get("instrumental_spans"),
                }
                if project.get("module_type") == "music_mv" else {}
            ),
            silences=silences,
        )
        job_manager.checkpoint(job_id)
        # 归因成功才记指纹：以后用户改名字/别名/加主体 → 指纹变化 → 自动忽略旧归因，回落逐字匹配。
        if any("matched_subjects" in shot for shot in shots):
            project["subject_attribution_key"] = subject_signature(project)
        # 重拆镜头不应抹掉用户逐镜关闭的"内置模板"选择：按镜头序号继承回来。
        previous_template_off = {
            int(shot["index"]): {
                "prompt": str(shot.get("video_prompt") or ""),
                "edited": bool(shot.get("video_prompt_user_edited")),
            }
            for shot in project.get("shots") or []
            if shot.get("index") is not None and shot.get("builtin_template_off")
        }
        for shot in shots:
            carry = previous_template_off.get(int(shot.get("index") or 0))
            if not carry:
                continue
            shot["builtin_template_off"] = True
            # A rebuilt plan emits an empty video_prompt. When the user had
            # turned the built-in template off and written their own motion
            # prompt, that text is the only record of their intent, so it must
            # survive a re-analysis instead of being silently discarded.
            if not str(shot.get("video_prompt") or "").strip() and carry["prompt"].strip():
                shot["video_prompt"] = carry["prompt"]
                shot["video_prompt_user_edited"] = True
        # 逐镜"固定种子"开关同理：重拆镜头只换分镜内容，不能把用户钉住的
        # 种子锁丢回默认，否则用户会发现每拆一次就白锁了。
        previous_seed_state = {
            int(shot["index"]): (bool(shot.get("seed_locked", True)), shot.get("seed_value"))
            for shot in project.get("shots") or []
            if shot.get("index") is not None
        }
        for shot in shots:
            state = previous_seed_state.get(int(shot.get("index") or 0))
            if not state:
                continue
            shot["seed_locked"] = state[0]
            if state[1] is not None:
                shot["seed_value"] = state[1]
        project["global_prompt"] = global_prompt
        project["shots"] = shots
        if project.get("module_type") == "music_mv":
            # 合并三种判定：① music_base 已按检测到的人声起点切出的前奏镜头；
            # ② 用户填了"起唱时间"时，起唱之前的前奏镜头按规则标闭口；
            # ③ 人声分离结果里本镜几乎没有人声（间奏/尾奏）时标闭口。
            # 只取并集，绝不把已判定的前奏/间奏镜头清回跟唱。
            for shot in shots:
                try:
                    st = float(shot.get("start") or 0.0)
                    en = float(shot.get("end") or (st + float(shot.get("duration") or 0.0)))
                except (TypeError, ValueError):
                    st, en = 0.0, 0.0
                prelude = (
                    en <= int(project["mv_vocal_start_second"]) - 1
                    if project.get("mv_vocal_start_second") is not None else False
                )
                by_audio = (
                    vocal_detect.is_instrumental_shot(mv_vocal_analysis, st, en)
                    if mv_vocal_analysis else False
                )
                shot["mv_instrumental"] = bool(shot.get("mv_instrumental") or prelude or by_audio)
            # 记下这次的分析结果，方便界面/排查看到"自动识别到的起唱秒数"。
            project["mv_vocal_onset_detected"] = detected_onset
            project["mv_vocal_analysis_source"] = str((mv_vocal_analysis or {}).get("source") or "")
        project["storyboard_groups"] = [
            {
                "index": offset // 4 + 1,
                "shot_indices": [shot["index"] for shot in shots[offset:offset + 4]],
                "sheet": None,
                "status": "pending",
                "error": "",
            }
            for offset in range(0, len(shots), 4)
        ]
        project["generation"].update({
            "state": "idle", "message": "拆镜完成，等待生成四宫格",
            "completed": 0, "total": len(shots), "active_shot": None,
        })
        project["final_video"] = None
        project["status"] = "planned"
        project["step"] = 2
        # 同 prepare_video_prompts_work：拆镜也要跑几十秒，期间用户可能改了项目名/脚本/换了音频或参考图。
        # 只合并"这次拆镜产出的字段"，别把开头那份旧快照整份写回去覆盖用户的新改动。
        # （注意 shots / storyboard_groups 是拆镜的产物，按设计整体替换。）
        def merge_plan(current: dict[str, Any]) -> None:
            current["shots"] = project.get("shots") or []
            current["storyboard_groups"] = project.get("storyboard_groups") or []
            current["global_prompt"] = project.get("global_prompt")
            current["generation"] = project.get("generation") or {}
            current["final_video"] = None
            current["status"] = project["status"]
            current["step"] = project["step"]
            if project.get("style_reference_summary"):
                current["style_reference_summary"] = project["style_reference_summary"]

        project_store.update(project_id, merge_plan)
        job_manager.progress(job_id, 100, f"已生成 {len(shots)} 个镜头")
        return {"shots": len(shots), "duration": duration, "pauses": len(pauses)}
    return work


_prepared_ref_lock = threading.RLock()


def _prepared_image_reference(path: Path, project_dir: Path) -> Path:
    """参考图尺寸保护：超大图先压到「长边 ≤2048、总像素 ≤2.4MP」再上传给生图接口。

    2026-10-01：用户"测试姜维"用的是 2736×1536（5.0+6.6MB）的参考图，同一时段另一个项目
    用的是 1672×941 / 836×470（1~2MB）：前者每张出图 5~8 分钟，后者 50~80 秒。
    规则与 H3 视频那条链共用（ref_images，只缩不放、不裁切），小图原样直通，
    原图一个字节都不动 —— 只是给接口的那一份换成压缩副本（缓存在 assets/_prepared/）。
    """
    try:
        from .ref_images import needs_shrink, target_size

        with Image.open(path) as image:
            width, height = image.size
        if not needs_shrink(width, height):
            return path
        stat = path.stat()
        fingerprint = f"{path}|{stat.st_size}|{stat.st_mtime_ns}|{width}x{height}"
        key = uuid.uuid5(uuid.NAMESPACE_URL, fingerprint).hex[:16]
        target = project_dir / "assets" / "_prepared" / f"{key}.jpg"
        if target.is_file():
            return target
        with _prepared_ref_lock:
            if target.is_file():
                return target
            size = target_size(width, height)
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_suffix(".jpg.part")
            with Image.open(path) as image:
                image.convert("RGB").resize(size, Image.LANCZOS).save(
                    temporary, "JPEG", quality=92, optimize=True,
                )
            temporary.replace(target)
        return target
    except Exception:
        # 压缩只是提速手段；出任何问题都退回原图，绝不因为压缩把出图搞失败。
        return path


def _storyboard_reference_plan(
    project: dict[str, Any],
    project_dir: Path,
    shots: list[dict[str, Any]] | None = None,
) -> tuple[list[Path], list[tuple[str, int]]]:
    """这一组四宫格要挂的参考图 + "第几张图是哪位主体"的对应表。

    返回 (paths, subject_map)：
      * paths 直接交给生图 API，顺序 = 基础参考图（画风/主体）→ 本组点名的多主体图；
      * subject_map 是 [(名字, 第几张图)]，提示词里的编号必须照它写 —— 两边共用同一份
        计算，模型看到的图和文字才不会对错人（图对了、视频又不对，根源就在这里）。
    """
    paths: list[Path] = []
    pov = narrative_pov_mode(project)
    for field in storyboard_reference_order(project):
        if pov and field == "character_reference":
            continue
        value = project.get(field)
        if value:
            path = project_dir / str(value)
            if path.exists():
                paths.append(_prepared_image_reference(path, project_dir))
    number_by_path = {str(path.resolve()): position + 1 for position, path in enumerate(paths)}
    subject_map: list[tuple[str, int]] = []
    # 多主体只在旁白漫剧里追加参考图；别的模块即使（异常地）带上这些字段也不受影响。
    if shots and project.get("module_type") == "narrative_comic":
        budget = storyboard_subject_budget(len(paths), ai_service.image_reference_limit())
        for name, relative in group_subject_refs(project, shots, limit=budget):
            candidate = project_dir / relative
            if not candidate.is_file():
                continue
            candidate = _prepared_image_reference(candidate, project_dir)
            key = str(candidate.resolve())
            number = number_by_path.get(key)
            if number is None:
                paths.append(candidate)
                number = len(paths)
                number_by_path[key] = number
            subject_map.append((name, number))
    return paths, subject_map


def _video_references(project: dict[str, Any], shot: dict[str, Any], project_dir: Path) -> list[Path]:
    """Use the storyboard as Picture 1 and one clear identity image as Picture 2."""
    storyboard = project_dir / str(shot.get("image") or "")
    paths = [storyboard] if storyboard.is_file() else []
    if project.get("module_type") == "music_mv" and shot.get("mv_instrumental"):
        return paths
    # 旁白漫剧的多主体（2026-10-01）：这一镜的文案点名了哪几位主体，就挂哪几张图
    #（<Picture 2> 起，最多 8 张，加上分镜图共 9 张）。
    # 一个名字都没点到才回落到原来"按主角身份绑定"的逻辑，老项目行为完全不变。
    named_refs = video_subject_refs(project, shot, project_dir, limit=8)
    subject_paths = [
        path for _name, path in named_refs
        if all(path.resolve() != existing.resolve() for existing in paths)
    ]
    if subject_paths:
        return paths + subject_paths
    # 第三步用户手动勾过"本镜挂哪几位主体"时以用户为准：勾了空 = 这一镜只挂分镜图，
    # 不再回落到"自动绑主角"那条老兜底（否则用户取消了勾选又被自动加回来）。
    if project.get("module_type") == "narrative_comic" and shot_subject_selection(shot) is not None:
        return paths
    identity_value = None
    if not narrative_pov_mode(project) and should_bind_subject_reference(project, shot):
        identity_value = shot.get("subject_reference") or project.get("character_reference")
    if identity_value:
        identity = project_dir / str(identity_value)
        if identity.is_file() and all(identity.resolve() != item.resolve() for item in paths):
            paths.append(identity)
    return paths


def _single_storyboard_reference_rules(project: dict[str, Any]) -> str:
    pieces: list[str] = []
    illustration_mode = str(project.get("style_mode") or "live_action") == "illustration"
    narrative = project.get("module_type") == "narrative_comic"
    pov = narrative_pov_mode(project)
    style_first = bool(project.get("style_reference"))
    character_number = 2 if style_first else 1
    style_number = 1 if style_first else (2 if project.get("character_reference") else 1)
    if pov and project.get("style_reference"):
        style_number = 1
    user_style = str(project.get("style_description") or "").strip()
    if illustration_mode:
        _render_mode = (
            "The BACKGROUND / environment is an illustrated/drawn medium that strictly follows the user's overall style. It may be 3D, semi-realistic, "
            "painterly or stylized as the user specifies, and must NOT be forced back to a flat 2D anime/manga look. "
            f"USER-DEFINED STYLE (ground truth): {user_style}."
            if user_style else
            "The BACKGROUND is an illustrated / hand-drawn editorial style (a drawn medium, not a real photograph), following the style reference's palette and medium; "
            "photographs, cinematic CG, hyperreal painting, photo collage and realistic photo cutouts are not allowed for the BACKGROUND."
        )
        pieces.append("NON-NEGOTIABLE BACKGROUND MODE: " + _render_mode)
    else:
        pieces.append(
            "NON-NEGOTIABLE BACKGROUND MODE: a real photographed live-action environment with natural photographic depth, lighting, shadows and material realism; "
            "the background is a real scene, not a drawn one."
        )
    if project.get("character_reference") and not pov:
        pieces.append((
            f"Reference image {character_number} is the ONLY non-negotiable SUBJECT AND RENDERING-STYLE authority. The subject is exactly the character in this reference "
            "(an IP mascot / cartoon figure / 3D / painted character stays exactly that; a photographic person stays photographic). "
            + (
                "Preserve the persistent narrative subject's identity or defining form, face geometry, hair, body proportions, silhouette, colors, materials, identifying features and its exact wardrobe/equipment design shown in the reference; "
                "do not redesign or recolor it. "
                if narrative else
                "Preserve the subject's design, shape, proportions, colors, materials and identifying features. "
            )
            + "Do NOT humanize it into a real person, do NOT turn it into a real photographic human with photographic skin, and do NOT redraw it as a different flat 2D illustration. "
            "Discard only the reference's pose, background, props, text, layout and composition; the 写实/插画 style toggle controls ONLY the background/environment, never the subject's own style."
        ))
    if pov:
        pieces.append(
            "STRICT FIRST-PERSON POV MODE: the camera is the narrative protagonist's eyes and physical viewpoint. "
            "Never show the protagonist's face, head, hair, back, rear view, shoulder silhouette, portrait, reflection or third-person body. "
            "Only show the protagonist's hands, forearms or a small body part when an action requires it; omitting the body entirely is also valid. "
            "Other people, animals or named subjects visible in the scene may appear normally and may look toward the viewpoint. "
            "Keep an eye-level subjective perspective and do not turn every panel into an empty environment shot. "
            "No protagonist identity image is attached or authoritative in this mode."
        )
    if project.get("style_reference"):
        pieces.append(
            f"Reference image {style_number} is the highest-priority VISUAL-STYLE authority for the BACKGROUND: closely preserve its luminance range, dark/light ratio, "
            "dominant colors, saturation, contrast, white balance, lighting, materials, illustration/photography blend, graphic shapes and editorial mood. "
            + ("For illustration mode, its drawn treatment governs the BACKGROUND." if illustration_mode else "For live-action mode, match its photographic realism for the BACKGROUND; never turn it into a 2D drawing.")
            + " "
            "Ignore browser chrome, UI panels, captions, subtitles and watermarks visible in the reference. A dark vivid reference must not become pale, white, low-contrast or Morandi. "
            "Replace its literal background, objects, text and composition with a new content-specific scene."
        )
    # 客观像素统计（不依赖模型）作为硬性色板锁定，写入生图提示词，避免模型不认参考图时跑偏。
    _style_evidence = str(project.get("style_reference_summary") or "").strip()
    if _style_evidence.startswith("客观图像统计"):
        _tone_lock = _style_evidence.split("；视觉模型补充", 1)[0]
        pieces.append(
            "HARD COLOR/TONE LOCK (ground truth, must not deviate): "
            + _tone_lock
        )
    if narrative and illustration_mode:
        pieces.append(
            "FINAL BACKGROUND CHECK: the result's BACKGROUND must be an illustrated/drawn medium (not a photograph, live-action film still, 3D/CG render or hyperreal painting); "
            "the SUBJECT keeps its own reference style and is NOT forced into illustration if the reference is photographic, and is NOT forced into photorealism if the reference is a cartoon."
        )
    return " ".join(pieces)


def _content_safety_failure(exc: Exception) -> bool:
    message = str(exc).lower()
    markers = (
        "content security", "safety audit", "safety review", "sensitive content",
        "内容安全", "安全审查", "安全审核", "内容审核", "敏感内容",
    )
    return any(marker in message for marker in markers)


def _generate_storyboard_image(
    project: dict[str, Any],
    prompt: str,
    destination: Path,
    references: list[Path],
    aspect_ratio: str,
    concurrency_mode: str = "normal",
) -> Path:
    """Submit exactly once; paid audit failures must never trigger hidden retries."""
    with image_concurrency_mode(concurrency_mode):
        return ai_service.generate_image(prompt, destination, references, aspect_ratio)


def refresh_static_prompts_work(
    project_id: str,
    shot_indices: list[int] | None = None,
) -> Callable[[str], dict[str, Any]]:
    def work(job_id: str) -> dict[str, Any]:
        project = project_store.load(project_id)
        project_dir = project_store.project_dir(project_id)
        style_reference = project.get("style_reference")
        if style_reference:
            style_path = project_dir / str(style_reference)
            if style_path.is_file():
                job_manager.progress(job_id, 8, "正在提取画风指纹（不复制参考图内容）")
                project["style_reference_summary"] = ai_service.describe_style_reference(style_path)
                job_manager.checkpoint(job_id)
                summary = str(project["style_reference_summary"])
                project_store.update(
                    project_id, lambda current: current.update({"style_reference_summary": summary}),
                )
        rewrite_message = (
            "正在整组重构漫剧提示词（非相邻组并发、相邻组排队）"
            if project.get("module_type") == "narrative_comic"
            else "正在并发重写静态分镜提示词"
        )
        job_manager.progress(job_id, 20, rewrite_message)
        completed = ai_service.refresh_static_prompts(project, shot_indices)
        job_manager.checkpoint(job_id)
        if completed == 0:
            raise RuntimeError("没有成功生成静态分镜提示词，请检查企业 API 配置")
        selected = {int(value) for value in (shot_indices or [])}
        generated_by_index = {
            int(shot["index"]): shot for shot in project.get("shots") or []
            if not selected or int(shot["index"]) in selected
        }

        def merge_rewrite(current: dict[str, Any]) -> None:
            dependent_fields = (
                "title", "static_prompt", "static_prompt_format", "video_prompt",
                "video_prompt_user_edited", "video_prompt_inference_failed", "optimized_prompt",
                "optimized_prompt_source", "video_prompt_h3", "video_prompt_h3_source", "prompt_error",
            )
            for shot in current.get("shots") or []:
                generated = generated_by_index.get(int(shot["index"]))
                if not generated:
                    continue
                for field in dependent_fields:
                    if field in generated:
                        shot[field] = generated[field]
            current["step"] = 2
            current["status"] = "planned"
            current["generation"].update({
                "state": "idle",
                "message": "静态提示词已更新；请选择整组或单格重新生成图片",
                "active_shot": None,
            })

        project_store.update(project_id, merge_rewrite)
        job_manager.progress(job_id, 100, f"已重写 {completed} 个静态分镜提示词")
        return {"rewritten": completed}
    return work


def storyboard_work(project_id: str, only_group: int | None = None,
                    skip_imported: bool = False) -> Callable[[str], dict[str, Any]]:
    def work(job_id: str) -> dict[str, Any]:
        project = project_store.load(project_id)
        project_dir = project_store.project_dir(project_id)
        shots = project.get("shots") or []
        if not shots:
            raise ValueError("请先完成 AI 拆镜")
        style_reference = project.get("style_reference")
        if style_reference:
            style_path = project_dir / str(style_reference)
            current_summary = str(project.get("style_reference_summary") or "").strip()
            if style_path.is_file() and not current_summary.startswith("客观图像统计"):
                # Repair projects created before deterministic style evidence
                # was introduced, including summaries that inverted dark/vivid
                # references into pale or low-saturation prose.
                project["style_reference_summary"] = ai_service.objective_style_reference(style_path)
                project_store.save(project)
        groups = []
        for offset in range(0, len(shots), 4):
            index = offset // 4 + 1
            groups.append({
                "index": index,
                "shot_indices": [shot["index"] for shot in shots[offset:offset + 4]],
                "sheet": None,
                "status": "pending",
                "error": "",
            })
        previous = {group["index"]: group for group in project.get("storyboard_groups") or []}
        for group in groups:
            if group["index"] in previous:
                group.update(previous[group["index"]])
        # 2026-10-04：用户手动导入的本地四宫格，默认不再被"生成全部"覆盖。
        # 一键全自动和手动「生成全部四宫格」都走 skip_imported=True；单组「重新生成本组」
        # 不受影响（前端会先二次确认，用户点过就按用户说的覆盖那一组）。
        skipped_imported: list[int] = []
        targets: list[dict[str, Any]] = []
        for group in groups:
            if only_group is not None and int(group["index"]) != int(only_group):
                continue
            if (skip_imported and str(group.get("sheet_source") or "") == "import"
                    and group.get("sheet")):
                skipped_imported.append(int(group["index"]))
                continue
            targets.append(group)
        # 任务开始时的版本快照：写回前再比一次，用户在任务跑的过程中导入/换过/单格重做过的组，
        # 一律跳过不覆盖（2026-10-04 用户报的"导入的四宫格被后台任务覆盖"就是缺了这道闸）。
        revision_by_index = {int(shot["index"]): int(shot.get("image_revision") or 0) for shot in shots}
        guard = {
            int(group["index"]): {
                "revision": int(group.get("image_revision") or 0),
                "source": str(group.get("sheet_source") or ""),
                "shots": {
                    int(index): revision_by_index.get(int(index), 0)
                    for index in group.get("shot_indices") or []
                },
            }
            for group in targets
        }
        # 上次任务被强杀留下的临时图：进任务先清掉，别越堆越多。
        for stale in (project_dir / "storyboards").glob(".pending_*.jpg"):
            try:
                stale.unlink()
            except OSError:
                pass
        project_store.update(project_id, lambda p: p.update({"storyboard_groups": groups}))
        completed = 0
        failures: list[str] = []
        skipped: list[int] = []
        completed_lock = threading.RLock()

        # 这个任务真正标记过 running 的组。收尾时只复位这几组，
        # 免得把别的任务（比如用户取消后立刻重开的那次）刚标上的 running 一起清掉。
        started_groups: set[int] = set()

        def mark_running(group_index: int) -> None:
            started_groups.add(group_index)
            def mutator(p: dict[str, Any]) -> None:
                for g in p.get("storyboard_groups") or []:
                    if int(g["index"]) == group_index:
                        g["status"] = "running"
                        g["error"] = ""
            project_store.update(project_id, mutator)

        def release_running_groups() -> None:
            """收尾：任务无论因为取消 / 报错 / 正常结束，都不许把组留在 "running"。

            留着的后果（2026-09-28 用户报的 bug）：前端「生成全部四宫格」
            「重新生成本组」「导入本地四宫格」以及整张拖拽框全部灰着，永远点不动。
            「重生四宫格」的组本来就有 sheet，所以别处那个"按缺 sheet 补回"的自愈
            认不出来它，只能在这里按状态复位。
            """
            if not started_groups:
                return
            # 先只读地看一眼：这一轮正常跑完时这里什么都不用改，
            # 就别白白多写一次盘（不必要地推高 revision / 改 updated_at）。
            current = project_store.load(project_id)
            if not any(
                int(g["index"]) in started_groups and g.get("status") == "running"
                for g in current.get("storyboard_groups") or []
            ):
                return
            def mutator(p: dict[str, Any]) -> None:
                for g in p.get("storyboard_groups") or []:
                    if int(g["index"]) in started_groups and g.get("status") == "running":
                        g["status"] = "complete" if g.get("sheet") else "pending"
                        g["error"] = ""
            project_store.update(project_id, mutator)

        # 一点"停止"就立刻收掉"生成中"，不用等在飞的那次生图请求返回
        #（远程生图可能要几十秒，等它回来界面已经灰了很久了）。
        job_manager.on_cancel(job_id, release_running_groups)

        def mark_error(group_index: int, message: str) -> None:
            def mutator(p: dict[str, Any]) -> None:
                for g in p.get("storyboard_groups") or []:
                    if int(g["index"]) == group_index:
                        g["status"] = "error"
                        g["error"] = message
            project_store.update(project_id, mutator)

        def generate_group(group: dict[str, Any]) -> int:
            nonlocal completed
            if job_manager.stopped(job_id):
                raise RuntimeError("用户已停止生图")
            group_index = int(group["index"])
            mark_running(group_index)
            group_shots = [next(shot for shot in shots if shot["index"] == index) for index in group["shot_indices"]]
            # 多主体：这一组点名的主体图跟着一起挂，并把"第几张图是谁"写进提示词。
            refs, subject_map = _storyboard_reference_plan(project, project_dir, group_shots)
            prompt = ai_service.storyboard_sheet_prompt(project, group_shots, subject_map)
            sheet_rel = f'storyboards/group_{group_index:03d}.jpg'
            sheet_path = project_dir / sheet_rel
            # 先生成到临时文件，**确认这一组没被用户改过**才落盘覆盖正式文件
            # （否则用户在任务跑的过程中导入/换过的图会被无声抹掉，2026-10-04 用户报的 bug）。
            pending_path = project_dir / "storyboards" / f".pending_{group_index:03d}_{job_id}.jpg"
            _generate_storyboard_image(
                project,
                prompt,
                pending_path,
                refs,
                str(project.get("generation", {}).get("aspect") or "1:1"),
                "bulk" if only_group is None else "normal",
            )
            job_manager.checkpoint(job_id)

            def not_replaced_by_user() -> bool:
                """任务开始后这一组（或它的任一镜头）有没有被外部改过。"""
                snapshot = guard.get(group_index) or {}
                current = project_store.load(project_id)
                current_group = next(
                    (item for item in current.get("storyboard_groups") or []
                     if int(item["index"]) == group_index), None,
                )
                if current_group is None:
                    return False
                if int(current_group.get("image_revision") or 0) != int(snapshot.get("revision") or 0):
                    return False
                if str(current_group.get("sheet_source") or "") != str(snapshot.get("source") or ""):
                    return False
                current_shots = {int(shot["index"]): shot for shot in current.get("shots") or []}
                for index, revision in (snapshot.get("shots") or {}).items():
                    shot = current_shots.get(int(index))
                    if shot is None or int(shot.get("image_revision") or 0) != int(revision):
                        return False
                return True

            if not not_replaced_by_user():
                try:
                    pending_path.unlink()
                except OSError:
                    pass
                def restore_skipped(p: dict[str, Any]) -> None:
                    for g in p.get("storyboard_groups") or []:
                        if int(g["index"]) == group_index and g.get("status") == "running":
                            g["status"] = "complete" if g.get("sheet") else "pending"
                            g["error"] = ""
                project_store.update(project_id, restore_skipped)
                with completed_lock:
                    skipped.append(group_index)
                    job_manager.progress(
                        job_id,
                        (completed + len(skipped)) / max(1, len(targets)) * 100,
                        f"第 {group_index} 组在生成期间被你手动改过（导入/换图），已跳过不覆盖；"
                        f"已完成 {completed}/{len(targets)}",
                    )
                return group_index

            # Do not crop a provider's single full-frame image into four false
            # storyboards. Validate before touching any saved sheet or shot.
            if narrative_pov_mode(project):
                ai_service.validate_storyboard_sheet(pending_path)
            sheet_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(pending_path, sheet_path)
            try:
                pending_path.unlink()
            except OSError:
                pass
            ai_service.neutralize_unused_panels(sheet_path, len(group_shots))
            outputs = [
                project_dir / "shots" / f'shot_{shot["index"]:03d}' / "storyboard.jpg"
                for shot in group_shots
            ]
            ai_service.split_sheet(sheet_path, outputs)
            shot_paths = {
                int(shot["index"]): output.relative_to(project_dir).as_posix()
                for shot, output in zip(group_shots, outputs)
            }

            def finalize(p: dict[str, Any]) -> None:
                for g in p.get("storyboard_groups") or []:
                    if int(g["index"]) == group_index:
                        g["sheet"] = sheet_rel
                        g["status"] = "complete"
                        g["error"] = ""
                        g["image_revision"] = int(g.get("image_revision", 0)) + 1
                for s in p.get("shots") or []:
                    if int(s["index"]) in shot_paths:
                        s["image"] = shot_paths[int(s["index"])]
                        s["video_prompt"] = ""
                        s["video_prompt_user_edited"] = False
                        s["optimized_prompt"] = ""
                        s["video"] = None
                        s["video_stale"] = True
                        s["status"] = "pending"
                        s["error"] = ""
                        s["image_revision"] = int(s.get("image_revision", 0)) + 1
                p["final_video"] = None
                p["final_video_stale"] = True
                p["step"] = max(int(p.get("step", 1)), 2)
                p["status"] = "storyboard_ready"
            project_store.update(project_id, finalize)
            with completed_lock:
                completed += 1
                job_manager.progress(
                    job_id,
                    completed / max(1, len(targets)) * 100,
                    f"并发生成四宫格完成 {completed}/{len(targets)}",
                )
            return group_index

        worker_limit = 24 if only_group is None else 1
        submit_message = (
            f"已提交 {len(targets)} 组四宫格（默认 16 组、最高 24 组自适应并发）"
            if only_group is None else f"已提交第 {only_group} 组四宫格"
        )
        if skipped_imported:
            submit_message += f"；已跳过 {len(skipped_imported)} 组你导入的本地四宫格（第 {'、'.join(map(str, skipped_imported))} 组）"
        job_manager.progress(
            job_id, 3, submit_message,
        )
        try:
            with ThreadPoolExecutor(
                max_workers=min(worker_limit, max(1, len(targets))), thread_name_prefix="storyboard-groups",
            ) as pool:
                future_map = {pool.submit(generate_group, group): group for group in targets}
                for future in as_completed(future_map):
                    group = future_map[future]
                    try:
                        future.result()
                    except Exception as exc:
                        if job_manager.stopped(job_id):
                            continue
                        mark_error(int(group["index"]), str(exc))
                        failures.append(f'第 {group["index"]} 组：{exc}')
        finally:
            # 用户取消时，正在跑的那组会在 checkpoint 处抛 JobCancelled，
            # 既不走 finalize 也不走 mark_error —— 不在这里复位就永远停在 running。
            release_running_groups()
        if completed == 0 and failures:
            raise RuntimeError(f"全部四宫格生成失败：{'；'.join(failures)}")
        return {
            "groups": len(targets),
            "completed": completed,
            "failed": len(failures),
            "errors": failures,
            "skipped": skipped,
            "skipped_imported": skipped_imported,
        }
    return work


def prepare_video_prompts_work(
    project_id: str,
    force: bool = False,
    shot_indices: list[int] | None = None,
    include_official: bool = True,
) -> Callable[[str], dict[str, Any]]:
    def work(job_id: str) -> dict[str, Any]:
        project = project_store.load(project_id)
        shots = project.get("shots") or []
        if not shots or any(not shot.get("image") for shot in shots):
            raise ValueError("请先生成并确认全部静态分镜图")
        selected = {int(value) for value in (shot_indices or [])}
        target_count = sum(1 for shot in shots if not selected or int(shot["index"]) in selected)
        if target_count == 0:
            raise ValueError("没有匹配的镜头可重生提示词")
        before_prompts = {
            int(shot["index"]): (
                str(shot.get("video_prompt") or ""),
                str(shot.get("optimized_prompt") or ""),
            )
            for shot in shots
            if not selected or int(shot["index"]) in selected
        }
        narrative_visual_inputs = {}
        visual_report = {"processed": 0, "failed": []}
        if project.get("module_type") == "narrative_comic":
            from . import narrative_visual
            def visual_input(owner, shot):
                return (narrative_visual.source_key(owner, shot, project_store.project_dir(project_id)),
                        str(shot.get("subject_reference_mode") or "auto"),
                        repr(shot.get("subject_selection")), repr(shot.get("subject_reference_overrides")),
                        str(shot.get("video_prompt") or ""), bool(shot.get("video_prompt_user_edited")))
            narrative_visual_inputs = {int(shot["index"]): visual_input(project, shot) for shot in shots
                                       if not selected or int(shot["index"]) in selected}
            before_visual = {int(shot["index"]): deepcopy(shot.get(narrative_visual.FIELD)) for shot in shots}
            job_manager.progress(job_id, 3, "正在按分镜图识别可见主体（最多4路并发）")
            visual_report = narrative_visual.prepare(
                project, project_store.project_dir(project_id), ai_service.chat,
                shot_indices=shot_indices, force=force,
                check=lambda: job_manager.checkpoint(job_id),
                progress=lambda done,total: job_manager.progress(job_id, 3+done/max(1,total)*10, f"主体图像识别 {done}/{total}"),
            )
            # Rebuild only the identity envelope; retain editable Chinese and
            # its English action cache. Never reuse an envelope with old refs.
            for shot in shots:
                if before_visual.get(int(shot["index"])) != shot.get(narrative_visual.FIELD):
                    shot["optimized_prompt"] = ""
                    shot["optimized_prompt_source"] = ""
        job_manager.progress(
            job_id, 15,
            (
                f"正在为所选 {target_count} 个镜头流水生成中文并转为官方英文"
                if selected and include_official else
                "正在逐镜流水生成中文动作并转为官方英文"
                if include_official else
                f"正在为所选 {target_count} 个镜头重写中文动作提示词"
                if selected else
                "正在根据新分镜重写中文动作提示词"
            ),
        )
        ai_service.prepare_video_prompts(
            project, force=force, shot_indices=shot_indices,
            project_dir=project_store.project_dir(project_id),
            include_official=include_official,
        )
        job_manager.checkpoint(job_id)
        target_shots = [
            shot for shot in shots
            if not selected or int(shot["index"]) in selected
        ]
        official_failures = [
            int(shot["index"])
            for shot in target_shots
            if include_official and not str(shot.get("optimized_prompt") or "").strip()
        ]
        invalidated = 0
        for shot in shots:
            previous = before_prompts.get(int(shot["index"]))
            if previous is None:
                continue
            current = (
                str(shot.get("video_prompt") or ""),
                str(shot.get("optimized_prompt") or ""),
            )
            if current == previous:
                continue
            if shot.get("video") or shot.get("concat_video") or shot.get("status") == "complete":
                invalidated += 1
            shot.update({
                "video": None,
                "concat_video": None,
                "audio_segment": None,
                "prompt_id": None,
                "video_stale": True,
                "status": "pending",
                "error": "",
            })
        if invalidated:
            project["final_video"] = None
            project["final_video_stale"] = True
        project["step"] = 3
        project["status"] = "video_prompts_partial" if official_failures else "video_prompts_ready"
        message = (
            f"中文动作已生成；{len(official_failures)}/{target_count} 条官方英文失败（镜头 {'、'.join(map(str, official_failures))}），请重试失败镜头"
            if official_failures else
            f"所选 {target_count} 个镜头的中文与官方英文已按来源重生；{invalidated} 个旧视频等待重做"
            if selected and include_official else
            f"中文动作与官方英文已按镜头流水生成；{invalidated} 个旧视频等待重做"
            if include_official else "中文动作已重写，请确认后手动优化英文格式"
        )
        if visual_report["failed"]:
            message += "；主体识别失败的镜头暂不自动绑定，请重试：" + "、".join(map(str, sorted(visual_report["failed"])))
        # 2026-10-02（用户报的"换了图过一会又变回旧分镜"）：这里以前是"整份 save(project)"，
        # 把任务开头读到的**旧快照**写回。
        # 而这个任务要跑几十秒，期间用户换了别的镜头图片 / 改了文案，都会被旧快照覆盖。
        # 现在改成"只合并本任务负责的字段"：提示词、视频状态、进度；**绝不碰别的地方**
        # （尤其是 shot.image、user 手改的其他镜头、项目名/脚本等）。
        owned_fields = (
            "video_prompt", "video_prompt_user_edited", "video_prompt_h3", "video_prompt_h3_source",
            "optimized_prompt", "optimized_prompt_source", "video_prompt_inference_failed",
            "h3_fallback", "prompt_error", "video", "concat_video", "audio_segment", "prompt_id",
            "video_stale", "status", "error",
        ) + (("visual_subject_match",) if project.get("module_type") == "narrative_comic" else ())
        prepared_by_index = {int(shot["index"]): shot for shot in shots}
        # 只合并"这次任务真的重写过提示词"的镜头：其余镜头（包括用户在任务运行期间
        # 手动改过的其它镜头）一律不碰，避免又一次"旧快照覆盖新改动"。
        changed_indices = {
            index for index, previous in before_prompts.items()
            if (
                str(prepared_by_index.get(index, {}).get("video_prompt") or ""),
                str(prepared_by_index.get(index, {}).get("optimized_prompt") or ""),
            ) != previous
        }
        if narrative_visual_inputs:
            changed_indices |= {int(shot["index"]) for shot in shots
                                if int(shot["index"]) in narrative_visual_inputs
                                and before_visual.get(int(shot["index"])) != shot.get("visual_subject_match")}

        skipped_visual = []
        def merge_prepared(current: dict[str, Any]) -> None:
            for target_shot in current.get("shots") or []:
                index = int(target_shot.get("index") or 0)
                if index not in changed_indices:
                    continue
                if index in narrative_visual_inputs and visual_input(current, target_shot) != narrative_visual_inputs[index]:
                    # A replacement frame/ref or a newer manual choice wins.
                    # Do not merge the old recognition or prompts over it.
                    skipped_visual.append(index)
                    continue
                source = prepared_by_index.get(index)
                if source is None:
                    continue
                for field in owned_fields:
                    if field in source:
                        target_shot[field] = source[field]
            if skipped_visual and set(skipped_visual) == changed_indices:
                current.setdefault("generation", {}).update({
                    "state": "idle", "active_shot": None,
                    "message": "素材或手动设置已更新，本次旧结果未覆盖，请重生相应镜头提示词",
                })
                return
            current["step"] = 3
            current["status"] = project["status"]
            if not skipped_visual:
                current["final_video"] = project.get("final_video")
                current["final_video_stale"] = project.get("final_video_stale")
            elif any(index not in skipped_visual and prepared_by_index[index].get("video_stale") for index in changed_indices):
                current["final_video"] = None
                current["final_video_stale"] = True
            current.setdefault("generation", {}).update({
                "state": "idle", "message": message, "total": target_count,
                "completed": sum(
                    1 for shot in current.get("shots") or []
                    if shot.get("status") == "complete" and shot.get("video")
                ),
                "active_shot": None,
            })

        project_store.update(project_id, merge_prepared)
        return {
            "prepared": target_count,
            "official_failed": official_failures,
            "invalidated_videos": invalidated,
            **({"visual_subject_failed": visual_report["failed"]} if project.get("module_type") == "narrative_comic" else {}),
            **({"skipped_changed_shots": skipped_visual} if skipped_visual else {}),
        }
    return work


AUTO_SUBTITLE_TIMEOUT_SECONDS = 1800.0


def _auto_subtitle_burn(project_id: str, job_id: str, progress: float = 97.0) -> dict[str, Any]:
    """一键全自动勾选了"自动上字幕"时的收尾：识别 → 用保存的样式烧录硬字幕。

    字幕服务自己会抢 runtime_limits.video_gate，所以这里只负责提交它、等它跑完，
    期间照常用主任务的进度和"停止任务"检查，避免卡住时用户点不动。
    """
    from .subtitle_service import load_style
    from .subtitle_service import manager as subtitle_manager

    project = project_store.load(project_id)
    script = str(project.get("script") or project.get("relay_script") or "")
    if not script.strip():
        raise RuntimeError("自动上字幕失败：这个项目没有可用的文案")

    job_manager.progress(job_id, progress, "一键全自动：正在识别字幕（本地 whisper）")
    # 不写死语种：文案是中文就 zh、英文文案自动走 en（以前写死 zh，英文项目整段错位）。
    created = subtitle_manager.submit({"project_id": project_id, "script": script})
    subtitle_id = str(created.get("id") or "")
    if not subtitle_id:
        raise RuntimeError("自动上字幕失败：字幕任务没有创建成功")

    def wait_for(message: str) -> dict[str, Any]:
        deadline = time.time() + AUTO_SUBTITLE_TIMEOUT_SECONDS
        while True:
            job_manager.checkpoint(job_id)
            current = subtitle_manager.get(subtitle_id)
            status = str(current.get("status") or "")
            if status in {"complete", "error"}:
                return current
            if time.time() > deadline:
                raise RuntimeError(f"自动上字幕超时（{message}）")
            time.sleep(2.0)

    recognized = wait_for("字幕识别")
    if str(recognized.get("status")) == "error":
        raise RuntimeError(f"自动上字幕失败：{recognized.get('error') or recognized.get('message') or '识别失败'}")

    style = load_style()
    job_manager.progress(job_id, min(99.5, progress + 1.5), "一键全自动：正在烧录硬字幕")
    subtitle_manager.burn(subtitle_id, {"style": style, "font": style.get("font")})
    burned = wait_for("硬字幕烧录")
    if str(burned.get("status")) == "error" or not burned.get("burned"):
        raise RuntimeError(f"自动上字幕烧录失败：{burned.get('error') or burned.get('message') or '烧录失败'}")
    return {"subtitle_job": subtitle_id, "burned": burned.get("burned")}


def auto_pipeline_work(project_id: str, subtitle: bool = False) -> Callable[[str], dict[str, Any]]:
    """Run the complete avatar/comic pipeline with narrowly scoped retries.

    Storyboard retries are allowed only for content-safety failures and rebuild
    the failed group's static prompts before each retry. Video-prompt inference
    retries only shots that still have missing prompt output. Both stages allow
    two retries after the initial attempt. When ``subtitle`` is set the finished
    concatenated cut is also recognized and burned with the saved subtitle style.
    """
    def work(job_id: str) -> dict[str, Any]:
        project = project_store.load(project_id)
        if project.get("module_type") not in {"interactive_avatar", "narrative_comic", "music_mv"}:
            raise ValueError("一键全自动仅支持数字人、漫剧与音乐MV项目")

        job_manager.progress(job_id, 1, "一键全自动：正在分析音频并拆镜")
        analysis_result = analyze_work(project_id)(job_id)
        job_manager.checkpoint(job_id)

        job_manager.progress(job_id, 18, "一键全自动：正在生成全部静态分镜")
        storyboard_error: Exception | None = None
        try:
            # 2026-10-04：用户手动导入的本地四宫格不在一键全自动里重生 —— 否则后台任务
            # 会把用户手工换好的图一组组覆盖掉（用户当天报的 bug：导入的组全被换回 AI 图）。
            storyboard_result = storyboard_work(project_id, skip_imported=True)(job_id)
        except Exception as exc:
            storyboard_error = exc
            storyboard_result = {"groups": 0, "completed": 0, "failed": 0, "errors": [str(exc)]}

        def failed_groups() -> list[dict[str, Any]]:
            current = project_store.load(project_id)
            return sorted(
                [group for group in current.get("storyboard_groups") or [] if group.get("status") != "complete"],
                key=lambda group: int(group.get("index") or 0),
            )

        failures = failed_groups()
        if storyboard_error and not failures:
            raise storyboard_error
        storyboard_retries = 0
        while failures and storyboard_retries < 2:
            non_safety = [
                group for group in failures
                if not _content_safety_failure(RuntimeError(str(group.get("error") or storyboard_error or "")))
            ]
            if non_safety:
                details = "；".join(
                    f'第 {group.get("index")} 组：{group.get("error") or storyboard_error}' for group in non_safety
                )
                raise RuntimeError(f"分镜生成失败（非安全审核问题，不自动重试）：{details}")
            storyboard_retries += 1
            for group in failures:
                group_index = int(group["index"])
                shot_indices = [int(value) for value in group.get("shot_indices") or []]
                job_manager.progress(
                    job_id, 25 + storyboard_retries * 8,
                    f"安全审核失败：正在重构第 {group_index} 组提示词并进行第 {storyboard_retries} 次重试",
                )
                refresh_static_prompts_work(project_id, shot_indices)(job_id)
                try:
                    storyboard_work(project_id, group_index)(job_id)
                except Exception:
                    # storyboard_work persists the precise group error. Inspect
                    # all groups after this retry before deciding whether to stop.
                    pass
                job_manager.checkpoint(job_id)
            failures = failed_groups()

        if failures:
            details = "；".join(
                f'第 {group.get("index")} 组：{group.get("error") or "安全审核失败"}' for group in failures
            )
            raise RuntimeError(f"分镜安全审核失败，重构本组提示词并重试 2 次后仍未通过：{details}")

        prompt_targets: list[int] | None = None
        prompt_retries = 0
        prompt_result: dict[str, Any] = {}
        while True:
            job_manager.progress(
                job_id, 55 + prompt_retries * 7,
                "一键全自动：正在生成视频提示词" if prompt_retries == 0
                else f"视频提示词推理失败：正在进行第 {prompt_retries} 次重试",
            )
            prompt_error: Exception | None = None
            try:
                prompt_result = prepare_video_prompts_work(
                    project_id,
                    force=prompt_retries > 0,
                    shot_indices=prompt_targets,
                    include_official=True,
                )(job_id)
            except Exception as exc:
                prompt_error = exc

            current = project_store.load(project_id)
            missing = [
                int(shot["index"])
                for shot in current.get("shots") or []
                if not str(shot.get("video_prompt") or "").strip()
                or not str(shot.get("optimized_prompt") or "").strip()
                or bool(shot.get("video_prompt_inference_failed"))
            ]
            if prompt_error and not missing:
                missing = prompt_targets or [int(shot["index"]) for shot in current.get("shots") or []]
            if not missing and prompt_error is None:
                break
            if prompt_retries >= 2:
                location = "、".join(str(index) for index in missing) or "未知镜头"
                detail = f"：{prompt_error}" if prompt_error else ""
                raise RuntimeError(f"镜头 {location} 的视频提示词推理重试 2 次后仍失败{detail}")
            prompt_targets = sorted(set(missing))
            prompt_retries += 1
            job_manager.checkpoint(job_id)

        job_manager.progress(job_id, 76, "一键全自动：正在按镜头序号生成视频，完成后自动拼接")
        video_result = video_work(project_id, concat_after=True)(job_id)
        subtitle_result = _auto_subtitle_burn(project_id, job_id) if subtitle else None
        return {
            "analysis": analysis_result,
            "storyboards": storyboard_result,
            "prompts": prompt_result,
            "video": video_result,
            "subtitle": subtitle_result,
            "storyboard_retries": storyboard_retries,
            "prompt_retries": prompt_retries,
        }
    return work


def ecommerce_auto_pipeline_work(
    project_id: str,
    subtitle: bool = False,
    grid_index: int | None = None,
) -> Callable[[str], dict[str, Any]]:
    """电商带货的一键全自动：四宫格 → 自动选一格 → 第三步成片 →（可选）上字幕。

    故意不走第四步批量复刻：复刻是"多张主图批量出片"，属于用户看过成片之后的
    加量操作，放进全自动只会白等一大段时间。
    """
    def work(job_id: str) -> dict[str, Any]:
        project = project_store.load(project_id)
        if project.get("module_type") != "ecommerce":
            raise ValueError("电商一键全自动仅支持电商带货项目")

        job_manager.progress(job_id, 5, "一键全自动：正在生成四宫格方案图")
        grid_result = ecommerce_grid_work(project_id)(job_id)
        job_manager.checkpoint(job_id)

        current = project_store.load(project_id)
        cells = [item for item in current.get("ecom_grid") or [] if str(item.get("path") or "").strip()]
        if not cells:
            raise RuntimeError("四宫格生成失败：没有可用的方案图")
        wanted = next(
            (item for item in cells if grid_index is not None and int(item.get("index") or 0) == int(grid_index)),
            None,
        )
        cell = wanted or secrets.choice(cells)
        index = int(cell.get("index") or 0)
        job_manager.progress(job_id, 28, f"一键全自动：自动选中第 {index} 格，正在拆分接力段")

        def select(record: dict[str, Any]) -> None:
            record.update({
                "ecom_selected_index": index,
                "ecom_selected_image": cell["path"],
                "step": 3,
                "status": "selected",
                "ecom_video": None,
                "ecom_segments": [],
            })
            record.setdefault("generation", {}).update({
                "state": "idle",
                "message": f"一键全自动：已自动选中第 {index} 格",
                "completed": 0, "total": 0, "active_shot": None,
            })
            if record.get("character_reference"):
                record["generation"]["h3"] = {**project_h3(record["generation"]), "two_pass": False}

        project_store.mutate(project_id, select)

        prepare_result = ecommerce_prepare_work(project_id)(job_id)
        job_manager.checkpoint(job_id)

        job_manager.progress(job_id, 45, "一键全自动：正在按分段生成视频，完成后自动拼接")
        video_result = ecommerce_video_work(project_id, None, True)(job_id)
        subtitle_result = _auto_subtitle_burn(project_id, job_id, progress=96.0) if subtitle else None
        return {
            "grid": grid_result,
            "grid_index": index,
            "prepare": prepare_result,
            "video": video_result,
            "subtitle": subtitle_result,
        }
    return work


def refresh_image_work(project_id: str, shot_index: int) -> Callable[[str], dict[str, Any]]:
    def work(job_id: str) -> dict[str, Any]:
        project = project_store.load(project_id)
        project_dir = project_store.project_dir(project_id)
        shot = next((item for item in project["shots"] if item["index"] == shot_index), None)
        if not shot:
            raise ValueError("镜头不存在")
        # 用户取消时要还原成"没在跑"的样子：以前直接 raise，status 就永远停在
        # image_running —— 缩略图上传和「重做这一格」跟着一起永远点不动。
        previous_status = str(shot.get("status") or "")
        if previous_status in {"image_running", "running", "queued"}:
            previous_status = "complete" if shot.get("video") else "pending"

        def restore_shot_status() -> None:
            def mutator(current: dict[str, Any]) -> None:
                target = next((item for item in current["shots"] if item["index"] == shot_index), None)
                if target is not None and target.get("status") == "image_running":
                    target["status"] = previous_status
                    target["error"] = ""
            project_store.mutate(project_id, mutator)

        # 同上：用户一点停止，这一格的"并发生图中"立刻收掉。
        job_manager.on_cancel(job_id, restore_shot_status)

        project_store.mutate(
            project_id,
            lambda current: next(item for item in current["shots"] if item["index"] == shot_index).update({
                "status": "image_running", "error": "",
            }),
        )
        # 多主体：单格重生也要把这一镜点名的主体图挂上，并在提示词里指明是第几张。
        single_refs, single_subject_map = _storyboard_reference_plan(project, project_dir, [shot])
        prompt = (
            "Generate one polished storyboard keyframe only, no collage, no border, no caption, no subtitle, no watermark. "
            f"{_single_storyboard_reference_rules(project)} "
            f"{ai_service.narrative_subject_clause(project, [shot], single_subject_map, single_panel=True)}"
            f"Global continuity: {project.get('global_prompt', '')} Shot content: "
            f"{ai_service.narrative_shot_render_prompt(project, shot) if project.get('module_type') == 'narrative_comic' else shot.get('static_prompt', '')}"
        )
        destination = project_dir / "shots" / f"shot_{shot_index:03d}" / "storyboard.jpg"
        relative_destination = destination.relative_to(project_dir).as_posix()
        try:
            _generate_storyboard_image(
                project,
                prompt,
                destination,
                single_refs,
                str(project.get("generation", {}).get("aspect") or "1:1"),
            )
            job_manager.checkpoint(job_id)
            group = next(
                (item for item in project.get("storyboard_groups") or [] if shot_index in item.get("shot_indices", [])),
                None,
            )
            with storyboard_file_lock:
                if group and group.get("sheet"):
                    sheet_path = project_dir / str(group["sheet"])
                    position = list(group.get("shot_indices") or []).index(shot_index)
                    ai_service.replace_sheet_cell(sheet_path, destination, position)

                def apply_result(current: dict[str, Any]) -> None:
                    current_shot = next(item for item in current["shots"] if item["index"] == shot_index)
                    current_shot["image"] = relative_destination
                    current_shot["video_prompt"] = ""
                    current_shot["video_prompt_user_edited"] = False
                    current_shot["optimized_prompt"] = ""
                    current_shot["optimized_prompt_source"] = ""
                    current_shot["video_prompt_h3"] = ""
                    current_shot["video_prompt_h3_source"] = ""
                    current_shot["video"] = None
                    current_shot["concat_video"] = None
                    current_shot["audio_segment"] = None
                    current_shot["video_stale"] = True
                    current_shot["status"] = "pending"
                    current_shot["error"] = ""
                    current_shot["attempts"] = int(current_shot.get("attempts", 0)) + 1
                    current_shot["image_revision"] = int(current_shot.get("image_revision", 0)) + 1
                    current["final_video"] = None
                    current["final_video_stale"] = True
                    current_group = next(
                        (item for item in current.get("storyboard_groups") or [] if shot_index in item.get("shot_indices", [])),
                        None,
                    )
                    if current_group:
                        current_group["status"] = "complete"
                        current_group["error"] = ""
                        current_group["image_revision"] = int(current_group.get("image_revision", 0)) + 1

                project_store.mutate(project_id, apply_result)
        except Exception as exc:
            if job_manager.stopped(job_id):
                restore_shot_status()
                raise
            def apply_error(current: dict[str, Any]) -> None:
                current_shot = next(item for item in current["shots"] if item["index"] == shot_index)
                current_shot["status"] = "image_error"
                current_shot["error"] = str(exc)

            project_store.mutate(project_id, apply_error)
            raise
        job_manager.progress(job_id, 100, f"镜头 {shot_index} 分镜已替换")
        return {"shot_index": shot_index, "image": relative_destination}
    return work


# 旁白漫剧专用「去人物」的固定提示词：只把主角从画面里拿掉，其余一律不动。
_REMOVE_PERSON_PROMPT = (
    "Edit the provided storyboard keyframe: remove the protagonist / main character from "
    "the frame completely, and rebuild the background that was behind them so the scene "
    "looks natural and complete. Keep everything else exactly as it is: the same "
    "environment and architecture, the same props in the same positions, the same "
    "lighting direction, colour palette, weather, time of day, composition, camera angle "
    "and lens. Distant crowd members may remain only as tiny unidentifiable background "
    "silhouettes with no visible face or body detail. Do not add any new person or "
    "creature; do not keep any identifiable face, body or clothing of the protagonist. "
    "No text, no caption, no border, no watermark. One single full-frame image, not a collage."
)


def remove_person_work(project_id: str, shot_index: int) -> Callable[[str], dict[str, Any]]:
    """旁白漫剧专用：把这一格重画成"纯场景"（去掉主角），并解除本镜的主角绑定。

    2026-09-29 用户需求：旁白讲的是别人或环境时，分镜图里却还有主角（第一步设了主角图），
    以前只能去生图模块重画、导回来、再重跑提示词。现在一键完成：
      * 用固定提示词把主角从画面里去掉（场景、光线、构图、道具都保住）；
      * ``person_removed = True`` → 中文提示词改按"纯环境镜头"那一支写（英文是从中文翻的，跟着走）；
      * ``subject_reference_mode = "none"`` → 第三步不再绑主角身份图（界面上显示"不绑定"）；
      * 清空本镜中英文提示词与视频 → 回第三步点「重生所选镜头提示词」即可，与「重做这一格」一致。
    只被 narrative_comic 的接口调用，别的模块不经过这里。
    """
    def work(job_id: str) -> dict[str, Any]:
        project = project_store.load(project_id)
        if project.get("module_type") != "narrative_comic":
            raise ValueError("「去人物」只用于自动漫剧解说")
        project_dir = project_store.project_dir(project_id)
        shot = next((item for item in project["shots"] if item["index"] == shot_index), None)
        if not shot:
            raise ValueError("镜头不存在")
        if not shot.get("image"):
            raise ValueError("这一格还没有分镜图，先生成或导入分镜图再点「去人物」")
        current_image = project_dir / str(shot["image"])
        if not current_image.is_file():
            raise ValueError("这一格的分镜图文件不在，请先重新生成这一格")
        previous_status = str(shot.get("status") or "")
        if previous_status in {"image_running", "running", "queued"}:
            previous_status = "complete" if shot.get("video") else "pending"

        def restore_shot_status() -> None:
            def mutator(current: dict[str, Any]) -> None:
                target = next((item for item in current["shots"] if item["index"] == shot_index), None)
                if target is not None and target.get("status") == "image_running":
                    target["status"] = previous_status
                    target["error"] = ""
            project_store.mutate(project_id, mutator)

        job_manager.on_cancel(job_id, restore_shot_status)
        project_store.mutate(
            project_id,
            lambda current: next(item for item in current["shots"] if item["index"] == shot_index).update({
                "status": "image_running", "error": "",
            }),
        )
        prompt = (
            f"{_REMOVE_PERSON_PROMPT} "
            f"{_single_storyboard_reference_rules(project)} "
            f"Global continuity: {project.get('global_prompt', '')}"
        )
        destination = current_image
        relative_destination = destination.relative_to(project_dir).as_posix()
        try:
            _generate_storyboard_image(
                project,
                prompt,
                destination,
                [current_image],
                str(project.get("generation", {}).get("aspect") or "1:1"),
            )
            job_manager.checkpoint(job_id)
            group = next(
                (item for item in project.get("storyboard_groups") or [] if shot_index in item.get("shot_indices", [])),
                None,
            )
            with storyboard_file_lock:
                if group and group.get("sheet"):
                    sheet_path = project_dir / str(group["sheet"])
                    position = list(group.get("shot_indices") or []).index(shot_index)
                    ai_service.replace_sheet_cell(sheet_path, destination, position)

                def apply_result(current: dict[str, Any]) -> None:
                    current_shot = next(item for item in current["shots"] if item["index"] == shot_index)
                    current_shot["image"] = relative_destination
                    # 这一镜已经是纯场景：中文提示词按"纯环境镜头"写，身份绑定直接解掉。
                    current_shot["person_removed"] = True
                    current_shot["subject_reference_mode"] = "none"
                    current_shot["video_prompt"] = ""
                    current_shot["video_prompt_user_edited"] = False
                    current_shot["optimized_prompt"] = ""
                    current_shot["optimized_prompt_source"] = ""
                    current_shot["video_prompt_h3"] = ""
                    current_shot["video_prompt_h3_source"] = ""
                    current_shot["video"] = None
                    current_shot["concat_video"] = None
                    current_shot["audio_segment"] = None
                    current_shot["video_stale"] = True
                    current_shot["status"] = "pending"
                    current_shot["error"] = ""
                    current_shot["attempts"] = int(current_shot.get("attempts", 0)) + 1
                    current_shot["image_revision"] = int(current_shot.get("image_revision", 0)) + 1
                    current["final_video"] = None
                    current["final_video_stale"] = True
                    current_group = next(
                        (item for item in current.get("storyboard_groups") or [] if shot_index in item.get("shot_indices", [])),
                        None,
                    )
                    if current_group:
                        current_group["status"] = "complete"
                        current_group["error"] = ""
                        current_group["image_revision"] = int(current_group.get("image_revision", 0)) + 1

                project_store.mutate(project_id, apply_result)
        except Exception as exc:
            if job_manager.stopped(job_id):
                restore_shot_status()
                raise
            def apply_error(current: dict[str, Any]) -> None:
                current_shot = next(item for item in current["shots"] if item["index"] == shot_index)
                current_shot["status"] = "image_error"
                current_shot["error"] = str(exc)

            project_store.mutate(project_id, apply_error)
            raise
        job_manager.progress(job_id, 100, f"镜头 {shot_index} 已去掉人物，改为纯场景")
        return {"shot_index": shot_index, "image": relative_destination}
    return work


def optimize_work(
    project_id: str,
    shot_index: int | None = None,
    shot_indices: list[int] | None = None,
) -> Callable[[str], dict[str, Any]]:
    def work(job_id: str) -> dict[str, Any]:
        project = project_store.load(project_id)
        selected_indices = {int(value) for value in (shot_indices or [])}
        targets = [
            shot for shot in project["shots"]
            if (
                shot["index"] == shot_index
                if shot_index is not None
                else not selected_indices or shot["index"] in selected_indices
            )
        ]
        if not targets:
            raise ValueError("没有可优化的镜头")
        completed = 0
        invalidated = 0
        failures: list[str] = []
        job_manager.progress(job_id, 3, f"已并发提交 {len(targets)} 个提示词优化任务")
        with ThreadPoolExecutor(max_workers=min(32, len(targets)), thread_name_prefix="h3-prompts") as pool:
            project_dir = project_store.project_dir(project_id)
            future_map = {
                pool.submit(ai_service.optimize_h3_prompt, project, shot, project_dir=project_dir): shot
                for shot in targets
            }
            for future in as_completed(future_map):
                shot = future_map[future]
                if job_manager.stopped(job_id):
                    for pending in future_map:
                        pending.cancel()
                    raise RuntimeError("用户已停止提示词优化")
                try:
                    previous_optimized = str(shot.get("optimized_prompt") or "")
                    optimized = future.result()
                    shot["optimized_prompt"] = optimized
                    shot["optimized_prompt_source"] = str(shot.get("video_prompt") or "")
                    shot["video_prompt_inference_failed"] = False
                    shot["prompt_error"] = ""
                    if optimized != previous_optimized:
                        if shot.get("video") or shot.get("concat_video") or shot.get("status") == "complete":
                            invalidated += 1
                        shot.update({
                            "video": None,
                            "concat_video": None,
                            "audio_segment": None,
                            "prompt_id": None,
                            "video_stale": True,
                            "status": "pending",
                        })
                        project["final_video"] = None
                        project["final_video_stale"] = True
                    job_manager.checkpoint(job_id)
                    shot["error"] = ""
                    completed += 1
                except JobCancelled:
                    for pending in future_map:
                        pending.cancel()
                    raise
                except Exception as exc:
                    shot["error"] = f"提示词优化失败：{exc}"
                    shot["prompt_error"] = shot["error"]
                    failures.append(f'镜头 {shot["index"]}: {exc}')
                project_store.save(project)
                done = completed + len(failures)
                job_manager.progress(job_id, done / len(targets) * 100, f"并发优化完成 {done}/{len(targets)}")
        if completed == 0:
            raise RuntimeError(f"全部提示词优化失败：{'；'.join(failures)}")
        project["step"] = max(int(project.get("step", 1)), 4)
        project["status"] = "prompts_ready" if not failures else "prompts_partial"
        project.setdefault("generation", {}).update({
            "state": "idle",
            "message": f"官方英文已更新；{invalidated} 个旧视频等待重做",
            "completed": sum(1 for shot in project.get("shots") or [] if shot.get("status") == "complete" and shot.get("video")),
            "active_shot": None,
        })
        project_store.save(project)
        return {
            "optimized": completed,
            "failed": len(failures),
            "invalidated_videos": invalidated,
            "errors": failures,
        }
    return work


def video_work(
    project_id: str,
    only_shot: int | None = None,
    shot_indices: list[int] | None = None,
    concat_after: bool = True,
) -> Callable[[str], dict[str, Any]]:
    def work(job_id: str) -> dict[str, Any]:
        project = project_store.load(project_id)
        project_dir = project_store.project_dir(project_id)
        audio_info = project.get("audio") or {}
        audio_source = project_dir / str(audio_info.get("path") or "")
        if not audio_source.exists():
            raise ValueError("项目音频不存在")
        narrative_mode = project.get("module_type") == "narrative_comic"
        generation = project["generation"]
        all_shots = project.get("shots") or []
        selected = {int(value) for value in (shot_indices or [])}
        targets = [
            shot for shot in all_shots
            if (
                (only_shot is not None and shot["index"] == only_shot)
                or (selected and shot["index"] in selected)
                or (only_shot is None and not selected and (shot.get("status") != "complete" or not shot.get("video")))
            )
        ]
        if not targets and all_shots:
            targets = []
        generation.update({
            "state": "running", "message": "从未完成镜头继续", "total": len(all_shots),
            "completed": sum(1 for shot in all_shots if shot.get("status") == "complete"),
        })
        project["status"] = "generating"
        project["step"] = max(int(project.get("step", 1)), 5)
        project_store.save(project)
        for position, shot in enumerate(targets):
            if job_manager.stopped(job_id):
                generation.update({"state": "interrupted", "message": "已停止，可稍后续跑", "active_shot": None})
                project_store.save(project)
                raise RuntimeError("用户已停止视频生成")
            if not shot.get("image"):
                raise ValueError(f'镜头 {shot["index"]} 尚未确认分镜图')
            references = _video_references(project, shot, project_dir)
            if not references:
                raise ValueError(f'镜头 {shot["index"]} 尚未确认分镜图')
            identity_bound = len(references) > 1
            prompt_has_identity_reference = "<Picture 2>" in str(shot.get("optimized_prompt") or "")
            prompt_matches_source = (
                str(shot.get("optimized_prompt_source") or "")
                == str(shot.get("video_prompt") or "")
            )
            if (
                (project.get("module_type") == "music_mv" and bool(shot.get("mv_instrumental")))
                or not shot.get("optimized_prompt")
                or not prompt_matches_source
                or prompt_has_identity_reference != identity_bound
            ):
                shot["optimized_prompt"] = ai_service.optimize_h3_prompt(
                    project, shot, identity_bound=identity_bound, project_dir=project_dir, use_llm=True,
                )
                shot["optimized_prompt_source"] = str(shot.get("video_prompt") or "")
                shot["video_prompt_inference_failed"] = False
                shot["prompt_error"] = ""
                job_manager.checkpoint(job_id)
            generation["active_shot"] = shot["index"]
            generation["message"] = f'正在生成镜头 {shot["index"]}/{len(all_shots)}'
            shot["status"] = "running"
            shot["error"] = ""
            project_store.save(project)
            job_manager.progress(
                job_id,
                generation["completed"] / max(1, len(all_shots)) * 92,
                generation["message"],
            )
            shot_dir = project_dir / "shots" / f'shot_{shot["index"]:03d}'
            final_duration = float(shot["duration"])
            generation_duration = h3_generation_duration(final_duration)
            shot_audio = comfy_client.prepare_shot_audio(project_dir, audio_source, shot)
            h3_audio = comfy_client.prepare_h3_audio(shot_audio, final_duration)
            shot_seed, seed_rolled = _resolve_video_seed(shot, None)
            try:
                with video_gate.slot():
                    output, prompt_id = comfy_client.generate(
                        prompt=shot["optimized_prompt"], images=references, audio=h3_audio,
                        duration=generation_duration, aspect=generation["aspect"],
                        resolution=generation["resolution"], steps=int(generation["steps"]),
                        lora_strength=float(generation.get("lora_strength", 1.0)),
                        video_quality=generation.get("video_quality") or "balanced",
                        style_lora=generation.get("style_lora"), h3=project_h3(generation),
                        progress=lambda message, idx=shot["index"]: job_manager.progress(
                            job_id,
                            (generation["completed"] + 0.35) / max(1, len(all_shots)) * 92,
                            f"镜头 {idx} · {message}",
                        ),
                        stop_requested=lambda: job_manager.stopped(job_id),
                        narrative_mode=narrative_mode,
                        silent_visual=project.get("module_type") == "music_mv" and bool(shot.get("mv_instrumental")),
                        seed=shot_seed,
                    )
                    video_gate.reward()
                job_manager.checkpoint(job_id)
                raw_destination = shot_dir / "video.mp4"
                raw_destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(output, raw_destination)
                concat_destination = shot_dir / "video_for_concat.mp4"
                if narrative_mode:
                    trim_video_with_audio_for_concat(raw_destination, final_duration, concat_destination,
                                                     start=float(shot.get("start") or 0.0))
                else:
                    trim_video_for_concat(raw_destination, final_duration, concat_destination,
                                          start=float(shot.get("start") or 0.0))
                shot["video"] = raw_destination.relative_to(project_dir).as_posix()
                shot["concat_video"] = concat_destination.relative_to(project_dir).as_posix()
                shot["audio_segment"] = shot_audio.relative_to(project_dir).as_posix()
                shot["prompt_id"] = prompt_id
                shot["video_stale"] = False
                shot["status"] = "complete"
                shot["attempts"] = int(shot.get("attempts", 0)) + 1
                if seed_rolled:
                    shot["seed_value"] = shot_seed
                generation["completed"] = sum(1 for item in all_shots if item.get("status") == "complete")
                project_store.save(project)
            except Exception as exc:
                if job_manager.stopped(job_id):
                    # 取消也要把这一镜的 running 收掉：否则第三步那一格永远显示
                    # "正在生成"，用户以为还在跑（2026-09-28，与四宫格同一类问题）。
                    shot["status"] = "complete" if shot.get("video") else "pending"
                    shot["error"] = ""
                    generation.update({
                        "state": "interrupted", "message": "已停止，可稍后续跑", "active_shot": None,
                    })
                    project_store.save(project)
                    raise
                shot["status"] = "error"
                shot["error"] = str(exc)
                generation.update({"state": "error", "message": f'镜头 {shot["index"]} 失败', "active_shot": None})
                project_store.save(project)
                raise
        generation["active_shot"] = None
        all_complete = bool(all_shots) and all(shot.get("status") == "complete" and shot.get("video") for shot in all_shots)
        if concat_after and all_complete:
            job_manager.progress(job_id, 94, "全部镜头完成，正在无缝拼接")
            final_path = project_dir / "final" / "final_video.mp4"
            videos: list[Path] = []
            audios: list[Path] = []
            for shot in all_shots:
                raw = project_dir / shot["video"]
                concat_rel = shot.get("concat_video") or f'shots/shot_{shot["index"]:03d}/video_for_concat.mp4'
                concat_path = project_dir / concat_rel
                if not concat_path.exists():
                    if narrative_mode:
                        trim_video_with_audio_for_concat(raw, float(shot["duration"]), concat_path,
                                                         start=float(shot.get("start") or 0.0))
                    else:
                        trim_video_for_concat(raw, float(shot["duration"]), concat_path,
                                              start=float(shot.get("start") or 0.0))
                shot["concat_video"] = concat_path.relative_to(project_dir).as_posix()
                audio_rel = shot.get("audio_segment") or f'shots/shot_{shot["index"]:03d}/audio.wav'
                audio_path = project_dir / audio_rel
                if not audio_path.exists():
                    audio_path = comfy_client.prepare_shot_audio(project_dir, audio_source, shot)
                shot["audio_segment"] = audio_path.relative_to(project_dir).as_posix()
                videos.append(concat_path)
                audios.append(audio_path)
            if narrative_mode:
                concat_narrative_segments(videos, audio_source, final_path)
            elif project.get("module_type") == "music_mv":
                concat_music_mv_segments(videos, audio_source, final_path)
            elif project.get("module_type") == "interactive_avatar":
                # 互动数字人：铺整条配音，避免按段切片的尾部静音把字切断。
                concat_voiceover_segments(videos, audio_source, final_path)
            else:
                concat_segments(videos, audios, final_path)
            job_manager.checkpoint(job_id)
            project["final_video"] = final_path.relative_to(project_dir).as_posix()
            project["final_video_stale"] = False
            project["final_revision"] = int(project.get("final_revision", 0)) + 1
            project["step"] = 6
            project["status"] = "complete"
            generation.update({"state": "complete", "message": "全部镜头与最终视频已完成", "completed": len(all_shots)})
        else:
            generation.update({"state": "idle", "message": "本次镜头生成完成"})
        project_store.save(project)
        return {"completed": generation["completed"], "final_video": project.get("final_video")}
    return work


def concat_work(project_id: str) -> Callable[[str], dict[str, Any]]:
    def work(job_id: str) -> dict[str, Any]:
        project = project_store.load(project_id)
        project_dir = project_store.project_dir(project_id)
        shots = project.get("shots") or []
        if not shots or any(not shot.get("video") for shot in shots):
            raise ValueError("仍有镜头未生成，暂时无法拼接")
        narrative_mode = project.get("module_type") == "narrative_comic"
        videos: list[Path] = []
        audios: list[Path] = []
        for position, shot in enumerate(shots):
            job_manager.progress(job_id, position / max(1, len(shots)) * 45, f'准备镜头 {shot["index"]}')
            raw = project_dir / shot["video"]
            concat_rel = shot.get("concat_video") or f'shots/shot_{shot["index"]:03d}/video_for_concat.mp4'
            concat_path = project_dir / concat_rel
            if not concat_path.exists():
                if narrative_mode:
                    trim_video_with_audio_for_concat(raw, float(shot["duration"]), concat_path,
                                                     start=float(shot.get("start") or 0.0))
                else:
                    trim_video_for_concat(raw, float(shot["duration"]), concat_path,
                                          start=float(shot.get("start") or 0.0))
                shot["concat_video"] = concat_path.relative_to(project_dir).as_posix()
            audio_rel = shot.get("audio_segment") or f'shots/shot_{shot["index"]:03d}/audio.wav'
            audio_path = project_dir / audio_rel
            if not audio_path.exists():
                source = project_dir / project["audio"]["path"]
                audio_path = comfy_client.prepare_shot_audio(project_dir, source, shot)
                shot["audio_segment"] = audio_path.relative_to(project_dir).as_posix()
            videos.append(concat_path)
            audios.append(audio_path)
        job_manager.progress(job_id, 55, "正在拼接视频和原始 PCM 音频")
        final_path = project_dir / "final" / "final_video.mp4"
        if narrative_mode:
            concat_narrative_segments(videos, project_dir / project["audio"]["path"], final_path)
        elif project.get("module_type") == "music_mv":
            concat_music_mv_segments(videos, project_dir / project["audio"]["path"], final_path)
        elif project.get("module_type") == "interactive_avatar":
            # 互动数字人：铺整条配音，避免按段切片的尾部静音把字切断。
            concat_voiceover_segments(videos, project_dir / project["audio"]["path"], final_path)
        else:
            concat_segments(videos, audios, final_path)
        job_manager.checkpoint(job_id)
        project["final_video"] = final_path.relative_to(project_dir).as_posix()
        project["final_video_stale"] = False
        project["final_revision"] = int(project.get("final_revision", 0)) + 1
        project["step"] = 6
        project["status"] = "complete"
        project["generation"].update({"state": "complete", "message": "最终视频拼接完成"})
        project_store.save(project)
        return {"final_video": project["final_video"]}
    return work


def _basic_video_slot_or_raise(project: dict[str, Any], mode: str, vslot: int) -> dict[str, Any]:
    if project.get("module_type") != "basic_video":
        raise ValueError("当前项目不是基础视频")
    mode_slots = (project.get("basic_video_slots") or {}).get(mode)
    if not isinstance(mode_slots, dict):
        raise ValueError("基础视频模式无效")
    slot = mode_slots.get(str(vslot))
    if not isinstance(slot, dict):
        raise ValueError("基础视频模块位置无效")
    return slot


def _patch_basic_video_slot(project: dict[str, Any], mode: str, vslot: int, **changes: Any) -> None:
    mode_slots = (project.get("basic_video_slots") or {}).setdefault(mode, {})
    slot = mode_slots.setdefault(str(vslot), {})
    slot.update(changes)


def basic_video_optimize_work(project_id: str, mode: str, vslot: int) -> Callable[[str], dict[str, Any]]:
    def work(job_id: str) -> dict[str, Any]:
        project = project_store.load(project_id)
        slot = _basic_video_slot_or_raise(project, mode, vslot)
        source = str(slot.get("prompt") or "").strip()
        if not source:
            raise ValueError("请先填写视频提示词")
        duration = float(slot.get("duration") or 5.0)
        if duration < 4 or duration > 15:
            raise ValueError("基础视频时长必须在 4–15 秒之间")
        image_slots = {
            int(item.get("slot") or 0)
            for item in (slot.get("references") or [])
            if isinstance(item, dict) and 1 <= int(item.get("slot") or 0) <= 4
        }
        audio_slots = {
            int(item.get("slot") or 0)
            for item in (slot.get("audios") or [])
            if isinstance(item, dict) and 1 <= int(item.get("slot") or 0) <= 4
        }
        required_slots = {
            "text_to_video": set(), "first_frame": {1}, "last_frame": {1},
            "first_last": {1, 2}, "multi_reference": set(),
        }
        if mode not in required_slots:
            raise ValueError("基础视频模式无效")
        if not required_slots[mode].issubset(image_slots):
            raise ValueError("请先上传当前模式所需的首帧或尾帧图片")
        if mode == "multi_reference" and not image_slots:
            raise ValueError("多参生视频至少需要一张参考图后再优化")
        image_count = len(image_slots) if mode == "multi_reference" else len(required_slots[mode])
        audio_count = len(audio_slots) if mode == "multi_reference" else 0
        job_manager.progress(job_id, 20, "正在转换为 MiniMax H3 官方英文格式")
        optimized = ai_service.optimize_basic_video_prompt(
            source, mode, duration=duration,
            image_count=image_count, audio_count=audio_count,
        )
        job_manager.checkpoint(job_id)
        project_store.update(
            project_id,
            lambda p: _patch_basic_video_slot(
                p, mode, vslot,
                optimized_prompt=optimized, optimized_source=source, error="",
            ),
        )
        job_manager.progress(job_id, 100, "MiniMax H3 官方英文提示词已生成")
        return {"optimized": True}
    return work


def basic_video_work(project_id: str, mode: str, vslot: int) -> Callable[[str], dict[str, Any]]:
    def work(job_id: str) -> dict[str, Any]:
        project = project_store.load(project_id)
        slot = _basic_video_slot_or_raise(project, mode, vslot)
        project_dir = project_store.project_dir(project_id)
        source = str(slot.get("prompt") or "").strip()
        if not source:
            raise ValueError("请先填写视频提示词")
        optimized = str(slot.get("optimized_prompt") or "").strip()
        optimized_source = str(slot.get("optimized_source") or "")
        prompt = optimized if optimized and optimized_source == source else source
        duration = float(slot.get("duration") or 5.0)
        if duration < 4 or duration > 15:
            raise ValueError("基础视频时长必须在 4–15 秒之间")
        image_items = sorted(
            (item for item in (slot.get("references") or []) if isinstance(item, dict)),
            key=lambda item: int(item.get("slot") or 0),
        )
        image_refs_by_slot = {
            int(item.get("slot") or 0): project_dir / str(item.get("path") or "")
            for item in image_items
        }
        image_refs_by_slot = {
            ref_slot: path for ref_slot, path in image_refs_by_slot.items() if 1 <= ref_slot <= 4 and path.is_file()
        }
        audio_refs = [
            project_dir / str(item.get("path") or "")
            for item in (slot.get("audios") or [])
            if isinstance(item, dict)
        ]
        audio_refs = [path for path in audio_refs if path.is_file()][:4]
        video_refs = [
            project_dir / str(item.get("path") or "")
            for item in (slot.get("videos") or [])
            if isinstance(item, dict)
        ]
        video_refs = [path for path in video_refs if path.is_file()][:3]
        required_images = {
            "text_to_video": 0, "first_frame": 1, "last_frame": 1,
            "first_last": 2, "multi_reference": 1,
        }
        if mode not in required_images:
            raise ValueError("基础视频模式无效")
        required_slots = {
            "text_to_video": [], "first_frame": [1], "last_frame": [1],
            "first_last": [1, 2], "multi_reference": [],
        }[mode]
        if any(ref_slot not in image_refs_by_slot for ref_slot in required_slots):
            raise ValueError("当前生成模式缺少所需参考图")
        if mode == "multi_reference":
            image_refs = [image_refs_by_slot[ref_slot] for ref_slot in sorted(image_refs_by_slot)][:4]
            if len(image_refs) < required_images[mode]:
                raise ValueError("多参生视频至少需要一张参考图")
        else:
            image_refs = [image_refs_by_slot[ref_slot] for ref_slot in required_slots]
            audio_refs = []
            video_refs = []
        project_store.update(
            project_id,
            lambda p: _patch_basic_video_slot(
                p, mode, vslot, generating=True, result=None, error="",
            ),
        )
        try:
            with video_gate.slot():
                output, prompt_id = comfy_client.generate_basic_video(
                    mode=mode, prompt=prompt, images=image_refs, reference_audios=audio_refs,
                    reference_videos=video_refs,
                    duration=duration,
                    aspect=str(project["generation"].get("aspect") or "16:9"),
                    resolution=str(project["generation"].get("resolution") or "480p"),
                    steps=int(project["generation"].get("steps") or 8),
                    lora_strength=float(project["generation"].get("lora_strength", 1.0)),
                    video_quality=project["generation"].get("video_quality") or "balanced",
                    style_lora=project["generation"].get("style_lora"), h3=project_h3(project["generation"]),
                    progress=lambda message: job_manager.progress(job_id, 45, message),
                    stop_requested=lambda: job_manager.stopped(job_id),
                )
                video_gate.reward()
            job_manager.checkpoint(job_id)
            destination = project_dir / "basic_results" / f"{mode}_{vslot}" / "video.mp4"
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(output, destination)
            relative = destination.relative_to(project_dir).as_posix()
            project_store.update(
                project_id,
                lambda p: _patch_basic_video_slot(
                    p, mode, vslot, result=relative, generating=False, error="", dirty=False,
                ),
            )
            project_store.update(
                project_id,
                lambda p: p.update({"basic_video_prompt_id": prompt_id}),
            )
            job_manager.progress(job_id, 100, "基础视频生成完成")
            return {"video": relative}
        except Exception as exc:
            message = "基础视频生成已停止" if job_manager.stopped(job_id) else str(exc)
            project_store.update(
                project_id,
                lambda p: _patch_basic_video_slot(
                    p, mode, vslot, generating=False, error=message,
                ),
            )
            raise
    return work


def basic_image_work(project_id: str) -> Callable[[str], dict[str, Any]]:
    def work(job_id: str) -> dict[str, Any]:
        project = project_store.load(project_id)
        if project.get("module_type") != "basic_image":
            raise ValueError("当前项目不是基础生图")
        prompt = str(project.get("basic_image_prompt") or "").strip()
        if not prompt:
            raise ValueError("请先填写生图提示词")
        project_dir = project_store.project_dir(project_id)
        references = [
            project_dir / str(item.get("path") or "")
            for item in (project.get("basic_image_references") or [])
            if isinstance(item, dict)
        ]
        references = [path for path in references if path.is_file()]
        if len(references) > 9:
            raise ValueError("基础生图最多支持 9 张参考图")
        project["basic_image_result"] = None
        project["generation"].update({
            "state": "running", "message": "正在生成基础图片",
            "completed": 0, "total": 1, "active_shot": 1,
        })
        project_store.save(project)
        try:
            job_manager.progress(job_id, 15, "正在提交基础生图任务")
            destination = project_dir / "basic_results" / "image.jpg"
            ai_service.generate_image(
                prompt, destination, references,
                str(project["generation"].get("aspect") or "1:1"),
            )
            job_manager.checkpoint(job_id)
            project["basic_image_result"] = destination.relative_to(project_dir).as_posix()
            project["status"] = "complete"
            project["generation"].update({
                "state": "complete", "message": "基础图片生成完成",
                "completed": 1, "total": 1, "active_shot": None,
            })
            project_store.save(project)
            job_manager.progress(job_id, 100, "基础图片生成完成")
            return {"image": project["basic_image_result"]}
        except Exception as exc:
            project["generation"].update({
                "state": "cancelled" if job_manager.stopped(job_id) else "error",
                "message": "基础生图已停止" if job_manager.stopped(job_id) else str(exc),
                "active_shot": None,
            })
            project_store.save(project)
            raise
    return work


def basic_image_slot_work(project_id: str, slot: int) -> Callable[[str], dict[str, Any]]:
    """Generate images for one of the nine independent basic-image slots."""
    if slot < 1 or slot > 9:
        raise ValueError("基础生图模块位置无效")

    def work(job_id: str) -> dict[str, Any]:
        project = project_store.load(project_id)
        if project.get("module_type") != "basic_image":
            raise ValueError("当前项目不是基础生图")
        project_dir = project_store.project_dir(project_id)
        slots = ensure_basic_image_slots(project)
        slot_data = slots.get(str(slot))
        if not slot_data:
            raise ValueError(f"基础生图模块 {slot} 不存在")
        prompt = str(slot_data.get("prompt") or "").strip()
        if not prompt:
            raise ValueError("请先填写生图提示词")
        count = max(1, min(8, int(slot_data.get("count") or 1)))
        aspect = str(slot_data.get("aspect") or "1:1")
        references = [
            project_dir / str(item.get("path") or "")
            for item in (slot_data.get("references") or [])
            if isinstance(item, dict) and item.get("path")
        ]
        references = [path for path in references if path.is_file()]
        if len(references) > 9:
            raise ValueError("每个生图模块最多支持 9 张参考图")

        def mark_running(p: dict) -> None:
            target = ensure_basic_image_slots(p)[str(slot)]
            target["generating"] = True
            target["error"] = ""

        project_store.update(project_id, mark_running)

        def generate_one(index: int) -> tuple[int, Path]:
            # Check for a stop before this image starts; each request is
            # independent so they can all be submitted in parallel.
            job_manager.checkpoint(job_id)
            destination = project_dir / "basic_results" / f"slot_{slot}" / f"image_{index}.jpg"
            ai_service.generate_image(prompt, destination, references, aspect)
            return index, destination

        try:
            # Submit every requested image concurrently and only wait for the
            # batch, instead of finishing one request before starting the next.
            workers = max(1, min(count, 8))
            pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix=f"img-{slot}")
            futures = {pool.submit(generate_one, index): index for index in range(1, count + 1)}
            destinations: dict[int, Path] = {}
            completed = 0
            errors: list[str] = []
            try:
                for future in as_completed(futures):
                    job_manager.checkpoint(job_id)
                    try:
                        index, destination = future.result()
                        destinations[index] = destination
                        completed += 1
                    except JobCancelled:
                        raise
                    except Exception as exc:
                        errors.append(str(exc))
                    job_manager.progress(
                        job_id, 15 + completed / count * 80,
                        f"模块 {slot} 并发生图 {completed}/{count}",
                    )
            finally:
                pool.shutdown(wait=False, cancel_futures=True)
            ordered = [destinations.get(index) for index in range(1, count + 1)]
            good = [path for path in ordered if path is not None]
            partial_msg = "；".join(errors) if errors else ""
            if not good:
                raise RuntimeError(f"全部 {count} 张图片生成失败：{partial_msg}" if partial_msg else f"全部 {count} 张图片生成失败")

            def finalize(p: dict) -> None:
                target = ensure_basic_image_slots(p)[str(slot)]
                target["generating"] = False
                target["error"] = partial_msg
                target["results"] = [
                    {"path": path.relative_to(project_dir).as_posix()} for path in good
                ]
                target["dirty"] = False
                p["status"] = "complete"
                p.setdefault("generation", {}).update({
                    "state": "complete",
                    "message": f"模块 {slot} 生图完成，成功 {len(good)}/{count}" if partial_msg else f"模块 {slot} 生图完成",
                    "completed": len(good),
                    "total": count,
                    "active_shot": None,
                })

            project_store.update(project_id, finalize)
            job_manager.progress(job_id, 100, f"模块 {slot} 生图完成")
            if partial_msg:
                # Keep the successful images loaded but surface the failed ones.
                raise RuntimeError(f"{count - len(good)} 张图片生成失败：{partial_msg}")
            return {"slot": slot, "images": [path.relative_to(project_dir).as_posix() for path in good]}
        except Exception as exc:
            message = "模块生图已停止" if job_manager.stopped(job_id) else str(exc)

            def mark_error(p: dict) -> None:
                target = ensure_basic_image_slots(p)[str(slot)]
                target["generating"] = False
                target["error"] = message
                p.setdefault("generation", {}).update({
                    "state": "cancelled" if job_manager.stopped(job_id) else "error",
                    "message": message,
                    "active_shot": None,
                })

            project_store.update(project_id, mark_error)
            raise

    return work


# =============================================================================
# 电商带货（e-commerce livestream selling）
# =============================================================================


def _ecom_references(project: dict[str, Any], project_dir: Path, *, scene_only: bool = False) -> list[Path]:
    """Order e-commerce references: character (identity) before product, style last.

    ``scene_only=True`` (pure product route) returns only the style reference so the
    Step-2 grid looks like a clean background/scene where the product will be placed,
    instead of a product-anchored still.
    """
    ordered: list[Path] = []
    # 固定出图风格会覆盖上传的风格图，此时不把风格图传给生成器。
    skip_style = ecom_fixed_style_active(project)
    for field in ("character_reference", "product_reference", "style_reference"):
        if scene_only and field in {"character_reference", "product_reference"}:
            continue
        if skip_style and field == "style_reference":
            continue
        value = project.get(field)
        if value:
            path = project_dir / str(value)
            if path.exists():
                ordered.append(path)
    return ordered


def _ecom_sheet_into_cells(sheet_path: Path, output_dir: Path) -> list[Path]:
    """Split a generated 2x2 e-commerce contact sheet into four equal cells."""
    output_dir.mkdir(parents=True, exist_ok=True)
    with Image.open(sheet_path) as image:
        image = image.convert("RGB")
        width, height = image.size
        half_width, half_height = width // 2, height // 2
        # Same 2x2 read order used elsewhere (top-left, top-right, bottom-left, bottom-right).
        cells = [
            image.crop((0, 0, half_width, half_height)),
            image.crop((half_width, 0, width, half_height)),
            image.crop((0, half_height, half_width, height)),
            image.crop((half_width, half_height, width, height)),
        ]
        outputs: list[Path] = []
        for index, cell in enumerate(cells, start=1):
            destination = output_dir / f"grid_{index}.jpg"
            cell.save(destination, "JPEG", quality=95)
            outputs.append(destination)
    return outputs


def _prepare_ecommerce_h3_audio(
    audio_source: Path,
    segment: dict[str, Any],
    segment_dir: Path,
    *,
    is_first: bool,
    chain: bool = True,
) -> Path:
    """Build the H3 drive window, including the hidden Motion-Context head.

    For the chained (接龙) route, continuation sampling begins with 22 frames
    copied from the previous latent. Supplying the matching tail of the original
    narration in front of the current segment keeps the locked audio latent on
    the same timeline; the workflow then trims those 22 hidden frames. For the
    independent multi-cut product route (``chain=False``) there is no hidden head,
    so the drive window starts exactly at the segment and no overlap is added.
    """
    h3_seconds = int(segment["h3_duration"])
    overlap = 0.0 if (is_first or not chain) else H3_CHAIN_CONTEXT_SECONDS
    start = float(segment["start"])
    visible_duration = float(segment["duration"])
    window_start = max(0.0, start - overlap)
    source_window_duration = visible_duration + overlap
    source_window = cut_audio(
        audio_source,
        window_start,
        source_window_duration,
        segment_dir / "audio_h3_source.wav",
    )
    return pad_audio(
        source_window,
        h3_chain_sampler_duration(h3_seconds),
        segment_dir / "audio_h3.wav",
    )


def _ecommerce_prompt_context(project: dict[str, Any]) -> str:
    """Stable cache key for the reference stack described by an H3 prompt.

    视频段只引用主图(<Picture 1>) + 产品图(<Picture 2>)，不再依赖人物图/风格图。
    """
    from .product_contract import PRODUCT_PROMPT_VERSION
    return ("talking_scene_v2|" if is_talking_head(project) else PRODUCT_PROMPT_VERSION + "|" if not project.get("character_reference") else "") + "|".join(
        str(project.get(field) or "")
        for field in (
            "ecom_selected_image",
            "product_reference",
        )
    )


def _reuse_ecommerce_segment(
    previous: dict[str, Any] | None,
    current: dict[str, Any],
    prompt_context: str,
) -> dict[str, Any]:
    """Reuse paid prompt/video work only when its complete inputs still match."""
    if not previous:
        return current
    prompt_matches = (
        str(previous.get("video_prompt") or "") == str(current.get("video_prompt") or "")
        and str(previous.get("optimized_prompt_source") or "") == str(current.get("video_prompt") or "")
        and str(previous.get("optimized_prompt_context") or "") == prompt_context
        and bool(previous.get("optimized_prompt"))
    )
    if prompt_matches:
        current.update({
            "optimized_prompt": previous.get("optimized_prompt") or "",
            "optimized_prompt_source": previous.get("optimized_prompt_source") or "",
            "optimized_prompt_context": prompt_context,
        })
    timing_fields = ("start", "end", "duration", "h3_duration", "h3_native_duration")
    timing_matches = all(
        abs(float(previous.get(field, -9999)) - float(current.get(field, -9998))) < 0.001
        for field in timing_fields
    )
    if prompt_matches and timing_matches and previous.get("status") == "complete" and previous.get("video"):
        for field in (
            "video", "concat_video", "audio_segment", "prompt_id", "status", "error", "attempts",
        ):
            current[field] = previous.get(field)
    return current


def ecommerce_grid_work(project_id: str, grid_index: int | None = None) -> Callable[[str], dict[str, Any]]:
    """Generate the four-cell e-commerce selling contact sheet (Step 1)."""
    def work(job_id: str) -> dict[str, Any]:
        project = project_store.load(project_id)
        if project.get("module_type") != "ecommerce":
            raise ValueError("当前项目不是电商带货")
        project_dir = project_store.project_dir(project_id)
        ecom_dir = project_dir / "ecom"
        if not bool(project.get("product_reference")) and not str(project.get("script") or "").strip():
            raise ValueError("请先上传产品图或填写带货文案")
        job_manager.progress(job_id, 8, "正在提取画风指纹（不复制参考图内容）")
        style_reference = project.get("style_reference")
        # 固定出图风格时忽略上传的风格图，不再提取其画风指纹。
        if style_reference and not ecom_fixed_style_active(project):
            style_path = project_dir / str(style_reference)
            if style_path.is_file():
                try:
                    ecom_style_summary = ai_service.describe_style_reference(style_path)
                    project["style_reference_summary"] = ecom_style_summary
                    job_manager.checkpoint(job_id)
                    # 只写回这条风格指纹：这一步跑了视觉模型（十几秒），整份 save 会覆盖
                    # 期间用户在别处做的改动（与漫剧那边同一条纪律）。
                    project_store.update(
                        project_id,
                        lambda current: current.update({"style_reference_summary": ecom_style_summary}),
                    )
                except JobCancelled:
                    raise
                except Exception:
                    ecom_style_summary = str(project.get("style_description") or "")
                    project["style_reference_summary"] = ecom_style_summary
                    project_store.update(
                        project_id,
                        lambda current: current.update({"style_reference_summary": ecom_style_summary}),
                    )
        aspect = str(project.get("generation", {}).get("aspect") or "1:1")
        references = _ecom_references(project, project_dir, scene_only=is_product_only(project))
        # 所有画面范围统一：并发生成 4 张独立全分辨率图，绝不压缩成 2x2。
        # 2x2 宫格裁切会产生白边、且人物分辨率不足；大景别（全身/膝上）在 2x2 里更会
        # 把人物压到不可用，后续还要当视频参考，所以必须保留单张完整像素。四张为不同
        # 角度 / 光线 / 机位的同款带货画面（纯产品路线则为四种不同产品运镜构图）。
        variants = [grid_index] if grid_index is not None else list(range(1, 5))
        if any(type(index) is not int or index not in range(1, 5) for index in variants):
            raise ValueError("请选择 1–4 其中的一格")
        job_manager.progress(job_id, 20, f"正在生成第 {grid_index} 格主图" if grid_index else "正在并发生成 4 张带货主图")
        completed = 0
        errors: list[str] = []
        paths: list[tuple[int, str]] = []
        lock = threading.RLock()

        def generate_one(variant: int) -> tuple[int, str]:
            prompt = ai_service.ecommerce_individual_prompt(project, variant)
            # A single-cell refresh keeps the previous file available to existing clips.
            filename = f"grid_{variant}_{uuid.uuid4().hex[:12]}.jpg" if grid_index else f"grid_{variant}.jpg"
            destination = ecom_dir / filename
            _generate_storyboard_image(
                project, prompt, destination, references, aspect, "normal",
            )
            return variant, destination.relative_to(project_dir).as_posix()

        with ThreadPoolExecutor(max_workers=len(variants), thread_name_prefix="ecom-grid") as pool:
            future_map = {pool.submit(generate_one, variant): variant for variant in variants}
            for future in as_completed(future_map):
                job_manager.checkpoint(job_id)
                try:
                    variant, relative = future.result()
                    with lock:
                        paths.append((variant, relative))
                        completed += 1
                except JobCancelled:
                    raise
                except Exception as exc:
                    errors.append(f"第 {future_map[future]} 张：{exc}")
                job_manager.progress(
                    job_id, 20 + completed / len(variants) * 75,
                    f"生成带货主图 {completed}/{len(variants)}",
                )
        good = [path for _, path in sorted(paths, key=lambda item: item[0])]
        if not good:
            raise RuntimeError(f"主图生成失败：{'；'.join(errors)}" if errors else "主图生成失败")
        generated_cells = [{"index": index, "path": path} for index, path in sorted(paths)]
        paths = good
        sheet_rel: str | None = None
        generation_message = f"已生成第 {grid_index} 格主图" if grid_index else f"已生成 {completed} 张带货主图，请选择一张"

        def finalize(p: dict[str, Any]) -> None:
            if grid_index is not None:
                cells = {int(cell["index"]): cell for cell in p.get("ecom_grid") or []}
                cells[grid_index] = generated_cells[0]
                p["ecom_grid"] = [cells[index] for index in sorted(cells)]
                if p.get("ecom_selected_index") == grid_index:
                    p.update({"ecom_selected_image": generated_cells[0]["path"], "ecom_segments": [],
                              "ecom_video": None, "ecom_final_revision": 0, "status": "selected"})
                p["step"] = 2
                return
            p["ecom_grid"] = generated_cells
            p["ecom_grid_sheet"] = sheet_rel
            p["ecom_selected_index"] = None
            p["ecom_selected_image"] = None
            p["ecom_segments"] = []
            p["ecom_video"] = None
            p["step"] = 2
            p["status"] = "grid_ready"
            p.setdefault("generation", {}).update({
                "state": "complete",
                "message": generation_message,
                "completed": 4, "total": 4, "active_shot": None,
            })

        project_store.update(project_id, finalize)
        job_manager.progress(job_id, 100, generation_message)
        return {"cells": paths}
    return work


def ecommerce_prepare_work(project_id: str) -> Callable[[str], dict[str, Any]]:
    """Split narration into one-take relay segments and write their prompts (Step 2)."""
    def work(job_id: str) -> dict[str, Any]:
        project = project_store.load(project_id)
        if project.get("module_type") != "ecommerce":
            raise ValueError("当前项目不是电商带货")
        if not project.get("ecom_selected_image"):
            raise ValueError("请先在第一步选择一格带货主图")
        project_dir = project_store.project_dir(project_id)
        audio_info = project.get("audio") or {}
        audio_path = project_dir / str(audio_info.get("path") or "")
        if not audio_path.exists():
            raise ValueError("请先上传 MP3/WAV 配音")
        if not str(project.get("script") or "").strip():
            raise ValueError("请先填写带货文案")
        job_manager.progress(job_id, 10, "正在读取配音时长与真实停顿")
        duration = audio_duration(audio_path)
        pauses = detect_silence_midpoints(audio_path, duration)
        project["audio_duration"] = duration
        project_store.save(project)
        job_manager.progress(job_id, 28, "正在拆分为无缝接力段落")
        previous_segments = {
            int(segment.get("index") or 0): segment
            for segment in (project.get("ecom_segments") or [])
            if isinstance(segment, dict)
        }
        prompt_context = _ecommerce_prompt_context(project)
        # 已有分段且每段都有非空中文提示词时直接复用，不重新拆段、
        # 不重新生成中文，避免"补充接力"和"优化本段"面向的中文不一致。
        # 但只要有任何分段缺 video_prompt（含空/被清空），就重新拆段补齐。
        all_segments_have_prompt = bool(previous_segments) and all(
            str(segment.get("video_prompt") or "").strip()
            for segment in previous_segments.values()
        )
        if all_segments_have_prompt:
            segments = [previous_segments[index] for index in sorted(previous_segments)]
            segments.sort(key=lambda segment: int(segment.get("index") or 0))
        else:
            # E-commerce relay uses a dedicated 4-10s splitter so no segment falls
            # below H3's 4s minimum (which forced a pad-and-trim round trip).
            # 产品路线(无人物)用短段多切镜更丰富；主播路线用 10-13 秒长段减少接缝闪烁。
            plan = plan_ecommerce(
                project["script"], duration, pauses,
                short_segments=not bool(project.get("character_reference")),
            )
            segments: list[dict[str, Any]] = []
            previous_prompt = ""
            for item in plan:
                index = int(item["index"])
                raw_prompt = ai_service.ecommerce_segment_prompt(
                    project, item, index=index, total=len(plan), previous_prompt=previous_prompt,
                )
                previous_same = previous_segments.get(index)
                if (
                    previous_same
                    and previous_same.get("builtin_template_off")
                    and str(previous_same.get("video_prompt") or "").strip()
                ):
                    # 该段已被用户关闭内置模板：重建分段时保留用户自己写的动作提示词，
                    # 否则"生成提示词"会把自定义内容换回内置模板，按钮看起来像失效。
                    raw_prompt = str(previous_same.get("video_prompt") or "")
                current = {
                    "index": index,
                    "start": float(item["start"]),
                    "end": float(item["end"]),
                    "duration": float(item["duration"]),
                    "h3_duration": int(item["h3_duration"]),
                    "h3_native_duration": float(item["h3_native_duration"]),
                    "h3_context_overlap": float(item["h3_context_overlap"]),
                    "h3_tail_trim": bool(item["h3_tail_trim"]),
                    "narration": str(item["narration"] or "").strip(),
                    "video_prompt": raw_prompt,
                    "builtin_template_off": bool(previous_same and previous_same.get("builtin_template_off")),
                    "seed_locked": bool(previous_same.get("seed_locked", True)) if previous_same else True,
                    "seed_value": previous_same.get("seed_value") if previous_same else None,
                    "optimized_prompt": "",
                    "optimized_prompt_source": "",
                    "optimized_prompt_context": "",
                    "video": None,
                    "concat_video": None,
                    "audio_segment": None,
                    "status": "pending",
                    "error": "",
                    "attempts": 0,
                }
                segments.append(_reuse_ecommerce_segment(previous_segments.get(index), current, prompt_context))
                previous_prompt = raw_prompt
        reused_videos = sum(1 for segment in segments if segment.get("status") == "complete" and segment.get("video"))
        project["ecom_segments"] = segments
        if reused_videos != len(segments):
            project["ecom_video"] = None
        project["step"] = 3
        project["status"] = "planned"
        project_store.save(project)
        job_manager.progress(job_id, 55, "正在生成官方英文提示词")
        # 视频段参考 = 主图(<Picture 1>) + 产品图(<Picture 2>)，只计产品图。
        reference_count = 1 + (1 if project.get("product_reference") else 0)
        # Optimize every segment across the configured text-API in parallel
        # (concurrency channel) so many relay segments don't serialize on one
        # prompt at a time. LLM failures fall back to the deterministic template.
        prompt_targets = [
            segment for segment in segments
            if not segment.get("optimized_prompt")
            or str(segment.get("optimized_prompt_source") or "") != str(segment.get("video_prompt") or "")
            or str(segment.get("optimized_prompt_context") or "") != prompt_context
        ]
        completed = 0
        count_lock = threading.RLock()

        def optimize_segment(segment: dict[str, Any]) -> str:
            return ai_service.optimize_ecommerce_h3_prompt(
                project, segment, identity_bound=True, reference_count=reference_count,
            )

        with ThreadPoolExecutor(max_workers=min(16, max(1, len(prompt_targets))), thread_name_prefix="ecom-h3") as pool:
            future_map = {pool.submit(optimize_segment, segment): segment for segment in prompt_targets}
            for future in as_completed(future_map):
                segment = future_map[future]
                if job_manager.stopped(job_id):
                    for pending in future_map:
                        pending.cancel()
                    raise RuntimeError("用户已停止生成提示词")
                try:
                    segment["optimized_prompt"] = future.result()
                    segment["optimized_prompt_source"] = str(segment.get("video_prompt") or "")
                    segment["optimized_prompt_context"] = prompt_context
                    segment["error"] = ""
                    segment["attempts"] = 0
                except Exception as exc:
                    # 单段失败不中断整批：记录错误，保留该段原有状态，便于前端/用户看到原因。
                    segment["error"] = f"提示词优化失败：{exc}"
                    segment["attempts"] = int(segment.get("attempts") or 0) + 1
                with count_lock:
                    completed += 1
                job_manager.progress(
                    job_id, 55 + completed / max(1, len(prompt_targets)) * 40,
                    f"新优化提示词 {completed}/{len(prompt_targets)}",
                )
        project["ecom_segments"] = segments
        project["status"] = "prompts_ready"
        project["generation"].update({
            "state": "idle",
            "message": f"提示词已就绪：复用 {len(segments) - len(prompt_targets)} 段，新优化 {len(prompt_targets)} 段",
            "completed": reused_videos, "total": len(segments), "active_shot": None,
        })
        project_store.save(project)
        job_manager.progress(job_id, 100, f"提示词已就绪，复用 {len(segments) - len(prompt_targets)} 段")
        return {"segments": len(segments), "duration": duration, "optimized": len(prompt_targets)}
    return work


def _repair_relay_first_frame(videos: list[Path]) -> None:
    """修掉续接段（第 2 段起）第 0 帧的"亮闪/黑一下"。

    续接段是接着上一段继续生成的，第 0 帧本来就该和后面的帧基本一致；但模型起手
    偶尔给"另一版画面"（实测电商这条：第 0 帧 163.8、第 1 帧 156.3），剪进成片就是
    接缝处一帧的小闪。`longstory.fix_first_frame_offset` 早就写好了，长篇剧情和
    超清重塑都接了调用，**只有电商接力这条链一直没接** —— 所以电商接缝一直带着它。

    这里就地修（只动确实偏移 >1.5 的段，帧数/时间轴/音频都不变）；修完的段第 0 帧
    等于第 1 帧，再跑一次不会重复处理。传进来哪些就检查哪些，由调用处决定范围。
    """
    from .longstory import fix_first_frame_offset

    for video in videos:
        try:
            # 阈值从 1.5 收到 0.8：实测"轻症"（偏移 1.13）以前会被漏掉，接缝照样会顿一下。
            # 轻偏移走逐像素校正（不会留重复帧），超过 3.0 的强偏移仍用原来的克隆法。
            fix_first_frame_offset(video, threshold=0.8, soft_limit=3.0)
        except Exception:  # noqa: BLE001 - 修不了不能拖垮整条拼接
            pass


def ecommerce_video_work(
    project_id: str,
    segment_indices: list[int] | None = None,
    concat_after: bool = True,
) -> Callable[[str], dict[str, Any]]:
    """Generate ecommerce clips with route-specific regeneration semantics.

    Presenter clips are a latent relay, so regenerating segment N must also
    rebuild every downstream segment. Product-only clips are independent cuts,
    so an explicit selection regenerates exactly that selection.
    """
    def work(job_id: str) -> dict[str, Any]:
        project = project_store.load(project_id)
        if project.get("module_type") != "ecommerce":
            raise ValueError("当前项目不是电商带货")
        project_dir = project_store.project_dir(project_id)
        ecom_dir = project_dir / "ecom"
        selected = project.get("ecom_selected_image")
        product_only = not bool(project.get("character_reference"))
        if not selected:
            raise ValueError("请先在第一步选择一张" + ("场景图" if product_only else "带货主图"))
        reference_path = project_dir / str(selected)
        if not reference_path.exists():
            raise ValueError("所选" + ("场景图" if product_only else "带货主图") + "不存在")
        # 视频段参考栈：<Picture 1> 是场景图（产品路线）/带货主图（主播路线）；
        # 产品路线用产品图作 <Picture 2> 锁产品外观，主播路线再追加产品图锁产品。
        reference_images: list[Path] = [reference_path]
        for field in ("product_reference",):
            value = project.get(field)
            if value:
                path = project_dir / str(value)
                if path.is_file() and all(path.resolve() != item.resolve() for item in reference_images):
                    reference_images.append(path)
        reference_images = reference_images[:2]
        if product_only and len(reference_images) < 2:
            raise ValueError("产品路线需要上传产品图作为 <Picture 2>，才能把产品外观锁到场景里")
        audio_info = project.get("audio") or {}
        audio_source = project_dir / str(audio_info.get("path") or "")
        if not audio_source.exists():
            raise ValueError("项目配音不存在")
        all_segments = project.get("ecom_segments") or []
        if not all_segments:
            raise ValueError("请先生成接力提示词")
        if any("h3_duration" not in segment for segment in all_segments):
            raise ValueError("当前接力段使用旧版小数时长规划，请先重新生成接力提示词再生成视频")
        selected_set = {int(value) for value in (segment_indices or [])}
        valid_indices = {int(segment["index"]) for segment in all_segments}
        if selected_set and not (selected_set & valid_indices):
            raise ValueError("没有匹配的接力段可生成")
        context_dir = f"h3_context/{project_id}"
        prompt_context = _ecommerce_prompt_context(project)
        incomplete_indices = {
            int(segment["index"]) for segment in all_segments
            if segment.get("status") != "complete" or not segment.get("video")
        }
        if product_only:
            # Product-only clips deliberately use chain=False and therefore
            # never have a previous latent to look up. An explicit multi-select
            # is an exact set; the default action processes only missing clips.
            target_indices = (
                selected_set & valid_indices if selected_set else incomplete_indices
            )
            targets = sorted(
                (
                    segment for segment in all_segments
                    if int(segment["index"]) in target_indices
                ),
                key=lambda segment: int(segment["index"]),
            )
            start_index = int(targets[0]["index"]) if targets else None
        else:
            start_index = (
                min(selected_set & valid_indices)
                if selected_set else
                (min(incomplete_indices) if incomplete_indices else None)
            )
            if (
                start_index and start_index > 1
                and not comfy_client.chain_context_exists(context_dir, start_index - 1)
            ):
                start_index = 1
            targets = [
                segment for segment in all_segments
                if start_index is not None and int(segment["index"]) >= start_index
            ]
        if start_index is not None:
            if not product_only:
                comfy_client.clear_chain_context(context_dir, start_index=start_index)
            for segment in targets:
                segment.update({
                    "video": None,
                    "concat_video": None,
                    "audio_segment": None,
                    "prompt_id": None,
                    "status": "pending",
                    "error": "",
                })
            project["ecom_video"] = None
        generation = project["generation"]
        generation.update({
            "state": "running",
            "message": (
                f"按序生成产品镜头 {'、'.join(str(int(item['index'])) for item in targets)}"
                if product_only and targets else
                f"从第 {start_index} 段起连续生成后续接力段"
                if start_index is not None else
                "镜头已完成，准备重新拼接"
            ),
            "total": len(all_segments),
            "completed": sum(1 for item in all_segments if item.get("status") == "complete" and item.get("video")),
        })
        project["status"] = "generating"
        project_store.save(project)

        for position, segment in enumerate(targets):
            if job_manager.stopped(job_id):
                generation.update({"state": "interrupted", "message": "已停止，可稍后续跑", "active_shot": None})
                project_store.save(project)
                raise RuntimeError("用户已停止视频生成")
            index = int(segment["index"])
            final_duration = float(segment["duration"])
            prompt_matches_source = (
                str(segment.get("optimized_prompt_source") or "")
                == str(segment.get("video_prompt") or "")
                and str(segment.get("optimized_prompt_context") or "") == prompt_context
            )
            if not segment.get("optimized_prompt") or not prompt_matches_source:
                reference_count = 1 + (1 if project.get("product_reference") else 0)
                try:
                    segment["optimized_prompt"] = ai_service.optimize_ecommerce_h3_prompt(
                        project, segment, identity_bound=True, reference_count=reference_count,
                    )
                    segment["optimized_prompt_source"] = str(segment.get("video_prompt") or "")
                    segment["optimized_prompt_context"] = prompt_context
                    job_manager.checkpoint(job_id)
                except Exception as exc:
                    # 提示词优化失败不应让整批静默中断：标记该段错误、更新项目状态，
                    # 再抛出带段号的清晰错误，前端红条能明确告诉用户是哪一段失败。
                    segment["status"] = "error"
                    segment["error"] = f"接力段 {index} 提示词优化失败：{exc}"
                    generation.update({
                        "state": "error",
                        "message": f"接力段 {index} 提示词优化失败，请先优化该段提示词",
                        "active_shot": None,
                    })
                    project_store.save(project)
                    raise RuntimeError(f"接力段 {index} 提示词优化失败：{exc}")
            generation["active_shot"] = index
            generation["message"] = (
                f"正在生成产品镜头 {index}（{position + 1}/{len(targets)}）"
                if product_only else
                f"正在生成接力段 {index}/{len(all_segments)}"
            )
            segment["status"] = "running"
            segment["error"] = ""
            project_store.save(project)
            job_manager.progress(
                job_id,
                (generation["completed"] + position) / max(1, len(all_segments)) * 90,
                generation["message"],
            )
            segment_dir = ecom_dir / f"segment_{index:03d}"
            segment_dir.mkdir(parents=True, exist_ok=True)
            segment_audio = cut_audio(audio_source, float(segment["start"]), final_duration, segment_dir / "audio.wav")
            h3_seconds = int(segment["h3_duration"])
            h3_audio = _prepare_ecommerce_h3_audio(
                audio_source, segment, segment_dir, is_first=index == 1, chain=not product_only,
            )
            seed, seed_rolled = _resolve_video_seed(segment, 732158229800973 + index)
            try:
                with video_gate.slot():
                    output, prompt_id = comfy_client.generate_chain_segment(
                        index=index,
                        prompt=str(segment.get("optimized_prompt") or ""),
                        reference_images=reference_images,
                        audio=h3_audio,
                        reference_audio=segment_audio,
                        duration=h3_seconds,
                        aspect=generation["aspect"],
                        resolution=generation["resolution"],
                        steps=int(generation["steps"]),
                        lora_strength=float(generation.get("lora_strength", 1.0)),
                        video_quality=generation.get("video_quality") or "balanced",
                        style_lora=generation.get("style_lora"), h3=project_h3(generation),
                        seed=seed,
                        context_dir=context_dir,
                        chain=not product_only,
                        progress=lambda message, i=index: job_manager.progress(
                            job_id,
                            (generation["completed"] + position + 0.4) / max(1, len(all_segments)) * 90,
                            f"接力段 {i} · {message}",
                        ),
                        stop_requested=lambda: job_manager.stopped(job_id),
                    )
                    video_gate.reward()
                job_manager.checkpoint(job_id)
                raw_destination = segment_dir / "video_raw.mp4"
                shutil.copy2(output, raw_destination)
                if index > 1 and not product_only:
                    _repair_relay_first_frame([raw_destination])
                if bool(segment.get("h3_tail_trim")) or product_only:
                    concat_destination = segment_dir / "video_for_concat.mp4"
                    trim_video_for_concat(raw_destination, final_duration, concat_destination)
                else:
                    concat_destination = raw_destination
                segment_destination = segment_dir / "video.mp4"
                concat_segments([concat_destination], [segment_audio], segment_destination)
                segment.update({
                    "video": segment_destination.relative_to(project_dir).as_posix(),
                    "concat_video": concat_destination.relative_to(project_dir).as_posix(),
                    "audio_segment": segment_audio.relative_to(project_dir).as_posix(),
                    "prompt_id": prompt_id,
                    "status": "complete",
                    "attempts": int(segment.get("attempts", 0)) + 1,
                })
                if seed_rolled:
                    segment["seed_value"] = seed
                generation["completed"] = sum(1 for item in all_segments if item.get("status") == "complete" and item.get("video"))
                project_store.save(project)
            except Exception as exc:
                if job_manager.stopped(job_id):
                    # 取消时把这一段的 running 收掉，否则电商分段卡片一直显示"正在生成"。
                    segment["status"] = "complete" if segment.get("video") else "pending"
                    segment["error"] = ""
                    generation.update({
                        "state": "interrupted", "message": "已停止，可稍后续跑", "active_shot": None,
                    })
                    project_store.save(project)
                    raise
                segment["status"] = "error"
                segment["error"] = str(exc)
                generation.update({"state": "error", "message": f"接力段 {index} 失败", "active_shot": None})
                project_store.save(project)
                raise

        generation["active_shot"] = None
        all_complete = bool(all_segments) and all(
            item.get("status") == "complete" and item.get("video") for item in all_segments
        )
        if concat_after and all_complete:
            job_manager.progress(
                job_id,
                93,
                "全部产品镜头完成，正在按原配音拼接"
                if product_only else
                "全部接力段完成，正在无缝拼接",
            )
            final_path = ecom_dir / "final_video.mp4"
            videos: list[Path] = []
            for segment in all_segments:
                raw = project_dir / segment["video"]
                concat_rel = segment.get("concat_video") or (
                    f'ecom/segment_{int(segment["index"]):03d}/video_for_concat.mp4'
                )
                concat_path = project_dir / concat_rel
                if not concat_path.exists():
                    trim_video_for_concat(raw, float(segment["duration"]), concat_path)
                segment["concat_video"] = concat_path.relative_to(project_dir).as_posix()
                videos.append(concat_path)
            # Mux the WHOLE original narration as one continuous track so the
            # voice-over always matches the recording, independent of each H3
            # segment's frame rounding.
            # 老项目重拼也走这里：顺手把续接段第 0 帧的亮闪修掉。
            if not product_only:
                _repair_relay_first_frame(videos[1:])
            concat_ecom_segments(videos, audio_source, final_path, stabilize_color=not product_only)
            job_manager.checkpoint(job_id)
            project["ecom_video"] = final_path.relative_to(project_dir).as_posix()
            project["ecom_final_revision"] = int(project.get("ecom_final_revision", 0)) + 1
            project["step"] = 3
            project["status"] = "complete"
            generation.update({
                "state": "complete",
                "message": (
                    "全部产品镜头与最终视频已完成"
                    if product_only else
                    "全部接力段与最终视频已完成"
                ),
                "completed": len(all_segments),
            })
        else:
            generation.update({
                "state": "idle",
                "message": "本次产品镜头生成完成" if product_only else "本次接力段生成完成",
            })
        project_store.save(project)
        return {"completed": generation["completed"], "final_video": project.get("ecom_video")}
    return work


def _run_ecom_replicate_task(
    project: dict[str, Any],
    project_dir: Path,
    template_segments: list[dict[str, Any]],
    main_rel: str,
    out_dir: Path,
    ctx_suffix: str,
    progress: Callable[[str], None],
    stop: Callable[[], bool],
) -> str:
    """Render one replicated live-selling video from a fixed prompt template.

    This is intentionally isolated from the interactive Step-3 path: it copies
    the template segments, treats ``main_rel`` as the chosen 带货主图 (the only
    thing that changes between replicates), generates every segment into
    ``out_dir`` and muxes the original narration into a single continuous final
    video. It never mutates ``project``'s own ``ecom_segments``/``ecom_video``
    so the Step-3 output stays untouched.
    """
    reference_path = project_dir / str(main_rel)
    if not reference_path.exists():
        raise ValueError("复刻主图不存在")
    reference_images: list[Path] = [reference_path]
    for field in ("product_reference",):
        value = project.get(field)
        if value:
            path = project_dir / str(value)
            if path.is_file() and all(path.resolve() != item.resolve() for item in reference_images):
                reference_images.append(path)
    reference_images = reference_images[:2]
    product_only = not bool(project.get("character_reference"))
    audio_info = project.get("audio") or {}
    audio_source = project_dir / str(audio_info.get("path") or "")
    if not audio_source.exists():
        raise ValueError("项目配音不存在")
    segments = deepcopy(template_segments)
    if not segments:
        raise ValueError("复刻模板分段为空")
    for segment in segments:
        segment.update({
            "video": None, "concat_video": None, "audio_segment": None,
            "prompt_id": None, "status": "pending", "error": "",
        })
    context_dir = f"h3_context/replicate_{ctx_suffix}"
    comfy_client.clear_chain_context(context_dir, start_index=1)
    prompt_context = _ecommerce_prompt_context(project)
    generation = project.get("generation") or {}
    aspect = str(generation.get("aspect") or "16:9")
    resolution = str(generation.get("resolution") or "720p")
    steps = int(generation.get("steps") or 8)
    reference_count = 1 + (1 if project.get("product_reference") else 0)
    out_dir.mkdir(parents=True, exist_ok=True)
    for position, segment in enumerate(segments):
        if stop():
            raise RuntimeError("用户已停止复刻")
        index = int(segment["index"])
        final_duration = float(segment["duration"])
        if (
            not segment.get("optimized_prompt")
            or str(segment.get("optimized_prompt_source") or "") != str(segment.get("video_prompt") or "")
            or str(segment.get("optimized_prompt_context") or "") != prompt_context
        ):
            segment["optimized_prompt"] = ai_service.optimize_ecommerce_h3_prompt(
                project, segment, identity_bound=True, reference_count=reference_count,
            )
            segment["optimized_prompt_source"] = str(segment.get("video_prompt") or "")
            segment["optimized_prompt_context"] = prompt_context
        segment_dir = out_dir / f"segment_{index:03d}"
        segment_dir.mkdir(parents=True, exist_ok=True)
        segment_audio = cut_audio(audio_source, float(segment["start"]), final_duration, segment_dir / "audio.wav")
        h3_seconds = int(segment["h3_duration"])
        h3_audio = _prepare_ecommerce_h3_audio(
            audio_source, segment, segment_dir, is_first=index == 1, chain=not product_only,
        )
        seed, seed_rolled = _resolve_video_seed(segment, 732158229800973 + index)
        try:
            with video_gate.slot():
                output, prompt_id = comfy_client.generate_chain_segment(
                    index=index,
                    prompt=str(segment.get("optimized_prompt") or ""),
                    reference_images=reference_images,
                    audio=h3_audio,
                    reference_audio=segment_audio,
                    duration=h3_seconds,
                    aspect=aspect,
                    resolution=resolution,
                    steps=steps,
                    lora_strength=float(project.get("generation", {}).get("lora_strength", 1.0)),
                    video_quality=str(project.get("generation", {}).get("video_quality") or "balanced"),
                    style_lora=project.get("generation", {}).get("style_lora"), h3=project_h3(project.get("generation", {})),
                    seed=seed,
                    context_dir=context_dir,
                    chain=not product_only,
                    progress=lambda message, i=index: progress(f"段 {i} · {message}"),
                    stop_requested=stop,
                )
                video_gate.reward()
            raw_destination = segment_dir / "video_raw.mp4"
            shutil.copy2(output, raw_destination)
            if index > 1 and not product_only:
                _repair_relay_first_frame([raw_destination])
            if bool(segment.get("h3_tail_trim")) or product_only:
                concat_destination = segment_dir / "video_for_concat.mp4"
                trim_video_for_concat(raw_destination, final_duration, concat_destination)
            else:
                concat_destination = raw_destination
            segment_destination = segment_dir / "video.mp4"
            concat_segments([concat_destination], [segment_audio], segment_destination)
            segment.update({
                "video": segment_destination.relative_to(project_dir).as_posix(),
                "concat_video": concat_destination.relative_to(project_dir).as_posix(),
                "audio_segment": segment_audio.relative_to(project_dir).as_posix(),
                "prompt_id": prompt_id,
                "status": "complete",
                "attempts": int(segment.get("attempts", 0)) + 1,
            })
            if seed_rolled:
                segment["seed_value"] = seed
            progress(f"段 {index}/{len(segments)} 完成")
        except Exception as exc:
            if stop():
                raise RuntimeError("用户已停止复刻") from exc
            raise
    final_path = out_dir / "final_video.mp4"
    videos: list[Path] = []
    for segment in segments:
        raw = project_dir / segment["video"]
        concat_rel = segment.get("concat_video") or (
            f"{out_dir.relative_to(project_dir).as_posix()}/segment_{int(segment['index']):03d}/video_for_concat.mp4"
        )
        concat_path = project_dir / concat_rel
        if not concat_path.exists():
            trim_video_for_concat(raw, float(segment["duration"]), concat_path)
        segment["concat_video"] = concat_path.relative_to(project_dir).as_posix()
        videos.append(concat_path)
    if not product_only:
        _repair_relay_first_frame(videos[1:])
    concat_ecom_segments(videos, audio_source, final_path, stabilize_color=not product_only)
    return final_path.relative_to(project_dir).as_posix()


def ecommerce_replicate_run_work(project_id: str) -> Callable[[str], dict[str, Any]]:
    """Queue every pending replicated upload and render them serially.

    Each uploaded 带货主图 becomes its own complete live-selling video using the
    currently fixed template segments; once one finishes the next is rendered.
    The original Step-3 project state is never touched.
    """
    def work(job_id: str) -> dict[str, Any]:
        project = project_store.load(project_id)
        if project.get("module_type") != "ecommerce":
            raise ValueError("当前项目不是电商带货")
        project_dir = project_store.project_dir(project_id)
        rep = project.get("ecom_replicate") or {}
        uploads = [item for item in rep.get("uploads") or [] if isinstance(item, dict)]
        if not uploads:
            raise ValueError("请先上传复刻带货主图")
        template = rep.get("template_segments") or (project.get("ecom_segments") or [])
        if not template:
            raise ValueError("请先生成带货分段与提示词模板（或点击“同步当前模板”）")
        pending = [item for item in uploads if not item.get("video") or item.get("status") != "complete"]
        if not pending:
            raise ValueError("所有复刻任务均已完成")
        rep["uploads"] = uploads
        project["ecom_replicate"] = rep
        original_step = int(project.get("step") or 3)
        # Keep the session pointed at Step-4 while replicating so a user who
        # navigates away and back lands on the batch-replicate screen again.
        project["step"] = 4
        out_root = project_dir / "ecom" / "replicate"
        total = len(pending)
        completed = 0
        for position, task in enumerate(pending):
            if job_manager.stopped(job_id):
                project["step"] = original_step
                project_store.save(project)
                raise RuntimeError("用户已停止复刻")
            index = int(task["index"])
            task["status"] = "running"
            task["error"] = ""
            project_store.save(project)
            job_manager.progress(
                job_id,
                5 + position / total * 80,
                f"复刻第 {position + 1}/{total} 条 · 生成中",
            )
            task_dir = out_root / f"{index:03d}"
            try:
                final_rel = _run_ecom_replicate_task(
                    project, project_dir, template, str(task.get("path") or ""), task_dir,
                    f"{project_id}_{index}",
                    lambda message, i=index, pos=position: job_manager.progress(
                        job_id, 5 + pos / total * 80, f"复刻第 {pos + 1}/{total} 条 · {message}",
                    ),
                    lambda: job_manager.stopped(job_id),
                )
                task["video"] = final_rel
                task["status"] = "complete"
                task["revision"] = int(task.get("revision", 0)) + 1
                completed += 1
            except Exception as exc:
                if job_manager.stopped(job_id):
                    # 取消时把这一条的 running 收掉（没生成出来就回到"待生成"）。
                    task["status"] = "complete" if task.get("video") else "pending"
                    task["error"] = ""
                    project["ecom_replicate"] = rep
                    project["step"] = original_step
                    project_store.save(project)
                    raise
                task["status"] = "error"
                task["error"] = str(exc)
                project["ecom_replicate"] = rep
                project["step"] = original_step
                project_store.save(project)
                raise
            project["ecom_replicate"] = rep
            project_store.save(project)
            job_manager.progress(
                job_id,
                5 + (position + 1) / total * 80,
                f"复刻第 {position + 1}/{total} 条 · 完成",
            )
        project["step"] = original_step
        project["status"] = "complete"
        project_store.save(project)
        job_manager.progress(job_id, 100, f"复刻带货全部完成 · 共 {completed}/{total} 条")
        return {"completed": completed, "total": total}
    return work


def ecommerce_optimize_work(
    project_id: str,
    segment_indices: list[int] | None = None,
) -> Callable[[str], dict[str, Any]]:
    """Optimize only the selected e-commerce segments' English H3 prompt.

    Unlike re-running the full prepare step, this reuses each segment's current
    Chinese ``video_prompt`` verbatim (including any manual edits) and only
    regenerates the six-field English for the selected indices. Segments not in
    the selection keep whatever they already have, so a single-segment fix does
    not rewrite or invalidate the rest.
    """
    def work(job_id: str) -> dict[str, Any]:
        project = project_store.load(project_id)
        if project.get("module_type") != "ecommerce":
            raise ValueError("当前项目不是电商带货")
        all_segments = project.get("ecom_segments") or []
        if not all_segments:
            raise ValueError("请先生成接力提示词")
        selected = {int(value) for value in (segment_indices or [])}
        targets = [
            segment for segment in all_segments
            if not selected or int(segment["index"]) in selected
        ]
        if not targets:
            raise ValueError("没有匹配的接力段可优化")
        job_manager.progress(job_id, 10, f"正在优化 {len(targets)} 个接力段的官方英文格式")
        reference_count = 1 + (1 if project.get("product_reference") else 0)
        completed = 0
        count_lock = threading.RLock()

        def optimize_segment(segment: dict[str, Any]) -> str:
            return ai_service.optimize_ecommerce_h3_prompt(
                project, segment, identity_bound=True, reference_count=reference_count,
            )

        with ThreadPoolExecutor(max_workers=min(16, max(1, len(targets))), thread_name_prefix="ecom-opt") as pool:
            future_map = {pool.submit(optimize_segment, segment): segment for segment in targets}
            for future in as_completed(future_map):
                segment = future_map[future]
                if job_manager.stopped(job_id):
                    for pending in future_map:
                        pending.cancel()
                    raise RuntimeError("用户已停止优化提示词")
                try:
                    segment["optimized_prompt"] = future.result()
                    segment["optimized_prompt_source"] = str(segment.get("video_prompt") or "")
                    segment["optimized_prompt_context"] = _ecommerce_prompt_context(project)
                    segment["error"] = ""
                    segment["attempts"] = 0
                except Exception as exc:
                    segment["error"] = f"提示词优化失败：{exc}"
                    segment["attempts"] = int(segment.get("attempts") or 0) + 1
                with count_lock:
                    completed += 1
                job_manager.progress(
                    job_id, 10 + completed / max(1, len(targets)) * 85,
                    f"已优化 {completed}/{len(targets)}",
                )
        project_store.save(project)
        job_manager.progress(job_id, 100, f"已优化 {completed} 个接力段的英文格式")
        return {"optimized": completed, "targets": len(targets)}
    return work
