from __future__ import annotations

import hashlib
import math
import mimetypes
import threading
import time
from pathlib import Path
from typing import Any

import requests

from . import moss_local
from .rh_api import active_key, image_base_url, image_region
from .runtime_limits import (
    RETRYABLE_HTTP_STATUS,
    RETRYABLE_RUNNINGHUB_CODES,
    RetryableRemoteError,
    image_gate,
    retry_after_seconds,
    runninghub_error_code,
    upload_gate,
)


ENDPOINTS: dict[tuple[str, str, str], dict[str, Any]] = {
    ("pro", "official", "t2i"): {"submit": "/openapi/v2/rhart-image-n-pro-official/text-to-image", "image_field": None, "quality": False},
    ("pro", "low", "t2i"): {"submit": "/openapi/v2/rhart-image-n-pro/text-to-image", "image_field": None, "quality": False},
    ("pro", "official", "i2i"): {"submit": "/openapi/v2/rhart-image-n-pro-official/edit", "image_field": "imageUrls", "quality": False},
    ("pro", "low", "i2i"): {"submit": "/openapi/v2/rhart-image-n-pro/edit", "image_field": "imageUrls", "quality": False},
    ("g2", "official", "t2i"): {"submit": "/openapi/v2/rhart-image-g-2-official/text-to-image", "image_field": None, "quality": True},
    ("g2", "low", "t2i"): {"submit": "/openapi/v2/rhart-image-g-2/text-to-image", "image_field": None, "quality": False},
    ("g2", "official", "i2i"): {"submit": "/openapi/v2/rhart-image-g-2-official/image-to-image", "image_field": "imageUrls", "quality": True},
    ("g2", "low", "i2i"): {"submit": "/openapi/v2/rhart-image-g-2/image-to-image", "image_field": "imageUrls", "quality": False},
}

ASPECTS = {"1:1", "3:2", "2:3", "5:4", "4:5", "16:9", "9:16", "21:9", "9:21", "4:3", "3:4", "2:1", "1:2", "3:1", "1:3"}

# RunningHub public model registry; economy variants never fall back to token billing.
OFFICIAL_MODELS = {"g26_sunburst", "g26_flare", "seedream55"}
ADDED_MODELS = {"g25_sunburst", "g25_flare", "mj_v7", "mj_niji7", "qwen2"} | OFFICIAL_MODELS
QWEN_SIZES = {
    "1:1": ("1024*1024", "1536*1536"), "2:3": ("768*1152", "1024*1536"),
    "3:2": ("1152*768", "1536*1024"), "3:4": ("960*1280", "1080*1440"),
    "4:3": ("1280*960", "1440*1080"), "9:16": ("720*1280", "1080*1920"),
    "16:9": ("1280*720", "1920*1080"), "21:9": ("1344*576", "2048*872"),
}
for _model in ADDED_MODELS:
    for _task in ("t2i", "i2i"):
        _edit = _task == "i2i"
        if _model.startswith("g25_"):
            _variant = _model.removeprefix("g25_")
            _config = {"submit": f"/openapi/v2/rhart-image-g-2.5/{_variant}/{'image-to-image' if _edit else 'text-to-image'}",
                       "image_field": "imageUrls" if _edit else None, "quality": False, "max_refs": 10}
        elif _model.startswith("g26_"):
            _variant = _model.removeprefix("g26_")
            _config = {"submit": f"/openapi/v2/rhart-image-g-2.6-official-token/{_variant}/{'edit' if _edit else 'text-to-image'}",
                       "image_field": "imageUrls" if _edit else None, "quality": False, "max_refs": 10, "family": "g26"}
        elif _model == "seedream55":
            _operation = "image-to-image" if _edit else "text-to-image"
            _config = {"submit": f"/openapi/v2/seedream-v5.5/{_operation}",
                       "overseas_submit": f"/openapi/v2/dola-Seedream-5.5/{_operation}",
                       "image_field": "imageUrls" if _edit else None, "quality": False, "max_refs": 10, "family": "seedream55"}
        elif _model.startswith("mj_"):
            _config = {"submit": f"/openapi/v2/youchuan/text-to-image-{_model.removeprefix('mj_')}",
                       "image_field": "imageUrl" if _task == "i2i" else None, "quality": False, "max_refs": 1, "family": "mj",
                       "aspects": set(QWEN_SIZES) - {"21:9"}, "fixed": {"quality": "1"} if _model == "mj_v7" else {}}
        else:
            _config = {"submit": f"/openapi/v2/alibaba/qwen-image-2.0/{'image-edit' if _task == 'i2i' else 'text-to-image'}",
                       "image_field": "imageUrls" if _task == "i2i" else None, "quality": False, "max_refs": 3,
                       "family": "qwen", "aspects": set(QWEN_SIZES)}
        ENDPOINTS[(_model, "official" if _model in OFFICIAL_MODELS else "low", _task)] = _config


DEFAULT_TASK_TIMEOUT = 900  # 单张图的轮询上限（15 分钟）；见下面函数的说明


def task_deadline_seconds(settings: dict[str, Any]) -> int:
    """RunningHub 单张图的轮询上限（秒）。

    2026-10-01：以前写死上限 300 秒。用户一批 5 组四宫格同时在跑（还叠加了别的项目），
    平台排队让后几组超过 5 分钟 → 明明出好的图被判失败，只能重跑（白花钱）。
    现在上限放到 15 分钟；另外老默认值 300 会被当成"从没改过"（当时没有界面能改它），
    自动按新的 900 秒走，用户不用动任何配置。
    """
    raw = settings.get("rh_image_task_timeout", DEFAULT_TASK_TIMEOUT)
    try:
        value = int(raw)
    except (TypeError, ValueError):
        value = DEFAULT_TASK_TIMEOUT
    if value == 300:  # 2026-10-01 之前的默认值：视为未自定义
        value = DEFAULT_TASK_TIMEOUT
    return max(30, min(900, value))


def endpoint_for(model: str, channel: str, task: str) -> dict[str, Any]:
    if model == "local_moss":
        return {"local": True, "max_refs": 0}
    if model in OFFICIAL_MODELS:
        channel = "official"
    elif model in ADDED_MODELS:
        channel = "low"
    key = (model, channel, task)
    if key not in ENDPOINTS:
        raise ValueError(f"不支持的 RunningHub 生图组合：{model}/{channel}/{task}")
    return ENDPOINTS[key]


def reference_limit(model: str, task: str = "i2i") -> int:
    """这个生图模型在指定任务下最多能吃几张参考图。

    2026-10-01：旁白漫剧"多主体"要把主体图追加到基础参考图后面，追加前必须先知道
    这个模型的上限（千问 2.0 只有 3 张，GPT 系列能到 10 张），否则会直接触发
    提交期的"最多支持 N 张参考图"报错。查不到就按保守的 3 张算。
    """
    if model == "local_moss":
        return 0
    for channel in ("official", "low"):
        config = ENDPOINTS.get((str(model), channel, str(task)))
        if isinstance(config, dict):
            return max(1, int(config.get("max_refs", 10)))
    return 3


def build_payload(
    endpoint: dict[str, Any], prompt: str, aspect_ratio: str, resolution: str,
    quality: str, image_urls: list[str] | None = None,
) -> dict[str, Any]:
    supported = endpoint.get("aspects", ASPECTS)
    if endpoint.get("family") and aspect_ratio not in supported:
        raise ValueError(f"当前生图模型不支持 {aspect_ratio} 比例，请改用 GPT / 香蕉，或选择支持的画幅")
    limit = endpoint.get("max_refs", 10)
    if endpoint.get("max_refs") and len(image_urls or []) > limit:
        raise ValueError(f"当前生图模型最多支持 {limit} 张参考图；多图融合请改用 GPT 2.5 / GPT-2 / 香蕉")
    payload: dict[str, Any] = {"prompt": prompt, "resolution": resolution or "2k"}
    if aspect_ratio in ASPECTS:
        payload["aspectRatio"] = aspect_ratio
    if endpoint.get("quality"):
        payload["quality"] = quality or "medium"
    field = endpoint.get("image_field")
    if field:
        if not image_urls:
            raise ValueError("图生图端点需要至少一张参考图")
        payload[field] = image_urls[0] if field == "imageUrl" else image_urls[:10]
    if endpoint.get("family") == "mj":
        payload.pop("resolution", None)
        payload.update(endpoint["fixed"])
    elif endpoint.get("family") == "qwen":
        if resolution not in {"1k", "2k", ""}:
            raise ValueError("千问 2.0 支持标准 / 高清尺寸，请选择 1K 或 2K 档位")
        payload.pop("resolution", None)
        payload.pop("aspectRatio", None)
        payload.update(size=QWEN_SIZES[aspect_ratio][0 if resolution == "1k" else 1], imageNum=1)
    elif endpoint.get("family") in {"g26", "seedream55"}:
        w, h = map(int, aspect_ratio.split(":"))
        ratio = w / h
        tier = (resolution or "2k").lower()
        payload.pop("aspectRatio", None)
        if endpoint["family"] == "g26":
            pixels = {"1k": 1024 ** 2, "2k": 2048 ** 2, "4k": 8_294_400}.get(tier, 2048 ** 2)
            width = min(3840, math.floor(math.sqrt(pixels * ratio) / 16) * 16)
            height = min(3840, math.floor(math.sqrt(pixels / ratio) / 16) * 16)
            # A capped long edge also caps its matching short edge.
            width = min(width, math.floor(height * ratio / 16) * 16)
            height = min(height, math.floor(width / ratio / 16) * 16)
            payload.pop("resolution", None)
            payload["size"] = f"{width}x{height}"
        elif tier in {"3k", "4k"}:
            # The 3K preset ignores custom width and height on both sites.
            payload.update(resolution="3K", prompt=f"{prompt}\n画幅比例 {aspect_ratio}。")
        else:
            size = {"1k": 1024, "1.5k": 1536, "2k": 2048}.get(tier, 2048)
            payload.pop("resolution", None)
            payload.update(width=round(size * math.sqrt(ratio)), height=round(size / math.sqrt(ratio)))
    return payload


class RunningHubImageClient:
    def __init__(self) -> None:
        self._upload_cache: dict[tuple[str, bytes, str, int, int], tuple[float, str]] = {}
        self._upload_cache_lock = threading.RLock()

    @staticmethod
    def _retry_request(
        call: Any,
        action: str,
        attempts: int = 6,
        *,
        gate: Any | None = None,
        mode: str = "normal",
    ) -> requests.Response:
        """Retry transient TLS/network/429/5xx failures without losing the RH task."""
        last_error: Exception | None = None
        for attempt in range(attempts):
            response: requests.Response | None = None
            try:
                response = call()
                code: int | None = None
                try:
                    code = runninghub_error_code(response.json())
                except ValueError:
                    pass
                if response.status_code in RETRYABLE_HTTP_STATUS or code in RETRYABLE_RUNNINGHUB_CODES:
                    if gate is not None:
                        gate.penalize(mode) if hasattr(gate, "profiles") else gate.penalize()
                    detail = f"RunningHub {code}" if code in RETRYABLE_RUNNINGHUB_CODES else f"HTTP {response.status_code}"
                    raise RetryableRemoteError(detail, response=response)
                return response
            except (requests.RequestException, RetryableRemoteError) as exc:
                last_error = exc
                if isinstance(exc, requests.RequestException) and gate is not None:
                    gate.penalize(mode) if hasattr(gate, "profiles") else gate.penalize()
                if attempt + 1 >= attempts:
                    break
                retry_response = exc.response if isinstance(exc, RetryableRemoteError) else response
                time.sleep(retry_after_seconds(retry_response, attempt))
        raise RuntimeError(f"RunningHub {action}网络连接暂时失败，已自动重试：{last_error}") from last_error

    @staticmethod
    def _json(response: requests.Response, action: str) -> dict[str, Any]:
        if response.status_code >= 400:
            body = response.text[:300]
            if "<!doctype" in body.lower() or "<html" in body.lower():
                body = "返回了网页而不是 API JSON，请检查站点和接口配置"
            raise RuntimeError(f"RunningHub {action}失败 ({response.status_code})：{body}")
        try:
            data = response.json()
        except ValueError as exc:
            raise RuntimeError(f"RunningHub {action}返回的不是 JSON") from exc
        if not isinstance(data, dict):
            raise RuntimeError(f"RunningHub {action}返回格式不受支持")
        return data

    def _upload(self, path: Path, base: str, headers: dict[str, str], timeout: int) -> str:
        media_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        def upload() -> requests.Response:
            with path.open("rb") as handle:
                return requests.post(
                    f"{base}/openapi/v2/media/upload/binary",
                    headers=headers,
                    files={"file": (path.name, handle, media_type)},
                    timeout=min(timeout, 120),
                )

        with upload_gate.slot():
            response = self._retry_request(upload, "素材上传", gate=upload_gate)
        data = self._json(response, "素材上传")
        result = data.get("data")
        url = result.get("download_url") if isinstance(result, dict) else None
        if data.get("code") not in (0, "0") or not isinstance(url, str) or not url.strip():
            reason = data.get("errorMessage") or data.get("message") or data.get("msg")
            if not reason or str(reason).strip().lower() in {"ok", "success", "成功"}:
                reason = "服务没有返回素材链接"
            code = data.get("code")
            suffix = f"（错误码 {code}）" if code not in (None, "", 0, "0") else ""
            raise RuntimeError(f"RunningHub 素材上传失败{suffix}：{str(reason)[:350]}")
        upload_gate.reward()
        return url.strip()

    def _cached_upload(self, path: Path, base: str, headers: dict[str, str], timeout: int) -> str:
        stat = path.stat()
        account = hashlib.sha256(headers.get("Authorization", "").encode("utf-8")).digest()
        cache_key = (base, account, str(path.resolve()), int(stat.st_size), int(stat.st_mtime_ns))
        started = time.monotonic()
        with self._upload_cache_lock:
            cached = self._upload_cache.get(cache_key)
            # RunningHub's signed upload URLs expire in 24 hours. Leave time for queued tasks.
            if cached and started - cached[0] < 23 * 3600:
                return cached[1]
        url = self._upload(path, base, headers, timeout)
        with self._upload_cache_lock:
            self._upload_cache[cache_key] = (started, url)
            if len(self._upload_cache) > 256:
                oldest = next(iter(self._upload_cache))
                self._upload_cache.pop(oldest, None)
        return url

    def generate(
        self,
        settings: dict[str, Any],
        prompt: str,
        references: list[Path],
        aspect_ratio: str,
        *,
        concurrency_mode: str = "normal",
        cancel_check: Any = None,
        deadline_seconds: int | None = None,
    ) -> bytes:
        if str(settings.get("rh_image_model") or "") == "local_moss":
            if any(path and path.is_file() for path in references):
                raise RuntimeError("本地 MOSS 仅支持文生图，请断开参考图片后生成")
            configured_loras = settings.get("moss_loras")
            loras = (
                configured_loras
                if isinstance(configured_loras, dict)
                else {"moss_dream": 0.52, "moss_film": 0.70}
            )
            return moss_local.generate(
                prompt,
                aspect=aspect_ratio,
                resolution=str(settings.get("rh_image_resolution") or "1k"),
                steps=int(settings.get("moss_steps") or 35),
                loras=loras,
                negative=str(settings.get("moss_negative") or ""),
                cancel_check=cancel_check,
            )
        with image_gate.slot(concurrency_mode):
            result = self._generate(settings, prompt, references, aspect_ratio, concurrency_mode,
                                    cancel_check, deadline_seconds)
            image_gate.reward(concurrency_mode)
            return result

    def _generate(
        self,
        settings: dict[str, Any],
        prompt: str,
        references: list[Path],
        aspect_ratio: str,
        concurrency_mode: str,
        cancel_check: Any = None,
        deadline_seconds: int | None = None,
    ) -> bytes:
        selected_image_region = image_region(settings)
        key = active_key(settings, selected_image_region) or active_key(settings)
        if not key:
            raise RuntimeError("请先配置 RunningHub 企业级 API Key；标准模型生图目前建议使用海外站")
        base = image_base_url(settings)
        headers = {"Authorization": f"Bearer {key}"}
        request_timeout = int(settings.get("request_timeout", 180))
        task_timeout = int(deadline_seconds or task_deadline_seconds(settings))
        model = str(settings.get("rh_image_model") or "g2")
        channel = str(settings.get("rh_image_channel") or "low")
        usable_refs = [path for path in (references if model in ADDED_MODELS else references[:10]) if path and path.is_file()]
        task = "i2i" if usable_refs else "t2i"
        endpoint = endpoint_for(model, channel, task)
        # Validate model limits before uploading any reference or submitting a paid task.
        if model in ADDED_MODELS:
            build_payload(endpoint, prompt, aspect_ratio, str(settings.get("rh_image_resolution") or "2k"),
                          str(settings.get("rh_image_quality") or "medium"), ["reference"] * len(usable_refs))
        image_urls = [self._cached_upload(path, base, headers, request_timeout) for path in usable_refs]
        payload = build_payload(
            endpoint,
            prompt,
            aspect_ratio,
            str(settings.get("rh_image_resolution") or "2k"),
            str(settings.get("rh_image_quality") or "medium"),
            image_urls,
        )
        submit_path = endpoint.get("overseas_submit", endpoint["submit"]) if selected_image_region == "ai" else endpoint["submit"]
        response = self._retry_request(
            lambda: requests.post(
                f"{base}{submit_path}",
                headers={**headers, "Content-Type": "application/json"},
                json=payload,
                timeout=min(request_timeout, 120),
            ),
            "任务提交",
            gate=image_gate,
            mode=concurrency_mode,
        )
        data = self._json(response, "任务提交")
        task_id = str(data.get("taskId") or "")
        if not task_id:
            raise RuntimeError(f"RunningHub 任务提交失败：{data.get('errorMessage') or data.get('message') or data}")
        # 打两条日志（提交 / 出图）：用户反馈"四个封面像是一个接一个跑"时，
        # 拿这个时间戳就能分清是我们这边排队，还是 RunningHub 那头在排队。
        submitted_at = time.time()
        print(f"[RunningHub 生图] 提交 task={task_id} ratio={aspect_ratio} "
              f"t={time.strftime('%H:%M:%S')}", flush=True)

        deadline = time.time() + task_timeout
        last_query_error = ""
        while time.time() < deadline:
            # 用户点了「取消」就别再等它了（远端任务由 RunningHub 自己收尾）。
            if cancel_check is not None and cancel_check():
                raise RuntimeError("已取消生成")
            try:
                query = self._retry_request(
                    lambda: requests.post(
                        f"{base}/openapi/v2/query",
                        headers={**headers, "Content-Type": "application/json"},
                        json={"taskId": task_id},
                        timeout=min(request_timeout, 60),
                    ),
                    "任务查询",
                    attempts=3,
                    gate=image_gate,
                    mode=concurrency_mode,
                )
                status_data = self._json(query, "任务查询")
                last_query_error = ""
            except RuntimeError as exc:
                # The remote task keeps running even if one HTTPS poll hits an
                # SSL EOF. Keep the task id alive until the full deadline.
                last_query_error = str(exc)
                time.sleep(3)
                continue
            status = str(status_data.get("status") or "").upper()
            results = status_data.get("results") or []
            url = next((str(item.get("url")) for item in results if isinstance(item, dict) and item.get("url")), "")
            # 只要它已经给了图片地址就认成功：实测偶尔状态字段是空的/还是旧值，
            # 但图早就出好了 —— 以前只认 status == SUCCESS，于是界面上一直转圈。
            if url and status not in {"FAILED", "ERROR", "CANCELLED"}:
                print(f"[RunningHub 生图] 出图 task={task_id} ratio={aspect_ratio} "
                      f"等待 {time.time() - submitted_at:.1f}s t={time.strftime('%H:%M:%S')}", flush=True)
                download = self._retry_request(
                    lambda: requests.get(url, timeout=min(request_timeout, 120)),
                    "结果下载",
                )
                download.raise_for_status()
                return download.content
            if status == "SUCCESS":
                raise RuntimeError("RunningHub 任务成功但没有返回图片 URL")
            if status in {"FAILED", "ERROR", "CANCELLED"}:
                print(f"[RunningHub 生图] 失败 task={task_id} status={status} "
                      f"等待 {time.time() - submitted_at:.1f}s", flush=True)
                raise RuntimeError(f"RunningHub 生图失败：{status_data.get('errorMessage') or status_data.get('message') or status_data}")
            time.sleep(2)
        suffix = f"；最后一次查询错误：{last_query_error}" if last_query_error else ""
        raise TimeoutError(
            f"RunningHub 生图任务超时（等待 {task_timeout} 秒仍未返回，任务 ID：{task_id}）{suffix}"
            "。多数是平台排队较慢，点这一组的「重新生成本组」重跑即可。"
        )


rh_image_client = RunningHubImageClient()
