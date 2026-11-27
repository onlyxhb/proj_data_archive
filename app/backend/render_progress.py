"""Read-only ComfyUI progress; never alters a graph, queue or sampling settings."""
from __future__ import annotations

import json
import threading
import time
import uuid
from contextvars import ContextVar
from copy import deepcopy
from typing import Any

from .config import settings_store

render_owner: ContextVar[tuple[str, str]] = ContextVar("render_owner", default=("", ""))


class RenderProgress:
    def __init__(self) -> None:
        self.client_id = uuid.uuid4().hex
        self.lock = threading.RLock()
        self.records: dict[str, dict[str, Any]] = {}
        self.events: dict[str, list[dict[str, Any]]] = {}
        self.cancelled_owners: set[str] = set()
        self.active = ""
        self.connected = False
        self.thread: threading.Thread | None = None

    def start(self) -> None:
        with self.lock:
            if self.thread and self.thread.is_alive():
                return
            self.thread = threading.Thread(target=self._listen, name="render-progress", daemon=True)
            self.thread.start()

    def register(self, prompt_id: str, graph: dict, owner: tuple[str, str] | None = None) -> None:
        # Only retain node types and pass boundaries, never prompts or user media.
        try:
            nodes = {}
            for key, node in graph.items():
                if not isinstance(node, dict):
                    continue
                inputs = node.get("inputs") or {}
                guider = inputs.get("guider")
                upstream = graph.get(str(guider[0]), {}) if isinstance(guider, list) and guider else {}
                nodes[str(key)] = {
                    "kind": str(node.get("class_type", "")),
                    "transition": int(inputs.get("transition_step") or 0),
                    "stage": 2 if "2nd" in str(upstream.get("class_type", "")) else 0,
                }
            job_id, project_id = owner or render_owner.get()
            with self.lock:
                self.records[prompt_id] = {"prompt_id": prompt_id, "job_id": job_id,
                    "project_id": project_id, "phase": "queued", "message": "等待视频引擎执行",
                    "step": 0, "total": 0, "pass": 0, "sampling_fraction": 0.0, "node": "", "nodes": nodes,
                    "updated_at": time.time()}
                for event in self.events.pop(prompt_id, []):
                    self._event(event)
                while len(self.records) > 128:
                    self.records.pop(next(iter(self.records)))
            self.start()
        except Exception:
            # A display failure must never fail or resubmit a generation task.
            return

    def _event(self, event: dict) -> None:
        kind, data = event.get("type"), event.get("data") or {}
        if not isinstance(data, dict):
            return
        prompt_id = str(data.get("prompt_id") or "")
        if not prompt_id:
            return  # Do not attribute unscoped events to another project's task.
        with self.lock:
            record = self.records.get(prompt_id)
            if record is None:
                if len(self.events) >= 16 and prompt_id not in self.events:
                    self.events.pop(next(iter(self.events)))
                self.events.setdefault(prompt_id, []).append(event)
                self.events[prompt_id] = self.events[prompt_id][-32:]
                return
            record["updated_at"] = time.time()
            if str(record.get("job_id") or "") in self.cancelled_owners:
                return
            if kind in {"execution_start", "executing", "progress"}:
                self.active = prompt_id
            if kind in {"execution_success", "execution_error", "execution_interrupted"} or (
                kind == "executing" and data.get("node") is None
            ):
                record.update(phase="finished", message="视频引擎执行结束", step=0, total=0)
                if self.active == prompt_id:
                    self.active = ""
                return
            node_id = str(data.get("node") or record["node"])
            node = record["nodes"].get(node_id, {})
            node_kind = node.get("kind", "")
            if kind == "execution_start":
                record.update(phase="loading", message="正在启动视频任务，加载模型与素材")
            elif kind == "executing":
                message = "正在处理视频素材"
                phase = "preparing"
                if "Sampler" in node_kind and node_kind not in {"KSamplerSelect"}:
                    phase, message = "starting", "正在准备采样，等待首步"
                elif "Decode" in node_kind:
                    phase, message = "decoding", "正在解码画面与音频"
                elif any(word in node_kind for word in ("Save", "VideoCombine")):
                    phase, message = "saving", "正在保存视频"
                elif any(word in node_kind for word in ("Loader", "CLIP", "Encode")):
                    phase, message = "loading", "正在加载模型、编码提示词与素材"
                record.update(node=node_id, phase=phase, message=message, step=0, total=0, **{"pass": 0})
            elif kind == "progress" and "Sampler" in node_kind and node_kind != "KSamplerSelect":
                try:
                    value, maximum = int(data["value"]), int(data["max"])
                except (KeyError, TypeError, ValueError):
                    return
                if maximum <= 0:
                    return
                value = max(0, min(value, maximum))
                transition = node.get("transition", 0)
                stage = int(node.get("stage") or 1)
                total, step = maximum, value
                if stage != 2 and 0 < transition < maximum:
                    if value <= transition:
                        total = transition
                    else:
                        stage, total, step = 2, maximum - transition, value - transition
                label = "二采" if stage == 2 else "一采"
                fraction = (int(stage == 2) + step / total) / 2
                record.update(node=node_id, phase="sampling", message=f"{label} {step}/{total} 步",
                              step=step, total=total, **{"pass": stage},
                              sampling_fraction=max(record["sampling_fraction"], fraction))

    def snapshot(self) -> dict:
        self.start()
        with self.lock:
            record = self.records.get(self.active)
            public = {key: deepcopy(value) for key, value in record.items() if key != "nodes"} if record else None
            return {"connected": self.connected, "active": public}

    def prompt_snapshot(self, prompt_id: str) -> dict | None:
        with self.lock:
            record = self.records.get(str(prompt_id))
            return {key: deepcopy(value) for key, value in record.items() if key != "nodes"} if record else None

    def finish_owner(self, job_id: str) -> None:
        """Clear progress owned by a terminated job so stale steps never remain active."""
        owner = str(job_id or "")
        if not owner:
            return
        with self.lock:
            self.cancelled_owners.add(owner)
            for prompt_id, record in self.records.items():
                if str(record.get("job_id") or "") != owner or record.get("phase") == "finished":
                    continue
                record.update(
                    phase="finished", message="任务已结束", step=0, total=0,
                    updated_at=time.time(), **{"pass": 0},
                )
                if self.active == prompt_id:
                    self.active = ""

    def _listen(self) -> None:
        from websockets.sync.client import connect
        while True:
            try:
                base = str(settings_store.load().get("comfy_url") or "http://127.0.0.1:8188").rstrip("/")
                url = base.replace("https://", "wss://", 1).replace("http://", "ws://", 1)
                url += f"/ws?clientId={self.client_id}"
                with connect(url, open_timeout=5, max_size=32 * 1024 * 1024, proxy=None) as socket:
                    with self.lock:
                        self.connected = True
                    for raw in socket:
                        if isinstance(raw, str):
                            try:
                                self._event(json.loads(raw))
                            except (ValueError, TypeError, AttributeError):
                                continue
            except Exception:
                pass
            finally:
                with self.lock:
                    self.connected = False
                    self.active = ""  # Never display stale steps after an engine restart.
            time.sleep(2)


render_progress = RenderProgress()
