from __future__ import annotations

import random
import threading
import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from email.utils import parsedate_to_datetime
from typing import Any, Iterator


RETRYABLE_HTTP_STATUS = {429, 500, 502, 503, 504}
RETRYABLE_RUNNINGHUB_CODES = {421, 1003, 1005, 1010, 1011, 1012, 1520}
_image_mode: ContextVar[str] = ContextVar("shuziren_image_mode", default="normal")


class RetryableRemoteError(RuntimeError):
    def __init__(self, message: str, response: Any | None = None) -> None:
        super().__init__(message)
        self.response = response


def current_image_mode() -> str:
    return _image_mode.get()


@contextmanager
def image_concurrency_mode(mode: str) -> Iterator[None]:
    token = _image_mode.set(mode)
    try:
        yield
    finally:
        _image_mode.reset(token)


def runninghub_error_code(data: Any) -> int | None:
    if not isinstance(data, dict):
        return None
    raw = data.get("code")
    try:
        return int(raw)
    except (TypeError, ValueError):
        return None


def retry_after_seconds(response: Any | None, attempt: int) -> float:
    header = str(getattr(response, "headers", {}).get("Retry-After") or "").strip()
    if header:
        try:
            return max(0.0, min(120.0, float(header)))
        except ValueError:
            try:
                target = parsedate_to_datetime(header)
                return max(0.0, min(120.0, target.timestamp() - time.time()))
            except (TypeError, ValueError, OverflowError):
                pass
    base = min(60.0, float(2 ** max(0, attempt)))
    return base + random.uniform(0.0, min(1.0, base * 0.1))


@dataclass(frozen=True)
class GateProfile:
    initial: int
    maximum: int
    minimum: int = 1
    grow_by: int = 1
    grow_every: int = 12


class AdaptiveGate:
    """A process-wide, shrinkable concurrency gate.

    Unlike ``threading.Semaphore``, the current limit can shrink while requests
    are running. New requests wait until the active count falls below the new
    limit, so a rate-limit response never requires cancelling paid work.
    """

    def __init__(self, name: str, profile: GateProfile) -> None:
        self.name = name
        self.profile = profile
        self._condition = threading.Condition(threading.RLock())
        self._active = 0
        self._current = max(profile.minimum, min(profile.initial, profile.maximum))
        self._successes = 0

    @property
    def current_limit(self) -> int:
        with self._condition:
            return self._current

    @property
    def active(self) -> int:
        with self._condition:
            return self._active

    def acquire(self, timeout: float | None = None) -> bool:
        """占一个名额，返回是否真的占到了。

        timeout=None 表示一直等（原来的行为，其它调用方不变）；给秒数就最多等这么久。
        长篇剧情"点了取消却一直卡在正在停止"就是这个死等造成的：线程在等显卡名额时
        看不到停止标记，得等别的视频任务跑完才能轮到它醒过来。
        """
        with self._condition:
            if timeout is None:
                self._condition.wait_for(lambda: self._active < self._current)
            elif not self._condition.wait_for(lambda: self._active < self._current, timeout):
                return False
            self._active += 1
            return True

    def release(self) -> None:
        with self._condition:
            self._active = max(0, self._active - 1)
            self._condition.notify_all()

    @contextmanager
    def slot(self) -> Iterator[None]:
        self.acquire()
        try:
            yield
        finally:
            self.release()

    def reward(self) -> None:
        with self._condition:
            self._successes += 1
            if self._current < self.profile.maximum and self._successes >= self.profile.grow_every:
                self._current = min(self.profile.maximum, self._current + self.profile.grow_by)
                self._successes = 0
                self._condition.notify_all()

    def penalize(self) -> None:
        with self._condition:
            self._current = max(self.profile.minimum, self._current // 2)
            self._successes = 0
            self._condition.notify_all()

    def reset(self) -> None:
        """Test/support hook: restore the configured starting limit."""
        with self._condition:
            self._current = max(self.profile.minimum, min(self.profile.initial, self.profile.maximum))
            self._successes = 0
            self._condition.notify_all()


class ConcurrentAdaptiveGate:
    """Adaptive gate where normal and bulk requests may run side by side.

    Different LLM routes (a single interactive optimize, a bulk storyboard
    refresh, an e-commerce relay batch) all share the same remote endpoint. Each
    mode keeps its own adaptive concurrency limit so a rate-limit still backs
    off that mode alone, but normal and bulk are no longer mutually exclusive:
    while one route is generating prompts, a text optimization from another part
    of the app can still run. A global ceiling keeps the combined load bounded.
    """

    def __init__(self, name: str, profiles: dict[str, GateProfile]) -> None:
        if not profiles:
            raise ValueError("profiles must not be empty")
        self.name = name
        self.profiles = profiles
        self.max_combined = max(profile.maximum for profile in profiles.values())
        self._condition = threading.Condition(threading.RLock())
        self._current = {
            mode: max(profile.minimum, min(profile.initial, profile.maximum))
            for mode, profile in profiles.items()
        }
        self._successes = {mode: 0 for mode in profiles}
        self._waiting = {mode: 0 for mode in profiles}
        self._active = {mode: 0 for mode in profiles}
        self._combined_active = 0

    def _profile(self, mode: str) -> GateProfile:
        if mode not in self.profiles:
            raise ValueError(f"unsupported {self.name} mode: {mode}")
        return self.profiles[mode]

    def current_limit(self, mode: str) -> int:
        with self._condition:
            self._profile(mode)
            return self._current[mode]

    @property
    def active(self) -> int:
        with self._condition:
            return self._combined_active

    def acquire(self, mode: str = "normal") -> None:
        self._profile(mode)
        with self._condition:
            self._waiting[mode] += 1
            try:
                def ready() -> bool:
                    return (
                        self._active[mode] < self._current[mode]
                        and self._combined_active < self.max_combined
                    )

                self._condition.wait_for(ready)
                self._active[mode] += 1
                self._combined_active += 1
            finally:
                self._waiting[mode] -= 1

    def release(self, mode: str = "normal") -> None:
        with self._condition:
            self._active[mode] = max(0, self._active[mode] - 1)
            self._combined_active = max(0, self._combined_active - 1)
            self._condition.notify_all()

    @contextmanager
    def slot(self, mode: str = "normal") -> Iterator[None]:
        self.acquire(mode)
        try:
            yield
        finally:
            self.release(mode)

    def reward(self, mode: str = "normal") -> None:
        profile = self._profile(mode)
        with self._condition:
            self._successes[mode] += 1
            if self._current[mode] < profile.maximum and self._successes[mode] >= profile.grow_every:
                self._current[mode] = min(profile.maximum, self._current[mode] + profile.grow_by)
                self._successes[mode] = 0
                self._condition.notify_all()

    def penalize(self, mode: str = "normal") -> None:
        profile = self._profile(mode)
        with self._condition:
            self._current[mode] = max(profile.minimum, self._current[mode] // 2)
            self._successes[mode] = 0
            self._condition.notify_all()

    def reset(self) -> None:
        with self._condition:
            for mode, profile in self.profiles.items():
                self._current[mode] = max(profile.minimum, min(profile.initial, profile.maximum))
                self._successes[mode] = 0
                self._active[mode] = 0
            self._combined_active = 0
            self._condition.notify_all()


llm_gate = ConcurrentAdaptiveGate(
    "RunningHub LLM",
    {
        "normal": GateProfile(initial=16, maximum=32, minimum=4, grow_by=4, grow_every=16),
        # 2026-10-01：批量档被平台限流打到最低档（4 路）后，以前要累计 16 次成功才 +8，
        # 爬回来太慢（用户看着"只有三四路并发"）。改成成功 8 次就 +8，恢复快一倍；
        # 最低档仍是 4（不硬顶平台上限，避免持续 429 反而更慢）。
        "bulk": GateProfile(initial=48, maximum=64, minimum=4, grow_by=8, grow_every=8),
    },
)

image_gate = ConcurrentAdaptiveGate(
    "RunningHub image",
    {
        "normal": GateProfile(initial=8, maximum=12, minimum=4, grow_by=1, grow_every=8),
        "bulk": GateProfile(initial=16, maximum=24, minimum=4, grow_by=2, grow_every=8),
        # AI 封面单独一档：一次可能同时画好几张（一键发布里四种比例一起发），
        # 实测 24 路并发生图没问题，就给到 24（真被平台限流时这个门会自己缩回去）。
        "cover": GateProfile(initial=24, maximum=24, minimum=4, grow_by=1, grow_every=8),
    },
)

upload_gate = AdaptiveGate(
    "RunningHub upload", GateProfile(initial=4, maximum=6, minimum=2, grow_by=1, grow_every=8)
)
narrative_group_gate = AdaptiveGate(
    "narrative rewrite groups", GateProfile(initial=4, maximum=8, minimum=1, grow_by=1, grow_every=4)
)
video_gate = AdaptiveGate(
    "local ComfyUI video", GateProfile(initial=1, maximum=1, minimum=1, grow_by=1, grow_every=1)
)
