"""智能配音模块（IndexTTS-2.5）：worker 进程管理 + 任务队列 + 音色库。

为什么是独立进程：主程序是 Python 3.13 + torch 2.12，IndexTTS 要用它自带的
Python 3.10 + torch 2.8 环境，两套解释器没法共存；而且进程退出＝显存 100%
归还，所以"跑完一批、空闲一会儿就退"能保证视频模块随时拿得到显卡。

与既有模块的关系（三条铁律）：
1. 本文件是新增文件，不改任何旧模块代码；
2. 整个配音批次共用一次 `runtime_limits.video_gate`——本地视频生成在跑时配音
   整批排队，配音在跑时视频也会等（视频侧本来就走同一个门），彻底避免抢显存；
   同批内部仍按用户选的并发数真并行（这个门只有 1 个名额，所以只能占一次）。
3. 接口全部挂在 /api/tts/* 下，落在 main.py"默认拦截 + 白名单放行"的外面，
   所以免费版/未激活天然锁住，不需要改白名单。
"""
from __future__ import annotations

import atexit
import importlib.util
import json
import os
import re
import secrets
import socket
import subprocess
import threading
import time
import uuid
from collections import deque
from pathlib import Path
from typing import Any, Callable

from fastapi import APIRouter, Body, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

from .config import DATA_DIR, FFMPEG, FFPROBE, ROOT, atomic_json_write
from .runtime_limits import video_gate


TTS_ROOT = ROOT / "tts"
WORKER_PATH = TTS_ROOT / "worker" / "tts_worker.py"
VENV_PYTHON = TTS_ROOT / "index-tts" / ".venv" / "Scripts" / "python.exe"
EXAMPLES_DIR = TTS_ROOT / "index-tts" / "examples"
VOICE_BANK_DIR = TTS_ROOT / "voice_bank" / "zhisheng"
VOICE_BANK_MANIFEST = VOICE_BANK_DIR / "manifest.json"
LEGACY_VOICE_BANK_DIR = TTS_ROOT / "voice_bank" / "aishell3"
LEGACY_VOICE_BANK_MANIFEST = LEGACY_VOICE_BANK_DIR / "manifest.json"

# Windows 上起子进程不隐藏窗口就会闪黑框（后台没有控制台时更明显）—— 统一带上这个标志。
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

TTS_DATA_DIR = DATA_DIR / "tts"
VOICES_DIR = TTS_DATA_DIR / "voices"
OUT_DIR = TTS_DATA_DIR / "out"
SETTINGS_PATH = TTS_DATA_DIR / "settings.json"

DEFAULT_BEAMS = 3
DEFAULT_CONCURRENCY = 1
MAX_CONCURRENCY = 2
WORKER_IDLE_SECONDS = 120  # worker 空闲多久自己退出、把显存还给视频模块
LOAD_TIMEOUT_SECONDS = 600.0
JOB_TIMEOUT_SECONDS = 3600.0
HISTORY_LIMIT = 200

# 计算精度（用户可选）：FP32 / BF16 用的是同一份模型权重，只是计算精度不同，
# 不是"完整版/阉割版"。auto = 显存够（>=12GB）用 FP32，不够才降到 BF16。
PRECISIONS = ("auto", "fp32", "bf16")

TERMINAL_STATUS = {"complete", "error", "cancelled"}
VOICE_ID_RE = re.compile(r"^[A-Za-z0-9_\-]{1,64}$")

LANGS = {"zh", "en", "ja", "es", "ar"}

_SENTENCE_PROGRESS_RE = re.compile(r"speech\s+synthesis\s+(\d+)\s*/\s*(\d+)", re.I)
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")


def _zh_progress(desc: Any) -> str:
    """worker 透传的是引擎内部的英文进度，界面上只留中文。"""
    text = str(desc or "").strip()
    match = _SENTENCE_PROGRESS_RE.search(text)
    if match:
        return f"正在合成第 {match.group(1)}/{match.group(2)} 句…"
    if text and _CJK_RE.search(text):
        return text
    return "正在合成…"


# ---------------------------------------------------------------- 显卡门
# 配音整个批次只占一次 video_gate（它是容量 1 的互斥门）：同批的并发任务共用
# 这一次占用，所以"并发 2"真的能并行；视频生成期间整批排队等它结束，反之
# 配音在跑时视频也插不进来（否则两套模型抢显存，客户那边就是黑窗口崩掉）。
_gpu_lock = threading.Condition()
_gpu_active = 0    # 正在占用显卡门的配音任务数
_gpu_owner_job = ""  # 哪个配音任务正在负责 acquire 显卡门
_gpu_held = False   # 显卡门当前是否由配音持有（对外报状态用）
_gpu_hold = None    # 往主队列放的"占显卡"占位任务句柄（让别的模块显示"排队中"）


def _hold_shared_queue() -> None:
    """往主生成队列放一条"智能配音占用显卡"的占位任务。

    配音跑在独立 worker 里、不在主 job_manager 中，不占位的话：
    别的模块提交视频任务时判定"没有视频在跑"，会先被放行成"运行中"，
    其实只是卡在显存门外（用户看到"配音在跑，数字人项目还显示运行中"）；
    共享队列里也看不到配音这条。
    """
    global _gpu_hold
    if _gpu_hold is not None:
        return
    try:
        from .jobs import job_manager
        _gpu_hold = job_manager.hold_video_slot(
            "tts", "智能配音", kind="tts_video",
            message="智能配音生成中（占用显卡）· 要停止请回到智能配音页面")
    except Exception:  # noqa: BLE001 - 占位失败不能影响配音本身
        _gpu_hold = None


def _release_shared_queue() -> None:
    global _gpu_hold
    hold, _gpu_hold = _gpu_hold, None
    if hold is None:
        return
    try:
        hold.release()
    except Exception:  # noqa: BLE001
        pass


def _acquire_gpu_slot(job_id: str) -> bool:
    global _gpu_active, _gpu_owner_job, _gpu_held
    with _gpu_lock:
        if _gpu_active > 0:
            # 同批已经有任务占着门：共用这一次占用。
            _gpu_active += 1
            return True
        while _gpu_owner_job:
            _gpu_lock.wait(0.5)
        _gpu_owner_job = str(job_id)
    video_gate.acquire()
    with _gpu_lock:
        stale_owner = _gpu_owner_job != str(job_id)
        if stale_owner:
            _gpu_lock.notify_all()
            acquired = False
        else:
            _gpu_owner_job = ""
            acquired = True
            _gpu_held = True
            _gpu_active += 1
            _hold_shared_queue()  # 拿到门后立刻挂共享队列，避免无主占用窗口
            _gpu_lock.notify_all()
    if not acquired:
        video_gate.release()
        return False
    return True


def _reconcile_stale_gpu_slot(active_job_ids: set[str]) -> bool:
    """Release a TTS GPU reservation after every owning job reached a terminal state."""
    global _gpu_active, _gpu_owner_job, _gpu_held
    with _gpu_lock:
        if active_job_ids:
            return False
        if _gpu_active == 0 and not _gpu_owner_job and not _gpu_held and _gpu_hold is None:
            return False
        held = _gpu_held
        _gpu_active = 0
        _gpu_owner_job = ""
        _gpu_held = False
        _gpu_lock.notify_all()
    _release_shared_queue()
    if held:
        video_gate.release()
    return True


def _release_gpu_slot() -> None:
    global _gpu_active, _gpu_held
    with _gpu_lock:
        _gpu_active = max(0, _gpu_active - 1)
        if _gpu_active:
            return
        _gpu_held = False
    _release_shared_queue()
    video_gate.release()


def _video_is_generating() -> bool:
    """显卡门被占着，且不是配音自己占的——即视频正在生成。"""
    with _gpu_lock:
        if _gpu_held:
            return False
    return video_gate.active > 0


def _now() -> float:
    return time.time()


def _public_job(job: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value for key, value in job.items()
        if key not in {"text", "voice_path", "out_path"}
    } | {"text": job.get("text", "")}


def _normalize_beams(value: Any) -> int:
    try:
        beams = int(value)
    except (TypeError, ValueError):
        beams = DEFAULT_BEAMS
    return max(1, min(3, beams))


def _normalize_speed(value: Any) -> float:
    try:
        speed = float(value)
    except (TypeError, ValueError):
        speed = 1.0
    return max(0.5, min(2.0, round(speed, 3)))


def _normalize_lang(value: Any) -> str:
    lang = str(value or "zh").strip().lower()
    return lang if lang in LANGS else "zh"


# 情感控制是 IndexTTS-2.5 的官方独立参数（docs/README2.5_ZH.md 第 286-355 行）：
#   voice  = 默认，完全跟参考音色自带的情感（老行为，一个字都不改）
#   text   = 用 QwenEmotion 从文案里自动判情绪（官方建议 emo_alpha≈0.6）
#   vector = 手动 8 维情感强度 [高兴,愤怒,悲伤,害怕,厌恶,忧郁,惊讶,平静]
EMO_MODES = ("voice", "text", "vector")
EMO_KEYS = ("高兴", "愤怒", "悲伤", "害怕", "厌恶", "忧郁", "惊讶", "平静")


def _normalize_emo(item: dict[str, Any]) -> dict[str, Any]:
    mode = str(item.get("emo_mode") or "voice").strip().lower()
    if mode not in EMO_MODES:
        mode = "voice"
    try:
        alpha = float(item.get("emo_alpha"))
    except (TypeError, ValueError):
        alpha = 0.6
    payload: dict[str, Any] = {"mode": mode, "alpha": max(0.0, min(1.0, round(alpha, 3)))}
    if mode == "text":
        # 留空就用配音文案本身当情感文本（官方 use_emo_text 的默认行为）。
        payload["text"] = str(item.get("emo_text") or "").strip()[:400]
    elif mode == "vector":
        raw = item.get("emo_vector")
        if not isinstance(raw, (list, tuple)) or len(raw) != len(EMO_KEYS):
            raw = [0.0] * len(EMO_KEYS)
        vector: list[float] = []
        for value in raw:
            try:
                vector.append(max(0.0, min(1.0, round(float(value), 4))))
            except (TypeError, ValueError):
                vector.append(0.0)
        payload["vector"] = vector
    return payload


def _source_label(value: str) -> str:
    """上传文件名只用来记一句"这条声线是从哪个文件来的"，去掉路径和怪字符。"""
    raw = Path(str(value or "")).name.strip()
    cleaned = re.sub(r"[^\w\u4e00-\u9fff.\- ]", "", raw)
    return cleaned[:80] or "参考音频"


# ---------------------------------------------------------------- 音色库

def _voice_url(voice_id: str) -> str:
    return f"/api/tts/voices/{voice_id}/audio"


# 内置音色 = 官方仓库（index-tts/index-tts，tag v2.0.0）examples/ 里那批示例音频。
# 逐个比对过 SHA-256 与官方 Git-LFS 指针：voice_01…09 / 11 / 12 与官方完全一致
# （官方仓库里也只有这些编号，没有 voice_10），任何人都能从官方仓库拉到同一份文件，
# 不涉及"拿别人包里的音色"。
# 注意：voice_13 不在官方仓库任何 tag 里（是后来被塞进来、来源不明的文件）：
# 已从内置列表移除，文件也移出了软件目录（见 _dev_docs/_ttsprobe/quarantine_voice_13.wav）。
#
# 命名：编号用官方文件名（voice_0X），描述词按用户听感定（2026-09-19 按用户意见把 04 的
# "轻柔"换成偏男声的"磁性"，其余沿用原来那批描述词）。
BUILTIN_VOICE_IDS: tuple[str, ...] = (
    "voice_01", "voice_02", "voice_03", "voice_04", "voice_05", "voice_06",
    "voice_07", "voice_08", "voice_11", "voice_09", "voice_12",
)

BUILTIN_VOICE_NAMES: dict[str, str] = {
    "voice_01": "粗狂的男反派声音",
    "voice_02": "年轻的威严女声",
    "voice_03": "年轻的大小姐女声",
    "voice_04": "恶搞的反派男声",
    "voice_05": "备用音色 05（不参与自动选角）",
    "voice_06": "备用音色 06（不参与自动选角）",
    "voice_07": "年轻的正派男声",
    "voice_08": "年轻的大家闺秀女声",
    "voice_09": "年轻的正常女声",
    "voice_11": "年轻的大家闺秀女声02",
    "voice_12": "年轻的有力男声",
}

BUILTIN_VOICE_NOTES: dict[str, str] = {
    "voice_01": "官方示例音频 v2.0.0 · 2.4 秒",
    "voice_02": "官方示例音频 v2.0.0 · 2.9 秒",
    "voice_03": "官方示例音频 v2.0.0 · 2.1 秒",
    "voice_04": "官方示例音频 v2.0.0 · 2.3 秒",
    "voice_05": "官方示例音频 v2.0.0 · 8.4 秒（样本长，适合长文案）",
    "voice_06": "官方示例音频 v2.0.0 · 6.2 秒",
    "voice_07": "官方示例音频 v2.0.0 · 2.0 秒",
    "voice_08": "官方示例音频 v2.0.0 · 1.5 秒",
    "voice_09": "官方示例音频 v2.0.0 · 10.2 秒（最长，克隆最稳）",
    "voice_11": "官方示例音频 v2.0.0 · 7.9 秒",
    "voice_12": "官方示例音频 v2.0.0 · 2.7 秒",
}


def builtin_voices() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    if not EXAMPLES_DIR.is_dir():
        return items
    paths = {path.stem: path for path in EXAMPLES_DIR.glob("voice_*.wav")}
    for voice_id in BUILTIN_VOICE_IDS:
        path = paths.get(voice_id)
        # 只认白名单里的官方文件：目录里混进别的音频也不会被当成内置音色上架
        if path is None:
            continue
        suffix = voice_id.replace("voice_", "")
        items.append({
            "id": voice_id,
            "name": BUILTIN_VOICE_NAMES.get(voice_id) or f"内置音色 {suffix}",
            "note": BUILTIN_VOICE_NOTES.get(voice_id, ""),
            "kind": "builtin",
            "created_at": None,
            "source": "",
            "audio_url": _voice_url(voice_id),
        })
    return items


def user_voices() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    if not VOICES_DIR.is_dir():
        return items
    for folder in sorted(VOICES_DIR.iterdir()):
        meta_path = folder / "meta.json"
        ref_path = folder / "ref.wav"
        if not folder.is_dir() or not meta_path.is_file() or not ref_path.is_file():
            continue
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            meta = {}
        if not isinstance(meta, dict):
            meta = {}
        items.append({
            "id": folder.name,
            "name": str(meta.get("name") or folder.name),
            "kind": "user",
            "seconds": meta.get("seconds"),
            "created_at": meta.get("created_at"),
            "source": str(meta.get("source") or ""),
            "audio_url": _voice_url(folder.name),
        })
    items.sort(key=lambda item: str(item.get("created_at") or ""), reverse=True)
    return items


def bank_voices() -> list[dict[str, Any]]:
    try:
        payload = json.loads(VOICE_BANK_MANIFEST.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    result: list[dict[str, Any]] = []
    for item in payload.get("voices") or []:
        if not isinstance(item, dict):
            continue
        voice_id = str(item.get("id") or "")
        path = VOICE_BANK_DIR / str(item.get("file") or "")
        if not VOICE_ID_RE.match(voice_id) or not path.is_file():
            continue
        gender = "男声" if item.get("gender") == "male" else "女声"
        age = {"A": "儿童", "B": "青年", "C": "中年", "D": "年长"}.get(
            str(item.get("age_group")), str(item.get("age_group") or "")
        )
        tone = str(item.get("tone") or "").strip()
        result.append({
            **item,
            "name": str(item.get("name") or f"{payload.get('dataset') or '公开音色'} · {age}{gender}"),
            "kind": "bank",
            "seconds": item.get("duration"),
            "note": " · ".join(part for part in (age + gender, tone) if part),
            "audio_url": _voice_url(voice_id),
        })
    return result


def voice_catalog() -> dict[str, list[dict[str, Any]]]:
    return {"builtin": builtin_voices(), "bank": bank_voices(), "user": user_voices()}


def _require_voice_id(value: str) -> str:
    raw = str(value or "").strip()
    if not VOICE_ID_RE.match(raw):
        raise HTTPException(status_code=400, detail="音色编号不合法")
    return raw


def _voice_path(voice_id: str) -> Path:
    raw = _require_voice_id(voice_id)
    if raw.startswith("voice_"):
        candidate = EXAMPLES_DIR / f"{raw}.wav"
        if candidate.is_file():
            return candidate
    if raw.startswith("bank_"):
        for bank_dir, manifest in (
            (VOICE_BANK_DIR, VOICE_BANK_MANIFEST),
            (LEGACY_VOICE_BANK_DIR, LEGACY_VOICE_BANK_MANIFEST),
        ):
            try:
                payload = json.loads(manifest.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            item = next((row for row in payload.get("voices") or []
                         if isinstance(row, dict) and row.get("id") == raw), None)
            if item:
                candidate = (bank_dir / str(item.get("file") or "")).resolve()
                if candidate.parent == bank_dir.resolve() and candidate.is_file():
                    return candidate
    candidate = VOICES_DIR / raw / "ref.wav"
    if candidate.is_file():
        return candidate
    raise HTTPException(status_code=404, detail=f"找不到音色：{raw}")


def _ffmpeg_to_wav(source: Path, destination: Path) -> None:
    """把上传的参考音频转成 22.05kHz 单声道 wav（最多取前 20 秒）。"""
    destination.parent.mkdir(parents=True, exist_ok=True)
    command = [
        str(FFMPEG), "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(source), "-t", "20", "-ac", "1", "-ar", "22050", str(destination),
    ]
    result = subprocess.run(
        command, capture_output=True, text=True, timeout=300, creationflags=_NO_WINDOW,
    )
    if result.returncode != 0 or not destination.is_file():
        detail = (result.stderr or "").strip()[-400:]
        raise HTTPException(status_code=400, detail=f"参考音频转码失败：{detail or '未知错误'}")


def _audio_duration(path: Path) -> float:
    try:
        result = subprocess.run(
            [str(FFPROBE), "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
            capture_output=True, text=True, timeout=120, creationflags=_NO_WINDOW,
        )
        return float((result.stdout or "").strip().splitlines()[0])
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return 0.0


_ENV_READY = False
_ENV_LOCK = threading.Lock()


def _ensure_tts_env() -> dict[str, Any]:
    r"""把 venv 里写死的绝对路径改写到当前实际位置，只做一次。

    客户机把包解压到别的盘符/目录后，``pyvenv.cfg`` 的 home 和 editable 安装的
    ``.pth`` 还指着打包者的路径，不修的话 venv 解释器连 ``_ctypes`` 都导不进来。
    修复代码在 tts\worker\env_repair.py（随包一起发给客户），这里按文件路径加载，
    不往 sys.path 里塞额外目录。
    """
    global _ENV_READY
    if _ENV_READY:
        return {}
    with _ENV_LOCK:
        if _ENV_READY:
            return {}
        report: dict[str, Any] = {}
        script = TTS_ROOT / "worker" / "env_repair.py"
        try:
            if script.is_file():
                spec = importlib.util.spec_from_file_location("szdr_tts_env_repair", script)
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                report = dict(module.repair(TTS_ROOT))
        except Exception as exc:  # 修不动不算致命：路径本来就对的时候不需要修
            return {"error": f"{type(exc).__name__}: {exc}"}
        _ENV_READY = True
        return report


# ---------------------------------------------------------------- worker 进程

def _normalize_precision(value: Any) -> str:
    text = str(value or "").strip().lower()
    return text if text in PRECISIONS else "auto"


# worker 回报的实况字段（pong / ready 两条事件都会带）
INFO_KEYS = ("precision", "actual_precision", "mode_note", "gpu", "vram", "bf16_ok", "accel")


def _load_settings() -> dict[str, Any]:
    try:
        raw = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return raw if isinstance(raw, dict) else {}


def _save_settings(data: dict[str, Any]) -> None:
    try:
        SETTINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
        atomic_json_write(SETTINGS_PATH, data)
    except OSError:
        pass


class WorkerProcess:
    """一个 IndexTTS worker 子进程：同一时刻只跑一条配音。"""

    def __init__(self, idle_seconds: float = WORKER_IDLE_SECONDS, precision: str = "auto") -> None:
        self.idle_seconds = idle_seconds
        self.precision = _normalize_precision(precision)
        self.token = secrets.token_hex(12)
        self.port: int | None = None
        self.proc: subprocess.Popen[str] | None = None
        self.conn: socket.socket | None = None
        self.ready = threading.Event()
        self.start_error = ""
        self.busy = False
        # worker 连上之后回报的实况：实际生效的精度、显卡、显存（给界面显示用）
        self.info: dict[str, Any] = {}
        # 正在加载（还没连上）的 worker 不能算"死"，否则调度器会以为它没了、
        # 再去开一个新进程，一批任务就会重复加载模型、还会漏掉旧进程。
        self.starting = False
        self.logs: deque[str] = deque(maxlen=200)
        self._alive = False
        self._buffer = b""
        self._send_lock = threading.Lock()
        self._listener_lock = threading.Lock()
        self._listeners: list[Callable[[dict[str, Any]], None]] = []

    # ---------- 生命周期 ----------
    @property
    def alive(self) -> bool:
        return self._alive and self.proc is not None and self.proc.poll() is None

    @property
    def usable(self) -> bool:
        """还在加载、正在跑、或者已连上，都算"这条进程还能用"。"""
        return self.busy or self.starting or self.alive

    def start(self) -> None:
        if self.alive:
            return
        if not VENV_PYTHON.is_file() or not WORKER_PATH.is_file():
            raise RuntimeError("配音组件缺失（tts\\worker 或 tts\\index-tts\\.venv），请用完整软件包重新解压")
        _ensure_tts_env()
        self.starting = True
        try:
            env = dict(os.environ)
            env["PYTHONUTF8"] = "1"
            self.proc = subprocess.Popen(
                [str(VENV_PYTHON), "-X", "utf8", str(WORKER_PATH), "--serve",
                 "--token", self.token, "--idle-exit", str(int(self.idle_seconds)),
                 "--precision", self.precision],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8",
                errors="replace", env=env, cwd=str(TTS_ROOT), creationflags=_NO_WINDOW,
            )
            threading.Thread(target=self._pump_stdout, daemon=True).start()
            threading.Thread(target=self._pump_stderr, daemon=True).start()
            if not self.ready.wait(timeout=LOAD_TIMEOUT_SECONDS):
                self.kill()
                raise RuntimeError("配音模型加载超时（首次加载约 12 秒，此机器可能明显更慢）")
            if self.start_error:
                self.kill()
                raise RuntimeError(f"配音模型加载失败：{self.start_error}")
            if self.port is None:
                self.kill()
                raise RuntimeError("配音组件没有报告端口")
            self.conn = socket.create_connection(("127.0.0.1", self.port), timeout=30)
            self.conn.settimeout(1.0)
            self._alive = True
            threading.Thread(target=self._read_loop, daemon=True).start()
        finally:
            self.starting = False

    def stop(self, timeout: float = 20.0) -> None:
        proc, conn = self.proc, self.conn
        self._alive = False
        if conn is not None:
            try:
                conn.sendall((json.dumps({"cmd": "shutdown"}) + "\n").encode("utf-8"))
            except OSError:
                pass
        if proc is not None:
            try:
                proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                proc.kill()
                try:
                    proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    pass
        if conn is not None:
            try:
                conn.close()
            except OSError:
                pass
        self.conn = None
        self.proc = None
        self.ready.clear()

    def kill(self) -> None:
        self._alive = False
        proc = self.proc
        if proc is not None and proc.poll() is None:
            try:
                proc.kill()
            except OSError:
                pass
        conn = self.conn
        if conn is not None:
            try:
                conn.close()
            except OSError:
                pass
        self.conn = None
        self.proc = None
        self.ready.clear()

    # ---------- 收事件 ----------
    def add_listener(self, listener: Callable[[dict[str, Any]], None]) -> None:
        with self._listener_lock:
            self._listeners.append(listener)

    def remove_listener(self, listener: Callable[[dict[str, Any]], None]) -> None:
        with self._listener_lock:
            if listener in self._listeners:
                self._listeners.remove(listener)

    def send(self, payload: dict[str, Any]) -> None:
        conn = self.conn
        if conn is None or not self._alive:
            raise RuntimeError("配音组件未连接")
        data = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
        with self._send_lock:
            conn.sendall(data)

    def _pump_stdout(self) -> None:
        proc = self.proc
        if proc is None or proc.stdout is None:
            return
        for raw in proc.stdout:
            line = raw.strip()
            if not line:
                continue
            try:
                event = json.loads(line)
            except ValueError:
                continue
            name = event.get("ev")
            if name == "listening":
                try:
                    self.port = int(event.get("port"))
                except (TypeError, ValueError):
                    self.port = None
            elif name == "ready":
                # 顺带把实际生效的档位（引擎 + 精度 + 显卡）记下来，界面状态条要用
                self.info.update({key: event[key] for key in INFO_KEYS if key in event})
                self.ready.set()
            elif name == "selftest":
                self.logs.append(json.dumps(event, ensure_ascii=False))

    def _pump_stderr(self) -> None:
        proc = self.proc
        if proc is None or proc.stderr is None:
            return
        for raw in proc.stderr:
            line = raw.rstrip()
            if not line:
                continue
            self.logs.append(line)

    def _read_loop(self) -> None:
        conn = self.conn
        if conn is None:
            return
        while self._alive:
            try:
                chunk = conn.recv(65536)
            except socket.timeout:
                continue
            except OSError:
                break
            if not chunk:
                break
            self._buffer += chunk
            while b"\n" in self._buffer:
                line, self._buffer = self._buffer.split(b"\n", 1)
                line = line.strip()
                if not line:
                    continue
                try:
                    event = json.loads(line.decode("utf-8"))
                except ValueError:
                    continue
                if event.get("ev") == "pong":
                    self.info.update({key: event[key] for key in INFO_KEYS if key in event})
                with self._listener_lock:
                    listeners = list(self._listeners)
                for listener in listeners:
                    try:
                        listener(event)
                    except Exception:  # noqa: BLE001 - 单个回调出错不能带崩事件线程
                        continue
        self._alive = False
        self.ready.clear()


# ---------------------------------------------------------------- 任务管理

class TtsManager:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._jobs: dict[str, dict[str, Any]] = {}
        self._order: deque[str] = deque()
        self._queue: deque[str] = deque()
        self._workers: list[WorkerProcess] = []
        self._job_worker: dict[str, WorkerProcess] = {}
        self._active = 0
        self._concurrency = DEFAULT_CONCURRENCY
        self._precision = _normalize_precision(_load_settings().get("precision"))
        self._stopping = False
        self._last_activity = _now()
        self._load_history()
        threading.Thread(target=self._dispatch_loop, daemon=True).start()
        atexit.register(self.shutdown)

    # ---------- 历史 ----------
    def _load_history(self) -> None:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        records = sorted(OUT_DIR.glob("*.json"), key=lambda path: path.stat().st_mtime, reverse=True)
        for path in records[:HISTORY_LIMIT]:
            try:
                job = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not isinstance(job, dict) or not job.get("id"):
                continue
            job["status"] = job.get("status") if job.get("status") in TERMINAL_STATUS else "error"
            job.setdefault("progress", 1.0 if job["status"] == "complete" else 0.0)
            job.setdefault("message", "")
            job.setdefault("error", "")
            self._jobs[str(job["id"])] = job
            self._order.append(str(job["id"]))

    def _save_job(self, job: dict[str, Any]) -> None:
        try:
            # 存完整记录（含 out_path / voice_path），这样后端重启后历史任务的
            # 音频路径、清理逻辑都还能用；接口返回时仍会走 _public_job 过滤。
            atomic_json_write(OUT_DIR / f'{job["id"]}.json', job)
        except OSError:
            pass

    def _prune(self) -> None:
        while len(self._order) > HISTORY_LIMIT:
            old = self._order.popleft()
            if self._jobs.get(old, {}).get("status") in TERMINAL_STATUS:
                self._jobs.pop(old, None)

    # ---------- 对外 ----------
    def status(self) -> dict[str, Any]:
        with self._lock:
            workers = self._prune_workers()
            info: dict[str, Any] = {}
            for worker in workers:
                if worker.info:
                    info = dict(worker.info)
                    break
            return {
                "concurrency": self._concurrency,
                "running": self._active,
                "queued": len(self._queue),
                "workers": len(workers),
                "model_ready": bool(workers),
                "video_busy": _video_is_generating(),
                "idle_seconds": WORKER_IDLE_SECONDS,
                "out_dir": str(OUT_DIR),
                "precision": self._precision,
                "actual_precision": str(info.get("actual_precision") or ""),
                "mode_note": str(info.get("mode_note") or ""),
                "gpu": str(info.get("gpu") or ""),
                "vram": float(info.get("vram") or 0.0),
                "bf16_ok": bool(info.get("bf16_ok")),
            }

    def set_precision(self, value: Any) -> dict[str, Any]:
        """切换计算精度。空闲的配音进程立刻退休，下一个任务按新档位重新加载；
        正在合成的任务不打断（跑完自然结束），所以点了开关不会丢稿子。"""
        wanted = _normalize_precision(value)
        victims: list[WorkerProcess] = []
        with self._lock:
            self._precision = wanted
            victims = [worker for worker in self._workers
                       if not worker.busy and not worker.starting]
            if victims:
                self._workers = [worker for worker in self._workers if worker not in victims]
        for worker in victims:
            threading.Thread(target=worker.stop, kwargs={"timeout": 5}, daemon=True).start()
        settings = _load_settings()
        settings["precision"] = wanted
        _save_settings(settings)
        return self.status()

    def list_jobs(self, limit: int = 60) -> list[dict[str, Any]]:
        with self._lock:
            ids = list(self._order)[-limit:][::-1]
            return [_public_job(self._jobs[job_id]) for job_id in ids if job_id in self._jobs]

    def get_job(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise HTTPException(status_code=404, detail="任务不存在")
            return _public_job(job)

    def submit(self, items: list[dict[str, Any]], concurrency: Any = None) -> list[dict[str, Any]]:
        if not items:
            raise HTTPException(status_code=400, detail="没有要合成的文本")
        try:
            wanted = int(concurrency) if concurrency is not None else DEFAULT_CONCURRENCY
        except (TypeError, ValueError):
            wanted = DEFAULT_CONCURRENCY
        with self._lock:
            self._concurrency = max(1, min(MAX_CONCURRENCY, wanted))
            created: list[dict[str, Any]] = []
            for index, item in enumerate(items, start=1):
                if not isinstance(item, dict):
                    raise HTTPException(status_code=400, detail="任务格式不正确")
                text = str(item.get("text") or "").strip()
                if not text:
                    raise HTTPException(status_code=400, detail=f"第 {index} 条文本是空的")
                if len(text) > 5000:
                    raise HTTPException(
                        status_code=400,
                        detail=f"第 {index} 条文本太长（{len(text)} 字，上限 5000），请拆成多条",
                    )
                voice_id = _require_voice_id(str(item.get("voice_id") or ""))
                voice_path = _voice_path(voice_id)
                job_id = uuid.uuid4().hex[:12]
                job = {
                    "id": job_id,
                    "text": text,
                    "text_preview": text[:40] + ("…" if len(text) > 40 else ""),
                    "voice_id": voice_id,
                    "voice_name": str(item.get("voice_name") or voice_id),
                    "voice_path": str(voice_path),
                    "out_path": str(OUT_DIR / f"{job_id}.wav"),
                    "lang": _normalize_lang(item.get("lang")),
                    "speed": _normalize_speed(item.get("speed")),
                    "beams": _normalize_beams(item.get("beams")),
                    # 配音项目名（纯本地标签）：用来分组、按项目清理音频，不影响合成。
                    "group": str(item.get("group") or "").strip()[:40],
                    "emo": _normalize_emo(item),
                    "status": "queued",
                    "progress": 0.0,
                    "message": "排队中",
                    "error": "",
                    "out": None,
                    "audio_s": None,
                    "gen_s": None,
                    "rtf": None,
                    "created_at": _now(),
                    "finished_at": None,
                }
                self._jobs[job_id] = job
                self._order.append(job_id)
                self._queue.append(job_id)
                created.append(job)
            self._last_activity = _now()
            self._prune()
            return [_public_job(job) for job in created]

    def cancel(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise HTTPException(status_code=404, detail="任务不存在")
            if job.get("status") in TERMINAL_STATUS:
                return _public_job(job)
            if job_id in self._queue:
                self._queue.remove(job_id)
            job.update({"status": "cancelled", "message": "已取消", "finished_at": _now()})
            worker = self._job_worker.get(job_id)
        if worker is not None:
            # IndexTTS 不支持中途打断，取消正在跑的那条只能让 worker 退出后重来。
            try:
                worker.stop(timeout=5)
            finally:
                with self._lock:
                    self._reconcile_assignments_locked()
        else:
            with self._lock:
                self._reconcile_assignments_locked()
        return self.get_job(job_id)

    def clear_finished(self) -> int:
        with self._lock:
            removed = 0
            for job_id in list(self._jobs):
                job = self._jobs[job_id]
                if job.get("status") not in TERMINAL_STATUS:
                    continue
                out_path = Path(str(job.get("out_path") or ""))
                if job.get("status") == "complete" and out_path.is_file():
                    continue  # 成品音频留着，客户可能还没下载
                self._jobs.pop(job_id, None)
                try:
                    self._order.remove(job_id)
                except ValueError:
                    pass
                try:
                    (OUT_DIR / f"{job_id}.json").unlink(missing_ok=True)
                except OSError:
                    pass
                removed += 1
            return removed

    def clear_all(self) -> dict[str, Any]:
        """清空全部记录（连已完成的成品音频一起删）；正在跑的任务不动。

        clear_finished() 会特意把"已完成且音频还在"的记录留着，所以用户点
        "清理失败记录"时那一屏完成记录看起来清不掉。这个接口就是给"我真的要
        全清掉"用的。
        """
        with self._lock:
            jobs = [dict(self._jobs[job_id]) for job_id in list(self._jobs)
                    if self._jobs[job_id].get("status") in TERMINAL_STATUS]
            removed = len(jobs)
            for job in jobs:
                job_id = str(job.get("id") or "")
                self._jobs.pop(job_id, None)
                try:
                    self._order.remove(job_id)
                except ValueError:
                    pass
            kept = len(self._jobs)
        for job in jobs:
            job_id = str(job.get("id") or "")
            for path in {Path(str(job.get("out_path") or "")), Path(str(job.get("out") or "")),
                         OUT_DIR / f"{job_id}.json"}:
                if not str(path):
                    continue
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    pass
        return {"ok": True, "removed": removed, "kept": kept}

    def delete_job(self, job_id: str) -> dict[str, Any]:
        """删掉一条记录（连成品音频一起删）；跑着的任务先取消再删。"""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise HTTPException(status_code=404, detail="任务不存在")
            if job.get("status") not in TERMINAL_STATUS:
                raise HTTPException(status_code=400, detail="这条还在跑，请先取消再删除")
            self._jobs.pop(job_id, None)
            try:
                self._order.remove(job_id)
            except ValueError:
                pass
        for path in {Path(str(job.get("out_path") or "")),
                     Path(str(job.get("out") or "")),
                     OUT_DIR / f"{job_id}.json"}:
            if not str(path):
                continue
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
        return {"ok": True, "removed": job_id}

    def clear_group(self, group: str) -> dict[str, Any]:
        """清空一个配音项目的全部成品音频（连记录一起删）。

        还在跑的任务不会动，避免用户点一下把正在合成的稿子弄丢。
        """
        wanted = str(group or "").strip()
        if not wanted:
            raise HTTPException(status_code=400, detail="缺少配音项目名")
        removed: list[str] = []
        with self._lock:
            for job_id in list(self._jobs):
                job = self._jobs[job_id]
                if str(job.get("group") or "") != wanted:
                    continue
                if job.get("status") not in TERMINAL_STATUS:
                    continue
                self._jobs.pop(job_id, None)
                try:
                    self._order.remove(job_id)
                except ValueError:
                    pass
                removed.append(job_id)
        for job_id in removed:
            for path in {OUT_DIR / f"{job_id}.wav", OUT_DIR / f"{job_id}.json"}:
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    pass
        return {"ok": True, "removed": len(removed), "group": wanted}

    def shutdown(self) -> None:
        self._stopping = True
        with self._lock:
            workers = list(self._workers)
            self._workers = []
        for worker in workers:
            try:
                worker.stop(timeout=5)
            except Exception:  # noqa: BLE001
                worker.kill()

    def retire_idle_workers(self, *, wait: bool = False, timeout: float = 5.0) -> int:
        """Remove workers that are idle between jobs.

        Video loading uses ``wait=True`` so the audio processes have actually
        exited before ComfyUI starts allocating VRAM. Busy workers are always
        left untouched; their existing video gate keeps video queued until the
        synthesis completes.
        """
        with self._lock:
            assigned = {
                id(worker)
                for job_id, worker in self._job_worker.items()
                if (self._jobs.get(job_id) or {}).get("status") not in TERMINAL_STATUS
            }
            victims = [
                worker for worker in self._workers
                if not worker.busy and id(worker) not in assigned
            ]
            if not victims:
                return 0
            victim_ids = {id(worker) for worker in victims}
            self._workers = [worker for worker in self._workers if id(worker) not in victim_ids]
            for job_id, worker in list(self._job_worker.items()):
                job = self._jobs.get(job_id)
                if id(worker) in victim_ids and (
                    job is None or job.get("status") in TERMINAL_STATUS
                ):
                    self._job_worker.pop(job_id, None)

        def retire(worker: WorkerProcess) -> None:
            try:
                worker.stop(timeout=max(0.5, float(timeout)))
            except Exception:  # noqa: BLE001 - force cleanup below
                worker.kill()

        threads = [
            threading.Thread(target=retire, args=(worker,), daemon=True)
            for worker in victims
        ]
        for thread in threads:
            thread.start()
        if wait:
            deadline = time.monotonic() + max(0.5, float(timeout))
            for thread in threads:
                thread.join(max(0.0, deadline - time.monotonic()))
            for worker in victims:
                proc = worker.proc
                if proc is not None and proc.poll() is None:
                    worker.kill()
                    try:
                        proc.wait(timeout=2.0)
                    except subprocess.TimeoutExpired:
                        pass
        return len(victims)

    # ---------- 调度 ----------
    def _gpu_job_ids(self) -> set[str]:
        """Assigned TTS jobs that still legitimately own the shared GPU gate."""
        with self._lock:
            result = set()
            for job_id in self._job_worker:
                job = self._jobs.get(job_id)
                if job is not None and job.get("status") not in TERMINAL_STATUS:
                    result.add(job_id)
            return result

    def _reconcile_assignments_locked(self) -> set[str]:
        """Drop terminal assignments left behind by a killed/stuck TTS thread."""
        active = set()
        for job_id in list(self._job_worker):
            job = self._jobs.get(job_id)
            worker = self._job_worker[job_id]
            if job is None or job.get("status") in TERMINAL_STATUS:
                if not worker.alive:
                    worker.busy = False
                    self._job_worker.pop(job_id, None)
                continue
            active.add(job_id)
        # The public status must reflect real TTS work, not stale thread accounting.
        self._active = len(active)
        _reconcile_stale_gpu_slot(active)
        return active

    def _dispatch_loop(self) -> None:
        while not self._stopping:
            time.sleep(0.2)
            try:
                self._tick()
            except Exception:  # noqa: BLE001 - 调度线程必须活着
                continue

    def _tick(self) -> None:
        victims: list[WorkerProcess] = []
        askers: list[WorkerProcess] = []
        with self._lock:
            self._reconcile_assignments_locked()
            self._prune_workers()
            # 视频生成一开始，就把闲置的配音进程收掉：一个常驻的配音进程占着
            # 约 7GB 显存，留着会让视频模型加载不进去（客户那边就是"跑着跑着
            # 黑窗口崩了"）。下次配音再重新加载，约 12 秒。
            if _video_is_generating():
                victims = [worker for worker in self._workers if not worker.busy]
                if victims:
                    self._workers = [worker for worker in self._workers if worker.busy]
            idle_workers = [worker for worker in self._workers if not worker.busy and worker.alive]
            # 连上但还没回报实况（显卡 / 实际精度）的进程，顺手 ping 一下，界面才有东西显示。
            askers = [worker for worker in idle_workers if not worker.info]
            while self._queue and idle_workers:
                job_id = self._queue.popleft()
                job = self._jobs.get(job_id)
                if job is None or job.get("status") != "queued":
                    continue
                worker = idle_workers.pop()
                worker.busy = True
                self._job_worker[job_id] = worker
                self._active += 1
                threading.Thread(target=self._run_job, args=(worker, job_id), daemon=True).start()
            # 需要开新进程：任务还在排队、现有进程都在忙、且没到并发上限。
            # 视频生成期间不开新配音进程（显存要让给视频），任务留在队列里等。
            while (self._queue and not idle_workers
                   and self._active < self._concurrency and not _video_is_generating()):
                job_id = self._queue.popleft()
                job = self._jobs.get(job_id)
                if job is None or job.get("status") != "queued":
                    continue
                worker = WorkerProcess(WORKER_IDLE_SECONDS, self._precision)
                worker.busy = True
                self._workers.append(worker)
                self._job_worker[job_id] = worker
                self._active += 1
                threading.Thread(target=self._run_job, args=(worker, job_id), daemon=True).start()
        # 关进程要等它退出（最多几秒），放到锁外面做，别卡住调度和接口。
        for worker in victims:
            threading.Thread(target=worker.stop, kwargs={"timeout": 5}, daemon=True).start()
        for worker in askers:
            try:
                # 必须带 token：worker 用 --token 启动，命令不带 token 会被它拒掉
                worker.send({"cmd": "ping", "token": worker.token})
            except Exception:  # noqa: BLE001 - ping 失败不影响调度
                continue

    def _prune_workers(self) -> list[WorkerProcess]:
        """丢掉已经不用的 worker；还活着但被丢掉的必须杀掉，否则会留在显存里。"""
        kept: list[WorkerProcess] = []
        for worker in self._workers:
            if worker.usable:
                kept.append(worker)
            else:
                worker.kill()
        self._workers = kept
        return kept

    def _run_job(self, worker: WorkerProcess, job_id: str) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
        if job is None:
            worker.busy = False
            self._job_worker.pop(job_id, None)
            self._finish_active()
            return
        try:
            if job.get("status") in TERMINAL_STATUS:
                return
            job.update({"status": "waiting_gpu", "message": "排队等显卡空出来…"})
            if not _acquire_gpu_slot(job_id):
                return
            try:
                if job.get("status") == "cancelled":
                    return
                if not worker.alive:
                    from .local_model_lifecycle import release_idle_models_for_audio

                    release_idle_models_for_audio()
                    job.update({"status": "loading", "message": "正在加载配音模型（首次约 12 秒）…"})
                    worker.start()
                else:
                    job.update({"status": "loading", "message": "正在准备配音…"})
                if job.get("status") == "cancelled":
                    return
                job.update({"status": "running", "message": "正在合成…", "progress": 0.02})
                done = threading.Event()

                def listener(event: dict[str, Any]) -> None:
                    if str(event.get("id")) != job_id:
                        return
                    name = event.get("ev")
                    if name == "progress":
                        try:
                            value = float(event.get("value") or 0.0)
                        except (TypeError, ValueError):
                            value = 0.0
                        progress = max(0.02, min(0.99, 0.02 + value * 0.96))
                        if progress >= float(job.get("progress") or 0.0):
                            job["progress"] = round(progress, 4)
                        job["message"] = _zh_progress(event.get("desc"))
                    elif name == "done":
                        job.update({
                            "status": "complete", "progress": 1.0, "message": "完成",
                            "out": str(event.get("out") or ""), "audio_s": event.get("audio_s"),
                            "gen_s": event.get("gen_s"), "rtf": event.get("rtf"),
                            "finished_at": _now(),
                        })
                        done.set()
                    elif name in {"error", "busy"}:
                        job.update({
                            "status": "error", "message": "合成失败",
                            "error": str(event.get("msg") or f"worker 返回 {name}"),
                            "finished_at": _now(),
                        })
                        done.set()

                worker.add_listener(listener)
                try:
                    worker.send({
                        "cmd": "synth", "id": job_id, "token": worker.token,
                        "text": job["text"], "voice": str(job["voice_path"]),
                        "out": str(job["out_path"]), "lang": job["lang"],
                        "duration_factor": job["speed"], "gen": {"beams": job["beams"]},
                        "emo": job.get("emo") or {},
                    })
                    # 等结果时同时盯着 worker 是否掉线：取消任务会把进程关掉，
                    # 这时事件永远不会来，不能让任务线程一直等下去（否则显卡门
                    # 会被占满一小时，视频模块全部卡住）。
                    deadline = _now() + JOB_TIMEOUT_SECONDS
                    while not done.is_set():
                        if not worker.alive:
                            break
                        if _now() > deadline:
                            break
                        done.wait(0.5)
                    if not done.is_set() and job.get("status") not in TERMINAL_STATUS:
                        job.update({
                            "status": "error", "message": "合成中断",
                            "error": ("配音进程已退出（可能是被取消或崩溃），这条请重试"
                                      if not worker.alive else
                                      f"超过 {int(JOB_TIMEOUT_SECONDS)} 秒没有结果，已放弃这条任务"),
                            "finished_at": _now(),
                        })
                finally:
                    worker.remove_listener(listener)
            finally:
                _release_gpu_slot()
        except Exception as exc:  # noqa: BLE001 - 单条失败不能带崩整个队列
            if job.get("status") not in TERMINAL_STATUS:
                job.update({
                    "status": "error", "message": "合成失败",
                    "error": f"{type(exc).__name__}: {exc}", "finished_at": _now(),
                })
        finally:
            worker.busy = False
            with self._lock:
                self._job_worker.pop(job_id, None)
                self._last_activity = _now()
            self._save_job(job)
            self._finish_active()

    def _finish_active(self) -> None:
        with self._lock:
            self._active = max(0, self._active - 1)


manager = TtsManager()


# ---------------------------------------------------------------- HTTP 接口

router = APIRouter(prefix="/api/tts", tags=["tts"])


@router.get("/status")
def tts_status() -> dict[str, Any]:
    return manager.status()


@router.get("/voices")
def tts_voices() -> dict[str, Any]:
    return voice_catalog()


@router.get("/voices/{voice_id}/audio")
def tts_voice_audio(voice_id: str) -> FileResponse:
    path = _voice_path(voice_id)
    return FileResponse(path, filename=None, headers={"Cache-Control": "no-store"})


@router.post("/voices")
async def tts_upload_voice(file: UploadFile = File(...), name: str = Form("")) -> dict[str, Any]:
    folder_name = uuid.uuid4().hex[:10]
    folder = VOICES_DIR / folder_name
    folder.mkdir(parents=True, exist_ok=True)
    raw = folder / f"raw{Path(file.filename or 'ref').suffix.lower() or '.wav'}"
    try:
        with raw.open("wb") as handle:
            while chunk := await file.read(1024 * 1024):
                handle.write(chunk)
        if raw.stat().st_size <= 0:
            raise HTTPException(status_code=400, detail="上传的音频是空文件")
        target = folder / "ref.wav"
        _ffmpeg_to_wav(raw, target)
        raw.unlink(missing_ok=True)
        seconds = _audio_duration(target)
        if seconds < 0.6:
            raise HTTPException(
                status_code=400,
                detail="参考音频太短或没有声音（至少需要 1 秒人声，建议 5~15 秒）",
            )
    except HTTPException:
        raw.unlink(missing_ok=True)
        raise
    except OSError as exc:
        raise HTTPException(status_code=400, detail=f"保存参考音频失败：{exc}") from exc
    pretty = (name or Path(file.filename or "").stem or "我的声线").strip()[:40]
    atomic_json_write(folder / "meta.json", {
        "id": folder_name, "name": pretty, "source": _source_label(file.filename or ""),
        "seconds": round(seconds, 2),
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    })
    return {"voice": next(item for item in user_voices() if item["id"] == folder_name)}


@router.patch("/voices/{voice_id}")
def tts_rename_voice(voice_id: str, payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
    raw = _require_voice_id(voice_id)
    if raw.startswith("voice_"):
        raise HTTPException(status_code=400, detail="内置音色不能改名")
    meta_path = VOICES_DIR / raw / "meta.json"
    if not meta_path.is_file():
        raise HTTPException(status_code=404, detail="找不到这个声线")
    name = str(payload.get("name") or "").strip()[:40]
    if not name:
        raise HTTPException(status_code=400, detail="名称不能为空")
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        meta = {}
    if not isinstance(meta, dict):
        meta = {}
    meta.update({"id": raw, "name": name})
    atomic_json_write(meta_path, meta)
    return {"voice": next(item for item in user_voices() if item["id"] == raw)}


@router.delete("/voices/{voice_id}")
def tts_delete_voice(voice_id: str) -> dict[str, Any]:
    raw = _require_voice_id(voice_id)
    if raw.startswith("voice_"):
        raise HTTPException(status_code=400, detail="内置音色不能删除")
    folder = VOICES_DIR / raw
    if not folder.is_dir():
        raise HTTPException(status_code=404, detail="找不到这个声线")
    for item in folder.iterdir():
        if item.is_file():
            item.unlink(missing_ok=True)
    folder.rmdir()
    return {"ok": True}


@router.post("/synthesize")
def tts_synthesize(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
    items = payload.get("items")
    if isinstance(items, str) or not isinstance(items, list):
        items = [{"text": payload.get("text"), "voice_id": payload.get("voice_id"),
                  "speed": payload.get("speed"), "beams": payload.get("beams"),
                  "lang": payload.get("lang")}]
    jobs = manager.submit(items, payload.get("concurrency"))
    return {"jobs": jobs}


@router.get("/jobs")
def tts_jobs(limit: int = 60) -> list[dict[str, Any]]:
    return manager.list_jobs(limit=max(1, min(HISTORY_LIMIT, limit)))


@router.get("/jobs/{job_id}")
def tts_job(job_id: str) -> dict[str, Any]:
    return manager.get_job(job_id)


@router.get("/jobs/{job_id}/audio")
def tts_job_audio(job_id: str) -> FileResponse:
    job = manager.get_job(job_id)
    out = Path(str(job.get("out") or ""))
    if not out.is_file():
        raise HTTPException(status_code=404, detail="这条任务的音频还没生成")
    return FileResponse(out, filename=f"配音_{job_id}.wav", media_type="audio/wav",
                        headers={"Cache-Control": "no-store"})


@router.post("/jobs/{job_id}/cancel")
def tts_cancel_job(job_id: str) -> dict[str, Any]:
    return manager.cancel(job_id)


@router.post("/jobs/{job_id}/delete")
def tts_delete_job(job_id: str) -> dict[str, Any]:
    return manager.delete_job(job_id)


@router.post("/jobs/clear")
def tts_clear_jobs() -> dict[str, Any]:
    return {"removed": manager.clear_finished()}


@router.post("/jobs/clear-all")
def tts_clear_all_jobs() -> dict[str, Any]:
    """清空全部配音记录（含已完成的成品音频）；正在跑的不动。"""
    return manager.clear_all()


@router.post("/jobs/clear-group")
def tts_clear_group(payload: dict[str, Any] = Body(default={})) -> dict[str, Any]:
    """清空某个配音项目的全部成品音频（记录 + wav 一起删）。"""
    return manager.clear_group(str(payload.get("group") or ""))


@router.post("/shutdown")
def tts_shutdown() -> dict[str, Any]:
    """调试/维护用：立刻让配音进程退出，把显存还给视频模块。"""
    manager.shutdown()
    return {"ok": True}


@router.post("/precision")
def tts_set_precision(payload: dict[str, Any] = Body(default={})) -> dict[str, Any]:
    """切换计算精度：auto / fp32 / bf16。空闲的配音进程会立刻退休，
    下一个任务按新档位重新加载（正在合成的任务不打断）。"""
    return manager.set_precision(payload.get("precision"))


@router.post("/reveal")
def tts_reveal(payload: dict[str, Any] = Body(default={})) -> dict[str, Any]:
    """在资源管理器里打开成品目录；带 job_id 时直接选中那个 wav。"""
    job_id = str(payload.get("job_id") or "").strip()
    target = OUT_DIR
    if job_id:
        out = Path(str(manager.get_job(job_id).get("out") or ""))
        if out.is_file():
            target = out
    if os.name != "nt":
        raise HTTPException(status_code=400, detail="当前系统不支持自动打开文件夹")
    try:
        if target.is_file():
            subprocess.Popen(["explorer", "/select,", str(target)])
        else:
            target.mkdir(parents=True, exist_ok=True)
            os.startfile(str(target))  # type: ignore[attr-defined]
    except OSError as exc:
        raise HTTPException(status_code=500, detail=f"打开文件夹失败：{exc}") from exc
    return {"ok": True, "path": str(target)}
