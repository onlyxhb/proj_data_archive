"""AI 上字幕：本地 whisper 出时间点 + 第一步文案强制对齐 + ASS 样式 + 可选烧录。

四条设计约束（与智能配音同一套思路）：
1. 本文件是新增文件，不改任何旧模块代码；接口全挂在 /api/subtitles/* 下，
   落在 main.py"默认拦截 + 白名单放行"的外面，所以免费版天然锁住。
2. 转写在**独立子进程**里跑（subtitle_worker.py），跑完进程退出、显存 100% 归还，
   不会像常驻模型那样把视频模块挤爆。
3. 与视频生成互斥：整个转写/烧录期间占用一次 runtime_limits.video_gate
   （与智能配音共用同一把门，见 tts_service._acquire_gpu_slot）。
4. 产物全部写在 data/subtitles/<job>/ 下，不往项目目录里塞新文件。
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
import time
import uuid
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Body, File, HTTPException, UploadFile
from fastapi.responses import FileResponse

from .config import DATA_DIR, FFMPEG, FFPROBE, ROOT
from .tts_service import _acquire_gpu_slot, _release_gpu_slot


SUB_DATA_DIR = DATA_DIR / "subtitles"
PROJECTS_DIR = DATA_DIR / "projects"
WORKER_PATH = Path(__file__).resolve().parent / "subtitle_worker.py"
# Windows 上起子进程（ffprobe / 字幕 worker）不隐藏窗口就会闪黑框 —— 统一带上这个标志。
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
STYLE_PATH = SUB_DATA_DIR / "style.json"
VIDEO_SUFFIX = {".mp4", ".mov", ".mkv", ".m4v", ".webm", ".avi"}
# 「上传自己的视频来上字幕」：文件放这里，索引单独一个 json（不建项目、不进项目库）
UPLOADS_DIR = SUB_DATA_DIR / "uploads"
UPLOADS_INDEX = SUB_DATA_DIR / "uploads.json"

JOB_TIMEOUT_SECONDS = 1800.0

DEFAULT_STYLE: dict[str, Any] = {
    "font": "SimHei",
    "size_pct": 5.0,        # 字号 = 视频高度的百分比，换分辨率视觉一致
    "color": "#FFFFFF",
    "outline_color": "#000000",
    "outline": 2.0,
    "shadow": 0.0,
    "position": "bottom",   # bottom / middle / top
    "margin_pct": 6.0,
    "max_chars": 14,
    "line_spacing": 0.0,     # 多行字幕的行间距：相对字号大小的百分比，0 = 字体自带行高
    "letter_spacing": 0.0,   # 字间距：相对字号大小的百分比，0 = 字挨字
    "bold": False,
    # 2026-10-04：预览是浏览器在显示分辨率上直接画字（笔画利、看着更厚），烧录是 libass
    # 在视频原生分辨率上画完再被播放器放大 → 楷体这类细笔画字体会显得比预览"瘦"、
    # 黑边像吃进字里。这里默认给单字重中文字体做一点"合成加粗"补偿，让成片观感贴近预览；
    # 用户勾了「加粗」就按加粗走，这个开关只在没勾加粗时起作用。
    "burn_embolden": True,
}

_BREAK_CHARS = set("，。！？；、,.!?;:：…—~～")
_SPACE_CHARS = set(" \t\r\n\u3000")

# 字幕文字里要去掉的标点：逗号 / 句号 / 顿号 / 分号 / 引号 / 括号 / 书名号 /
# 省略号 / 破折号 / 波浪号（中英两套）。冒号（：）、问号（？）、感叹号（！）
# 故意保留 —— 它们带语气和说明作用，删掉反而丢意思。
_STRIP_PUNCT = set("，。、；·…‥—–～“”‘’「」『』〔〕【】《》〈〉（）,.;")


def strip_punct(text: str) -> str:
    """去掉字幕里不需要的标点，顺带清掉首尾空白。"""
    return "".join(ch for ch in str(text or "") if ch not in _STRIP_PUNCT).strip()


def _now() -> float:
    return time.time()


def _model_path() -> Path | None:
    for path in (ROOT / "models" / "whisper" / "small.pt",
                 ROOT / "resources" / "models" / "whisper" / "small.pt",
                 Path(os.environ.get("TEMP", "")) / "whisper_models" / "small.pt"):
        if path.is_file():
            return path
    return None


def _probe_duration(path: Path) -> float:
    return _probe_seconds(path)


def _uploaded_videos() -> list[dict[str, Any]]:
    if not UPLOADS_INDEX.is_file():
        return []
    try:
        data = json.loads(UPLOADS_INDEX.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return [item for item in data if isinstance(item, dict)] if isinstance(data, list) else []


def _write_uploaded_videos(items: list[dict[str, Any]]) -> None:
    UPLOADS_INDEX.parent.mkdir(parents=True, exist_ok=True)
    UPLOADS_INDEX.write_text(json.dumps(items, ensure_ascii=False, indent=1), encoding="utf-8")


def _probe_seconds(path: Path) -> float:
    try:
        out = subprocess.run(
            [str(FFPROBE), "-v", "error", "-show_entries", "format=duration",
             "-of", "default=nw=1:nk=1", str(path)],
            capture_output=True, text=True, timeout=60,
            # Windows 上不隐藏窗口的话，每跑一次 ffprobe 就会闪一个黑框
            # （用户实测：进"一键上字幕 / 一键发布"时连闪两次，就是这两条探针）。
            creationflags=_NO_WINDOW).stdout.strip()
        return max(0.0, float(out))
    except (OSError, ValueError, subprocess.SubprocessError):
        return 0.0


def _probe_size(path: Path) -> tuple[int, int]:
    try:
        out = subprocess.run(
            [str(FFPROBE), "-v", "error", "-select_streams", "v:0", "-show_entries",
             "stream=width,height", "-of", "csv=p=0:s=x", str(path)],
            capture_output=True, text=True, timeout=60, creationflags=_NO_WINDOW).stdout.strip()
        width, height = out.split("x")[:2]
        return int(width), int(height)
    except (OSError, ValueError, subprocess.SubprocessError, IndexError):
        return 1080, 1920


# ------------------------------------------------------------------ 强制对齐
def _key(ch: str) -> str:
    return ch.lower()


def _is_break(ch: str) -> bool:
    return ch in _BREAK_CHARS or ch in _SPACE_CHARS


def _word_wrap_language(script: str) -> bool:
    """西文文案（英文/西语/法语…）按空格断行，不能从单词中间切开。

    只有"字母数明显多于汉字数"的文案才算西文；中文文案里夹 AI / GPT-5
    这种词不会误判，中文老逻辑一行都不变。
    """
    text = str(script or "")
    letters = sum(1 for ch in text if ch.isascii() and ch.isalpha())
    cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    return letters >= 8 and letters > cjk * 2


def detect_lang(script: str) -> str:
    """按文案自动挑 whisper 的识别语种（默认值，界面选了就按界面的来）。

    一键全自动以前写死 zh：英文（或日韩）项目跑全自动时，识别语言一错，
    整段对齐都会错位。这里按字符集判断，够用又不需要联网：
    假名 → ja、谚文 → ko、西里尔 → ru、阿拉伯 → ar，其余"字母明显多于汉字"
    的算英文，剩下按中文。
    """
    text = str(script or "")
    if any("\u3040" <= ch <= "\u30ff" for ch in text):
        return "ja"
    if any("\uac00" <= ch <= "\ud7af" for ch in text):
        return "ko"
    if any("\u0400" <= ch <= "\u04ff" for ch in text):
        return "ru"
    if any("\u0600" <= ch <= "\u06ff" for ch in text):
        return "ar"
    letters = sum(1 for ch in text if ch.isascii() and ch.isalpha())
    cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    if letters >= 4 and letters > cjk * 2:
        return "en"
    return "zh"


# 西文按"每行最多 14 字"切只有两三个单词，一条字幕一闪而过；给西文一个下限，
# 用户把"每行最多"调大时仍然照用户的来，中文字幕一个字都不受影响。
_LATIN_MIN_CHARS = 32
# 西文里逗号只是语气停顿，不该单独断成一条（否则会出现只有 "simple" 这种一闪而过的字幕）。
_SOFT_BREAK_CHARS = set("，、,")


# 一条字幕最多排两行：超过两行在竖屏里会吃掉大半个画面。按画布宽度和字号估每行能放几个字，
# 两行就是一条字幕的字数上限（只在用户设得太长时往下压，不会切得比用户要的还碎）。
# 实测 SimHei 拉丁字母平均宽度 ≈ 0.50em，这里留一点余量；汉字 / 全角按 1em 算。
_LATIN_ADVANCE = 0.52
_ASS_SIDE_MARGIN = 40.0   # write_ass 里 MarginL / MarginR 固定 40


def _cue_char_budget(box: tuple[float, float, float] | None, word_wrap: bool) -> int:
    """box = (宽, 高, 字号百分比)；没传就返回 0（表示不限制，老行为）。"""
    if not box:
        return 0
    width, height, size_pct = float(box[0]), float(box[1]), float(box[2])
    font_px = max(1.0, size_pct / 100.0 * height)
    usable = max(1.0, width - 2 * _ASS_SIDE_MARGIN)
    per_line = usable / (font_px * (_LATIN_ADVANCE if word_wrap else 1.0))
    # 西文按空格断行会浪费一些宽度（"simple and beautifully" 这种），系数取小一点更保险。
    return max(4, int(per_line * (1.55 if word_wrap else 1.85)))


def _style_box(width: float, height: float) -> tuple[float, float, float]:
    """断句用的画布信息：宽、高、当前保存的字号百分比（字号决定一行能放几个字）。"""
    try:
        size_pct = float(load_style().get("size_pct") or DEFAULT_STYLE["size_pct"])
    except Exception:  # noqa: BLE001 - 样式读不出来就按默认字号算，不影响识别
        size_pct = float(DEFAULT_STYLE["size_pct"])
    return float(width), float(height), size_pct


def _effective_max_chars(script: str, max_chars: int,
                         box: tuple[float, float, float] | None = None) -> int:
    limit = max(4, int(max_chars or DEFAULT_STYLE["max_chars"]))
    word_wrap = _word_wrap_language(script)
    if word_wrap:
        limit = max(limit, _LATIN_MIN_CHARS)
    budget = _cue_char_budget(box, word_wrap)
    # 只往下压：用户设得比画布能放的还长时，宁可多切几条字幕，也别让一条字幕折成三行。
    return min(limit, budget) if budget else limit


def _tail_after_last_space(buffer: list[int], script: str) -> list[int] | None:
    """西文断行用：把 buffer 截到最后一个空格，返回空格后面的尾巴。

    返回 None 表示这一行没有可用的空格（例如一整个超长单词），调用方
    回退到原来的按字数硬切，保证不会死循环、也不会丢字。
    """
    for pos in range(len(buffer) - 1, 0, -1):
        if script[buffer[pos]] in _SPACE_CHARS:
            tail = buffer[pos + 1:]
            if tail:
                del buffer[pos:]
                return tail
    return None


def _asr_char_times(words: list[dict[str, Any]]) -> list[tuple[str, float, float]]:
    items: list[tuple[str, float, float]] = []
    for word in words:
        text = str(word.get("word") or "")
        chars = [c for c in text if c not in _SPACE_CHARS]
        if not chars:
            continue
        start, end = float(word.get("start") or 0.0), float(word.get("end") or 0.0)
        if end <= start:
            end = start + 0.05 * len(chars)
        span = (end - start) / len(chars)
        for i, ch in enumerate(chars):
            items.append((ch, start + i * span, start + (i + 1) * span))
    return items


def _align_times(script: str, asr_items: list[tuple[str, float, float]]) -> tuple[dict[int, tuple[float, float]], int]:
    """把文案逐字映射到 ASR 的时间戳上；听错/漏听的字用插值补，文字永远用文案原文。"""
    script_align = [(i, _key(ch)) for i, ch in enumerate(script) if not _is_break(ch)]
    if not script_align or not asr_items:
        return {}, 0
    matcher = SequenceMatcher(None, [k for _, k in script_align],
                              [_key(c) for c, _, _ in asr_items], autojunk=False)
    times: dict[int, tuple[float, float]] = {}
    matched = 0
    for a, b, size in matcher.get_matching_blocks():
        for offset in range(size):
            index, _ = script_align[a + offset]
            _, start, end = asr_items[b + offset]
            times[index] = (start, end)
            matched += 1
    if not times:
        return {}, 0

    align_pos = {index: pos for pos, (index, _) in enumerate(script_align)}
    known = sorted((align_pos[index], index) for index in times)
    spans = [end - start for start, end in times.values() if end > start]
    average = (sum(spans) / len(spans)) if spans else 0.12

    for k in range(len(known) - 1):
        pos_a, index_a = known[k]
        pos_b, index_b = known[k + 1]
        gap = pos_b - pos_a - 1
        if gap <= 0:
            continue
        start = times[index_a][1]
        end = times[index_b][0]
        if end <= start:
            end = start + average * gap
        step = (end - start) / gap
        for offset in range(1, gap + 1):
            index, _ = script_align[pos_a + offset]
            times[index] = (start + (offset - 1) * step, start + offset * step)

    first_pos, first_index = known[0]
    if first_pos > 0:
        start = max(0.0, times[first_index][0] - average * first_pos)
        step = (times[first_index][0] - start) / first_pos
        for offset in range(first_pos):
            index, _ = script_align[offset]
            times[index] = (start + offset * step, start + (offset + 1) * step)
    last_pos, last_index = known[-1]
    tail = len(script_align) - last_pos - 1
    if tail > 0:
        start = times[last_index][1]
        for offset in range(1, tail + 1):
            index, _ = script_align[last_pos + offset]
            times[index] = (start + (offset - 1) * average, start + offset * average)
    return times, matched


def _build_cues(script: str, times: dict[int, tuple[float, float]], duration: float,
                max_chars: int, min_duration: float = 0.6, max_duration: float = 8.0,
                box: tuple[float, float, float] | None = None) -> list[dict[str, Any]]:
    cues: list[dict[str, Any]] = []
    buffer: list[int] = []
    word_wrap = _word_wrap_language(script)
    limit_chars = _effective_max_chars(script, max_chars, box)

    def flush() -> None:
        if not buffer:
            return
        # 字幕里不留逗号 / 句号这类标点，看着干净（见 strip_punct）。
        text = strip_punct("".join(script[i] for i in buffer))
        spans = [times[i] for i in buffer if i in times]
        buffer.clear()
        if not text or not spans:
            return
        start = min(s for s, _ in spans)
        end = max(e for _, e in spans)
        if end - start > max_duration:
            end = start + max_duration
        cues.append({"start": start, "end": end, "text": text})

    for index, ch in enumerate(script):
        if ch in _SPACE_CHARS and ch != "\n":
            buffer.append(index)
            continue
        buffer.append(index)
        visible = [i for i in buffer if script[i] not in _SPACE_CHARS]
        limit_hit = len(visible) >= limit_chars
        if limit_hit and word_wrap and ch not in _BREAK_CHARS and ch != "\n":
            tail = _tail_after_last_space(buffer, script)
            if tail is not None:
                flush()
                buffer.extend(tail)
                continue
        # 西文：句子还没到长度上限时，逗号不断句（否则会切成 "simple" 这种一闪而过的短句）。
        soft_only = (word_wrap and ch in _SOFT_BREAK_CHARS and not limit_hit
                     and len(visible) < limit_chars // 2)
        if (ch in _BREAK_CHARS and not soft_only) or ch == "\n" or limit_hit:
            flush()
    flush()

    fixed: list[dict[str, Any]] = []
    previous_start = 0.0
    for cue in cues:
        start = float(cue["start"])
        # 2026-09-28：这里以前是 `max(start, previous_end)` —— 一重叠就把**本句**往后推，
        # 而 whisper 的字级时间戳本来就经常前后重叠（它按帧给界，前一个词的 end 常越过
        # 后一个词的 start），于是延迟一句一句累积：用户看到的就是"字幕出现得晚、
        # 话说完了还在"。现在只保证起点单调不减，重叠交给下面那道"提前收上一句的尾巴"。
        start = max(start, previous_start)
        end = max(float(cue["end"]), start + min_duration)
        if duration > 0:
            start = min(start, duration)
            end = min(max(end, start + 0.2), duration if end > duration else end)
        if end <= start:
            end = start + min_duration
        fixed.append({"start": start, "end": end, "text": cue["text"]})
        previous_start = start
    # 防重叠：以**后一句的起点**为准，把前一句伸过来的尾巴收掉，中间留 40ms 缝。
    # 这样"该出现的时候一定出现"，只是上一句可能早收一点点（比把下一句推晚好得多）。
    # 最低保 0.15s，免得极端时间戳把一条字幕压成"闪一下"。
    cue_gap = 0.04
    for index in range(len(fixed) - 1):
        limit = fixed[index + 1]["start"] - cue_gap
        if fixed[index]["end"] > limit:
            fixed[index]["end"] = max(fixed[index]["start"] + 0.15, limit)
    # 2026-10-04：修"一句话最后一个字被单独切成一条字幕"（用户报的 widow）。
    # 原因：按字数额度切句时，如果句尾刚好超出额度 1-2 个字，就会留下一条只有一两个字的
    # 短字幕一闪而过。这里把这种超短尾巴并回上一句（上一句多显示这一小段），
    # 只有当合并后总时长明显超上限（max_duration + 1s）时才保留原样。
    merged: list[dict[str, Any]] = []
    for cue in fixed:
        visible_len = sum(1 for ch in str(cue.get("text") or "") if ch not in _SPACE_CHARS)
        if merged and visible_len <= 2:
            previous = merged[-1]
            if float(cue["end"]) - float(previous["start"]) <= max_duration + 1.0:
                previous["text"] = str(previous["text"]) + str(cue["text"])
                previous["end"] = max(float(previous["end"]), float(cue["end"]))
                continue
        merged.append(cue)
    for item in merged:
        item["start"] = round(float(item["start"]), 3)
        item["end"] = round(float(item["end"]), 3)
    return merged


def _fallback_cues(script: str, duration: float, max_chars: int,
                   box: tuple[float, float, float] | None = None) -> list[dict[str, Any]]:
    """完全没对上（例如纯音乐/文案与音频无关）时：按标点和字数按时长线性摊。"""
    pieces: list[str] = []
    buffer = ""
    word_wrap = _word_wrap_language(script)
    limit_chars = _effective_max_chars(script, max_chars, box)
    for ch in script:
        buffer += ch
        limit_hit = len(buffer) >= limit_chars
        if limit_hit and word_wrap and ch not in _BREAK_CHARS and ch != "\n":
            cut = buffer.rfind(" ")
            if 0 < cut < len(buffer) - 1:
                head, buffer = buffer[:cut], buffer[cut + 1:]
                clean_head = strip_punct(head)
                if clean_head or head.strip():
                    pieces.append(clean_head or head.strip())
                continue
        soft_only = (word_wrap and ch in _SOFT_BREAK_CHARS and not limit_hit
                     and len(buffer) < limit_chars // 2)
        if (ch in _BREAK_CHARS and not soft_only) or ch == "\n" or limit_hit:
            clean = strip_punct(buffer)
            # 整段只有标点时不至于把这条字幕删掉，退回原文。
            if clean or buffer.strip():
                pieces.append(clean or buffer.strip())
            buffer = ""
    clean = strip_punct(buffer)
    if clean or buffer.strip():
        pieces.append(clean or buffer.strip())
    if not pieces:
        return []
    total_chars = sum(len(p) for p in pieces) or 1
    cues: list[dict[str, Any]] = []
    cursor = 0.0
    for piece in pieces:
        span = duration * len(piece) / total_chars if duration > 0 else 2.0
        cues.append({"start": round(cursor, 3), "end": round(cursor + span, 3), "text": piece})
        cursor += span
    return cues


def align_script(script: str, asr_words: list[dict[str, Any]], duration: float,
                 max_chars: int = 14,
                 box: tuple[float, float, float] | None = None) -> tuple[list[dict[str, Any]], float]:
    """返回 (字幕条目, 对齐置信度)。置信度=文案字命中率。"""
    script = re.sub(r"[ \t\u3000]+", " ", str(script or "")).strip()
    if not script:
        return [], 0.0
    items = _asr_char_times(asr_words)
    times, matched = _align_times(script, items)
    alignable = [i for i, ch in enumerate(script) if not _is_break(ch)]
    # 置信度只看真正对上的字（插值补出来的不算），避免"看着 100% 其实没对上"。
    confidence = (min(matched, len(alignable)) / len(alignable)) if alignable else 0.0
    if confidence < 0.35:
        return _fallback_cues(script, duration, max_chars, box), confidence
    return _build_cues(script, times, duration, max_chars, box=box), confidence


# ------------------------------------------------------------------ 字幕文件
def _srt_time(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    whole = int(secs)
    millis = int(round((secs - whole) * 1000))
    if millis == 1000:
        whole, millis = whole + 1, 0
    return f"{int(hours):02d}:{int(minutes):02d}:{whole:02d},{millis:03d}"


def write_srt(cues: list[dict[str, Any]], path: Path) -> Path:
    lines: list[str] = []
    for index, cue in enumerate(cues, 1):
        lines += [str(index), f"{_srt_time(cue['start'])} --> {_srt_time(cue['end'])}", str(cue["text"]), ""]
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def _ass_color(value: str, alpha: int = 0) -> str:
    text = str(value or "#FFFFFF").lstrip("#")
    if len(text) == 3:
        text = "".join(ch * 2 for ch in text)
    try:
        red, green, blue = (int(text[i:i + 2], 16) for i in (0, 2, 4))
    except (ValueError, IndexError):
        red = green = blue = 255
    return f"&H{max(0, min(255, alpha)):02X}{blue:02X}{green:02X}{red:02X}"


def _ass_time(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    return f"{int(hours):d}:{int(minutes):02d}:{secs:05.2f}"


def _text_px(text: str, font_size: float) -> float:
    """粗估一段字幕的像素宽度（汉字 / 全角按 1 个字号宽，拉丁字母按半个）。"""
    return sum(font_size * (1.0 if ord(ch) > 0x2E80 else _LATIN_ADVANCE) for ch in text)


def _wrap_ass_lines(text: str, max_width: float, font_size: float,
                    max_lines: int = 2) -> list[str]:
    """自己断行，最多两行（libass 自动折行会折出三行，竖屏里太占画面）。

    西文按空格断、中文按字断；实在放不下两行的就把剩下的都塞在第二行，
    宁可行长一点也不能丢字。
    """
    clean = re.sub(r"\s+", " ", str(text or "")).strip()
    if not clean:
        return []
    word_wrap = " " in clean
    pieces = clean.split(" ") if word_wrap else list(clean)
    lines: list[str] = []
    current = ""
    for piece in pieces:
        candidate = f"{current} {piece}" if (current and word_wrap) else current + piece
        if current and _text_px(candidate, font_size) > max_width:
            lines.append(current)
            current = piece
        else:
            current = candidate
    if current:
        lines.append(current)
    if len(lines) <= max_lines:
        return lines
    return [lines[0], (" ".join(lines[1:]) if word_wrap else "".join(lines[1:]))]


# ASS 没有行距字段：在第二行开头塞一个"隐身"的大字号字模，把行高撑开。实测 SimHei 下
# 撑开量 ≈ 0.86 × 字号差，所以反推字号 = 正常字号 + 想要的间距 / 0.86。
_LINE_SPACER_RATIO = 0.86
# 只有一个字重的中文系统字体：没有 Bold 字面，"加粗"只能靠合成加粗。
_SINGLE_WEIGHT_FONTS = {"SimHei", "SimSun", "KaiTi", "FangSong", "DengXian",
                        "NSimSun", "STKaiti", "STFangsong"}


def _ass_cue_text(text: Any, usable_width: float, font_size: float,
                  line_spacing_pct: float, layout: dict[str, float] | None = None) -> str:
    lines = _wrap_ass_lines(str(text or ""), usable_width, font_size)
    if len(lines) <= 1:
        return lines[0] if lines else ""
    # 负的行间距（界面滑到 0 以下）= 要**挤得比字体自带行高还紧**。
    # ASS 的行距只能靠"字模 / 换行"往上撑，往下压不动 —— 所以负数时改成
    # 每行单独定位：算好每行的中心 y，逐行 \pos 画上去（行距 = 字号 × (1 + 百分比/100)）。
    if line_spacing_pct < 0 and layout:
        line_height = max(font_size * 0.4, font_size * (1.0 + line_spacing_pct / 100.0))
        count = len(lines)
        center_x = float(layout.get("width") or 0) / 2
        align = int(layout.get("alignment") or 2)
        if align == 8:      # 顶部对齐：整块从 margin_v 往下排
            block_center = float(layout.get("margin_v") or 0) + count * line_height / 2
        elif align == 5:    # 竖直居中
            block_center = float(layout.get("height") or 0) / 2
        else:               # 底部对齐（默认）
            block_center = (float(layout.get("height") or 0) - float(layout.get("margin_v") or 0)
                            - count * line_height / 2)
        parts = []
        for index, line in enumerate(lines):
            center_y = block_center + (index - (count - 1) / 2) * line_height
            parts.append(f"{{\\an5\\pos({center_x:.0f},{center_y:.0f})}}{line}")
        return "".join(parts)
    if line_spacing_pct <= 0:
        return r"\N".join(lines)
    spacer = font_size + (line_spacing_pct / 100.0 * font_size) / _LINE_SPACER_RATIO
    # 透明 + 横向压缩到 1%：看不见、几乎不占宽度，但把这一行的行高撑到 spacer 那么大。
    spacer_tag = "{\\alpha&HFF&\\fscx1&\\fs" + f"{spacer:.0f}" + "}文"
    restore_tag = "{\\alpha&H00&\\fscx100&\\fs" + f"{font_size:.1f}" + "}"
    return (r"\N" + spacer_tag + restore_tag).join(lines)


def write_ass(cues: list[dict[str, Any]], path: Path, style: dict[str, Any],
              width: int, height: int) -> Path:
    merged = dict(DEFAULT_STYLE)
    merged.update({k: v for k, v in (style or {}).items() if k in DEFAULT_STYLE})
    font_size = max(10.0, float(merged["size_pct"]) / 100.0 * height)
    margin_v = max(0.0, float(merged["margin_pct"]) / 100.0 * height)
    letter_spacing = max(0.0, float(merged.get("letter_spacing") or 0.0)) / 100.0 * font_size
    # 允许负数：负数=挤得比字体自带行高更紧（走"每行单独定位"那条路），
    # 所以最紧压到 -50%（再紧文字就要叠在一起了）。
    line_spacing = max(-50.0, float(merged.get("line_spacing") or 0.0))
    alignment = {"bottom": 2, "middle": 5, "top": 8}.get(str(merged["position"]), 2)
    # Ignore retired background-bar settings from saved styles and old clients.
    border_style = 1
    back_alpha = int(round(0.45 * 255))
    outline = max(0.0, float(merged.get("outline") or 0.0))
    shadow = max(0.0, float(merged.get("shadow") or 0.0))
    bold = -1 if merged.get("bold") else 0
    embolden = (
        bool(merged.get("burn_embolden", True))
        and not merged.get("bold")
        and str(merged.get("font") or "") in _SINGLE_WEIGHT_FONTS
    )
    primary = _ass_color(str(merged["color"]), 0)
    outline_color = _ass_color(str(merged["outline_color"]), 0)
    back_color = _ass_color("#000000", back_alpha)

    header = [
        "[Script Info]",
        "ScriptType: v4.00+",
        f"PlayResX: {int(width)}",
        f"PlayResY: {int(height)}",
        "WrapStyle: 0",
        "ScaledBorderAndShadow: yes",
        "YCbCr Matrix: TV.709",
        "",
        "[V4+ Styles]",
        ("Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, "
         "BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, "
         "BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding"),
        (f"Style: Default,{merged['font']},{font_size:.1f},{primary},{primary},{outline_color},"
         f"{back_color},{bold},0,0,0,100,100,{letter_spacing:.1f},0,"
         f"{border_style},{outline:.1f},{shadow:.1f},{alignment},40,40,{margin_v:.0f},1"),
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]
    layout = {"width": float(width), "height": float(height),
              "alignment": float(alignment), "margin_v": float(margin_v)}
    def _dialogue(cue: dict[str, Any]) -> str:
        text = _ass_cue_text(cue["text"], max(1.0, width - 2 * _ASS_SIDE_MARGIN),
                             font_size, line_spacing, layout)
        if (bold or embolden) and str(merged.get("font") or "") in _SINGLE_WEIGHT_FONTS:
            # 单字重中文字体（SimHei / SimSun / KaiTi / FangSong / DengXian）没有 Bold 字面，
            # 只靠样式里的 Bold=-1 有的环境下不生效（用户实测：SimHei 勾了加粗看不出来）。
            # 这里再在文本里显式加一个 {\b1}，libass 会给这类字体做"合成加粗"（FreeType embolden）。
            text = "{\\b1}" + text
        return (f"Dialogue: 0,{_ass_time(cue['start'])},{_ass_time(cue['end'])},"
                f"Default,,0,0,0,,{text}")

    body = [_dialogue(cue) for cue in cues]
    path.write_text("\n".join(header + body) + "\n", encoding="utf-8")
    return path


# ------------------------------------------------------------------ 字体
_FONT_VARIANT_WORDS = {
    "bold", "italic", "oblique", "black", "heavy", "light", "thin", "medium",
    "semibold", "semi", "demibold", "demi", "extrabold", "ultrabold", "ultralight",
    "narrow", "condensed", "expanded", "regular", "book",
}


def _font_base(name: str) -> str:
    """把 "Arial Bold Italic" 这种变体名还原成基础名（只砍尾部的字重/斜体词）。"""
    words = name.split()
    while len(words) > 1 and words[-1].lower().strip("()") in _FONT_VARIANT_WORDS:
        words.pop()
    return " ".join(words) or name


def short_font_list(names: list[str] | None = None) -> list[str]:
    """挑出一份适合做下拉菜单的字体表。

    Windows 会把同一款字体的粗体/斜体当成独立条目注册（Arial Bold、Arial
    Narrow Bold Italic …），直接列出来又长又难认。这里只保留基础名：基础名
    本身在列表里时，它的变体就丢掉；某款字体只有变体名（没有基础名）时保留
    原名，免得生造一个系统里不存在的字体名。
    """
    items = names if names is not None else list_fonts()
    present = set(items)
    bases = {name for name in items if _font_base(name) == name}
    kept = [name for name in items if _font_base(name) == name or _font_base(name) not in bases]
    ordered = [name for name in ("SimHei", "Microsoft YaHei", "Microsoft YaHei UI", "SimSun",
                                "KaiTi", "FangSong", "DengXian", "Arial", "Times New Roman",
                                "Segoe UI", "Tahoma", "Verdana") if name in kept]
    rest = [name for name in kept if name not in ordered]
    return ordered + rest


def bold_font_list() -> list[str]:
    """哪些字体有真正的粗体字面（注册表里有 "<名字> Bold" 这一条）。

    Windows 把每个字重单独注册一条：SimHei 只有一条（没有粗体），
    微软雅黑有 "Microsoft YaHei Bold" ✓。界面拿这个列表提示用户。
    """
    names = list_fonts()
    lowered = {name.lower() for name in names}
    result: list[str] = []
    for name in names:
        if any(f"{name} {word}".lower() in lowered for word in ("Bold", "Semibold", "Heavy", "Black")):
            result.append(name)
    return result


def list_fonts() -> list[str]:
    names: set[str] = set()
    try:
        import winreg  # noqa: PLC0415 - 仅 Windows 需要
        # 两个位置都要读：装给"所有用户"的字体（C:\Windows\Fonts）在 HKLM，
        # 而双击字体文件直接装、或者"仅为我安装"的只在 HKCU —— 只读 HKLM 会漏掉后者
        # （用户装完字体却在下拉里找不到，就是这么来的）。
        for hive in (winreg.HKEY_LOCAL_MACHINE, winreg.HKEY_CURRENT_USER):
            try:
                key = winreg.OpenKey(hive, r"SOFTWARE\Microsoft\Windows NT\CurrentVersion\Fonts")
            except OSError:
                continue
            index = 0
            while True:
                try:
                    name, _value, _type = winreg.EnumValue(key, index)
                except OSError:
                    break
                index += 1
                clean = re.sub(r"\s*\((TrueType|OpenType|All res|VGA res)\)\s*$", "", name).strip()
                for part in re.split(r"\s*&\s*", clean):
                    if part and not part.lower().endswith((".ttf", ".otf", ".ttc", ".fon")):
                        names.add(part)
    except OSError:
        pass
    if not names:
        names = {"SimHei", "Microsoft YaHei", "SimSun", "Arial", "Noto Sans SC"}
    preferred = ["SimHei", "Microsoft YaHei", "Microsoft YaHei UI", "SimSun", "KaiTi", "FangSong"]
    ordered = [name for name in preferred if name in names]
    ordered += sorted(name for name in names if name not in preferred)
    return ordered


def default_font() -> str:
    fonts = list_fonts()
    for candidate in ("SimHei", "Microsoft YaHei"):
        if candidate in fonts:
            return candidate
    return fonts[0] if fonts else "SimHei"


# ------------------------------------------------------------------ 成片扫描
def _project_video(project: dict[str, Any], directory: Path) -> Path | None:
    recorded = str(project.get("final_video") or "").strip()
    candidates = [directory / recorded] if recorded else []
    candidates += [directory / "final" / "final_video.mp4", directory / "ecom" / "final_video.mp4"]
    for path in candidates:
        if path.is_file() and path.suffix.lower() in VIDEO_SUFFIX:
            return path
    return None


def _external_video(directory: Path | None, raw: str) -> Path | None:
    """把前端给的成片路径落成真实文件。

    - 绝对路径：直接用（一键发布里用户自己上传的素材就是这种）。
    - 相对路径：当成"项目目录下的相对路径"，基础视频的结果就存在项目里
      （basic_results/text_to_video_1/video.mp4），这样基础视频不用先拼片也能加字幕。
    """
    text = str(raw or "").strip()
    if not text:
        return None
    candidate = Path(text)
    if not candidate.is_absolute():
        if directory is None:
            return None
        candidate = directory / text
    try:
        if candidate.is_file() and candidate.suffix.lower() in VIDEO_SUFFIX:
            return candidate
    except OSError:
        return None
    return None


def list_videos(limit: int = 60) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    # 用户自己上传的视频（"上传自己的视频来上字幕"）排在最前面，
    # project_id 留空、带 external 标记 —— 提交任务时前端走 video_path 那条路。
    for entry in _uploaded_videos():
        path = Path(str(entry.get("path") or ""))
        if not path.is_file():
            continue
        items.append({
            # 用合成 id 当列表主键（同一份文件不会和别的选项撞车）；
            # 提交任务时前端走 video_path 那条路，不会拿它去查项目。
            "project_id": f"upload::{entry.get('id')}",
            "upload_id": str(entry.get("id") or ""),
            "name": str(entry.get("name") or path.stem),
            "module_type": "",
            "script": "",
            "video_path": str(path),
            "duration": float(entry.get("duration") or 0.0),
            "updated_at": str(entry.get("created_at") or ""),
            "external": True,
        })
    if not PROJECTS_DIR.is_dir():
        return items
    directories = sorted(PROJECTS_DIR.iterdir(),
                         key=lambda path: path.stat().st_mtime if path.exists() else 0, reverse=True)
    for directory in directories:
        if len(items) >= limit:
            break
        meta = directory / "project.json"
        if not meta.is_file():
            continue
        try:
            project = json.loads(meta.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        video = _project_video(project, directory)
        if video is None:
            continue
        items.append({
            "project_id": directory.name,
            "name": str(project.get("name") or directory.name),
            "module_type": str(project.get("module_type") or ""),
            "script": str(project.get("script") or project.get("relay_script") or ""),
            "video_path": str(video),
            "duration": _probe_duration(video),
            "updated_at": project.get("updated_at") or "",
        })
    return items


# ------------------------------------------------------------------ 任务管理
class SubtitleManager:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._jobs: dict[str, dict[str, Any]] = {}
        self._order: list[str] = []
        SUB_DATA_DIR.mkdir(parents=True, exist_ok=True)
        self._load()

    # ---- 持久化
    def _job_file(self, job_id: str) -> Path:
        return SUB_DATA_DIR / job_id / "job.json"

    def _load(self) -> None:
        for path in sorted(SUB_DATA_DIR.glob("*/job.json"),
                           key=lambda item: item.stat().st_mtime, reverse=True)[:80]:
            try:
                job = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not isinstance(job, dict) or not job.get("id"):
                continue
            if job.get("status") in {"queued", "running"}:
                job["status"] = "error"
                job["message"] = "软件重启，任务已中断"
            self._jobs[str(job["id"])] = job
            self._order.append(str(job["id"]))

    def _save(self, job: dict[str, Any]) -> None:
        directory = SUB_DATA_DIR / str(job["id"])
        directory.mkdir(parents=True, exist_ok=True)
        self._job_file(str(job["id"])).write_text(
            json.dumps(job, ensure_ascii=False, indent=1), encoding="utf-8")

    def _public(self, job: dict[str, Any]) -> dict[str, Any]:
        keys = ("id", "status", "message", "progress", "error", "project_id", "name", "video_path",
                "script", "lang", "duration", "confidence", "asr_text", "cues", "srt", "ass",
                "burned", "burn_seconds", "created_at", "finished_at", "width", "height", "align_ms",
                "batch_id", "batch_index", "batch_total", "batch_name",
                # 「没填文案、直接用识别文字」的任务会带这个标记，界面据此提示"这是识别原文"
                "script_from_asr")
        return {key: job.get(key) for key in keys}

    def jobs(self) -> list[dict[str, Any]]:
        with self._lock:
            return [self._public(self._jobs[job_id]) for job_id in reversed(self._order)
                    if job_id in self._jobs]

    def get(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise HTTPException(status_code=404, detail="任务不存在")
            return job

    # ---- 转写
    def submit(self, payload: dict[str, Any]) -> dict[str, Any]:
        video: Path | None = None
        project_id = str(payload.get("project_id") or "").strip()
        script = str(payload.get("script") or "")
        name = ""
        if project_id:
            directory = PROJECTS_DIR / project_id
            meta = directory / "project.json"
            if not meta.is_file():
                raise HTTPException(status_code=404, detail="项目不存在")
            project = json.loads(meta.read_text(encoding="utf-8"))
            # 显式给了视频路径就**以它为准**：批量上字幕（电商复刻一次 N 条成片）和
            # 基础视频结果都是这么传的。以前这里无条件先取"项目成片"，导致批量里每条
            # 任务都指向同一个 ecom/final_video.mp4 —— 界面上"烧录 1 / 烧录 2"看着是
            # 同一个视频、下载出来也是同一份。
            video = _external_video(directory, payload.get("video_path"))
            if video is None:
                # 没指定才回落到项目成片。
                video = _project_video(project, directory)
            if video is None:
                raise HTTPException(status_code=400, detail="这个项目还没有拼好的成片")
            script = script or str(project.get("script") or project.get("relay_script") or "")
            name = str(project.get("name") or project_id)
        else:
            raw = str(payload.get("video_path") or "").strip()
            if not raw:
                raise HTTPException(status_code=400, detail="请选择成片或填写视频路径")
            video = _external_video(None, raw)
            if video is None:
                raise HTTPException(status_code=400, detail="找不到这个视频文件")
            name = video.stem

        model = _model_path()
        if model is None:
            raise HTTPException(status_code=500, detail="缺少 whisper small 模型文件")

        job_id = uuid.uuid4().hex[:12]
        job = {
            "id": job_id, "project_id": project_id, "name": name, "video_path": str(video),
            # 没指定语种就按文案自动判（中文文案仍然是 zh，英文 / 日韩文案不再被当成中文）。
            "script": script, "lang": str(payload.get("lang") or detect_lang(script)),
            # 识别这一步就要用界面上的"每行最多"，以前这里写死默认 14，用户在界面上
            # 改成 60 也没用（只有点"按文案重新对齐"才会用新值）。
            "max_chars": int(payload.get("max_chars") or DEFAULT_STYLE["max_chars"]),
            "status": "queued", "message": "排队中", "progress": 0.0, "error": "",
            "duration": _probe_duration(video), "confidence": None, "asr_text": "",
            "cues": [], "srt": None, "ass": None, "burned": None, "burn_seconds": None,
            "created_at": _now(), "finished_at": None,
            # 批量上字幕（电商复刻那种一次给 N 条成片）用这几个字段把任务串成一批，
            # 单条任务这几个字段都是空值，老流程完全不受影响。
            "batch_id": str(payload.get("batch_id") or ""), "batch_name": str(payload.get("batch_name") or ""),
            "batch_index": int(payload.get("batch_index") or 0), "batch_total": int(payload.get("batch_total") or 0),
        }
        with self._lock:
            self._jobs[job_id] = job
            self._order.append(job_id)
            self._save(job)
        threading.Thread(target=self._transcribe, args=(job_id, str(model)), daemon=True).start()
        return self._public(job)

    def _transcribe(self, job_id: str, model_path: str) -> None:
        job = self.get(job_id)
        directory = SUB_DATA_DIR / job_id
        directory.mkdir(parents=True, exist_ok=True)
        asr_file = directory / "asr.json"
        job.update({"status": "running", "message": "正在识别音频（本机 whisper）…", "progress": 0.1})
        _acquire_gpu_slot()
        try:
            command = [sys.executable, "-X", "utf8", str(WORKER_PATH), "--src", str(job["video_path"]),
                       "--out", str(asr_file), "--lang", str(job["lang"]), "--model", model_path,
                       # 中文固定提示"用简体"：whisper 默认经常吐繁体，而"没填文案"时字幕文字就是它。
                       "--prompt", ("以下是普通话的内容，请全部用简体中文。" if str(job["lang"]).startswith("zh") else "")]
            env = dict(os.environ)
            env["PYTHONUTF8"] = "1"
            process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                       creationflags=_NO_WINDOW,
                                       text=True, encoding="utf-8", errors="replace", env=env)
            try:
                stdout, stderr = process.communicate(timeout=JOB_TIMEOUT_SECONDS)
            except subprocess.TimeoutExpired:
                process.kill()
                raise RuntimeError(f"转写超过 {int(JOB_TIMEOUT_SECONDS)} 秒，已终止")
            if not asr_file.is_file():
                raise RuntimeError((stderr or stdout or "转写进程没有输出").strip()[-400:])
            payload = json.loads(asr_file.read_text(encoding="utf-8"))
            if not payload.get("ok"):
                raise RuntimeError(str(payload.get("error") or "转写失败"))
            words = [word for segment in payload.get("segments") or [] for word in segment.get("words") or []]
            duration = float(job.get("duration") or 0.0)
            width, height = _probe_size(Path(job["video_path"]))
            started = time.time()
            # 没填文案（例如用户直接上传自己的视频）时，就用识别出来的文字本身当文案：
            # 它和 word 时间戳天然一一对应，等于"纯识别字幕"。填了文案则文案优先，
            # whisper 只负责给时间点（文字永远用用户原文，听得不准也不会改字）。
            script = str(job.get("script") or "").strip()
            script_from_asr = False
            if not script:
                script = str(payload.get("text") or "").strip()
                script_from_asr = True
                job["script"] = script
            cues, confidence = align_script(script, words, duration,
                                            int(job.get("max_chars") or DEFAULT_STYLE["max_chars"]),
                                            _style_box(width, height))
            job.update({
                "status": "complete",
                "message": ("识别完成：这次没有文案，字幕文字取自本机识别结果，可以预览 / 改字 / 导出"
                            if script_from_asr else "识别完成，可以预览 / 改字 / 导出"),
                "progress": 1.0, "asr_text": str(payload.get("text") or ""),
                "cues": cues, "confidence": round(confidence, 4), "width": width, "height": height,
                "segments": payload.get("segments") or [], "words": words,
                "script_from_asr": script_from_asr,
                "srt": str(write_srt(cues, directory / "out.srt")) if cues else None,
                "ass": None, "align_ms": int((time.time() - started) * 1000),
                "asr_seconds": payload.get("asr_s"), "finished_at": _now(),
            })
        except Exception as exc:  # noqa: BLE001
            job.update({"status": "error", "message": "识别失败", "error": f"{type(exc).__name__}: {exc}",
                        "finished_at": _now()})
        finally:
            _release_gpu_slot()
            with self._lock:
                self._save(job)

    # ---- 重新对齐 / 导出
    def align(self, job_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        job = self.get(job_id)
        words = job.get("words") or []
        if not words:
            raise HTTPException(status_code=400, detail="这个任务还没有识别结果")
        script = str(payload.get("script") or job.get("script") or "")
        max_chars = int(payload.get("max_chars") or DEFAULT_STYLE["max_chars"])
        duration = float(job.get("duration") or 0.0)
        cues, confidence = align_script(script, words, duration, max_chars,
                                        _style_box(float(job.get("width") or 1080),
                                                   float(job.get("height") or 1920)))
        directory = SUB_DATA_DIR / job_id
        job.update({"script": script, "cues": cues, "confidence": round(confidence, 4),
                    "message": "已按文案重新对齐"})
        job["srt"] = str(write_srt(cues, directory / "out.srt")) if cues else None
        with self._lock:
            self._save(job)
        return self._public(job)

    def export(self, job_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        job = self.get(job_id)
        cues = payload.get("cues") or job.get("cues") or []
        if not cues:
            raise HTTPException(status_code=400, detail="还没有字幕内容")
        directory = SUB_DATA_DIR / job_id
        font = str(payload.get("font") or DEFAULT_STYLE["font"])
        style = dict(DEFAULT_STYLE)
        style.update({k: v for k, v in (payload.get("style") or {}).items() if k in DEFAULT_STYLE})
        if payload.get("font"):
            style["font"] = font
        width = int(job.get("width") or 1080)
        height = int(job.get("height") or 1920)
        job["cues"] = cues
        job["srt"] = str(write_srt(cues, directory / "out.srt"))
        job["ass"] = str(write_ass(cues, directory / "out.ass", style, width, height))
        with self._lock:
            self._save(job)
        return self._public(job)

    # ---- 烧录
    def burn(self, job_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        job = self.get(job_id)
        if job.get("status") == "burning":
            raise HTTPException(status_code=409, detail="这条已经在烧录了")
        self.export(job_id, payload)
        job.update({"status": "burning", "message": "正在烧录硬字幕（视频时长级，请稍等）…", "progress": 0.05})
        threading.Thread(target=self._burn, args=(job_id,), daemon=True).start()
        return self._public(job)

    def _burn(self, job_id: str) -> None:
        job = self.get(job_id)
        directory = SUB_DATA_DIR / job_id
        source = Path(str(job["video_path"]))
        target = directory / "final_subtitled.mp4"
        _acquire_gpu_slot()
        started = _now()
        try:
            command = [str(FFMPEG), "-y", "-hide_banner", "-loglevel", "error", "-nostats",
                       "-progress", "pipe:1", "-i", str(source), "-vf", "subtitles=out.ass",
                       "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
                       "-c:a", "copy", "-movflags", "+faststart", target.name]
            process = subprocess.Popen(command, cwd=str(directory), stdout=subprocess.PIPE,
                                       stderr=subprocess.PIPE, creationflags=_NO_WINDOW,
                                       text=True, encoding="utf-8", errors="replace")
            duration = float(job.get("duration") or 0.0)
            while True:
                line = process.stdout.readline()
                if not line:
                    break
                if line.startswith("out_time_ms=") and duration > 0:
                    try:
                        done = float(line.split("=", 1)[1]) / 1_000_000.0
                    except ValueError:
                        continue
                    job["progress"] = round(min(0.99, max(0.05, done / duration)), 4)
            process.wait()
            if process.returncode != 0 or not target.is_file():
                detail = (process.stderr.read() or "").strip()[-300:]
                raise RuntimeError(detail or "ffmpeg 烧录失败")
            job.update({"status": "complete", "message": "硬字幕已生成", "progress": 1.0,
                        "burned": str(target), "burn_seconds": round(_now() - started, 2),
                        "finished_at": _now()})
        except Exception as exc:  # noqa: BLE001
            job.update({"status": "error", "message": "烧录失败", "error": f"{type(exc).__name__}: {exc}",
                        "finished_at": _now()})
        finally:
            _release_gpu_slot()
            with self._lock:
                self._save(job)

    def delete(self, job_id: str) -> dict[str, Any]:
        import shutil
        with self._lock:
            self._jobs.pop(job_id, None)
            if job_id in self._order:
                self._order.remove(job_id)
        shutil.rmtree(SUB_DATA_DIR / job_id, ignore_errors=True)
        return {"ok": True}

    def clear(self) -> dict[str, Any]:
        """清空全部字幕任务：逐条走 delete（记录 + 产物目录），不动各模块的项目/成片。"""
        with self._lock:
            ids = list(self._order)
        removed = 0
        for job_id in ids:
            try:
                self.delete(job_id)
                removed += 1
            except Exception:  # noqa: BLE001  单条失败不影响其它
                continue
        return {"ok": True, "removed": removed, "jobs": []}

    # ---- 批量（一次给多条成片上同一套字幕）
    def batch_jobs(self, batch_id: str) -> list[dict[str, Any]]:
        with self._lock:
            return [
                self._public(self._jobs[job_id])
                for job_id in self._order
                if job_id in self._jobs and str(self._jobs[job_id].get("batch_id") or "") == batch_id
            ]

    def batch_submit(self, payload: dict[str, Any]) -> dict[str, Any]:
        """给一批成片建同一组字幕任务：文案、样式共用，时间点各自对齐。"""
        raw = payload.get("videos") or []
        if not isinstance(raw, list) or not raw:
            raise HTTPException(status_code=400, detail="这一批没有可用的成片")
        project_id = str(payload.get("project_id") or "").strip()
        script = str(payload.get("script") or "")
        # 留空交给 submit() 按"最终用到的文案"判语种：批量时前端可能不传 script，
        # 由 submit() 从项目里取，这里提前判会拿到空串。
        lang = str(payload.get("lang") or "")
        name = str(payload.get("name") or "").strip() or "批量上字幕"
        batch_id = uuid.uuid4().hex[:10]
        total = len(raw)
        created: list[dict[str, Any]] = []
        try:
            for order, entry in enumerate(raw):
                relative = entry if isinstance(entry, str) else str(
                    (entry or {}).get("video_path") or (entry or {}).get("path") or "")
                body = {
                    "script": script, "lang": lang, "video_path": relative,
                    "batch_id": batch_id, "batch_name": name,
                    "batch_index": order + 1, "batch_total": total,
                }
                if project_id:
                    body["project_id"] = project_id
                created.append(self.submit(body))
        except HTTPException:
            for job in created:
                self.delete(str(job["id"]))
            raise
        with self._lock:
            for job in created:
                record = self._jobs.get(str(job["id"]))
                if record is None:
                    continue
                record["name"] = f"{name} · {record.get('batch_index')}/{total}"
                self._save(record)
        return {"batch_id": batch_id, "name": name, "project_id": project_id, "total": total,
                "jobs": self.batch_jobs(batch_id)}

    def batch_align(self, batch_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        """整批换文案后重新对齐（每条按自己的识别结果算时间点）。"""
        script = str(payload.get("script") or "")
        if not script.strip():
            raise HTTPException(status_code=400, detail="文案是空的")
        max_chars = int(payload.get("max_chars") or DEFAULT_STYLE["max_chars"])
        results = []
        for job in self.batch_jobs(batch_id):
            if not job.get("cues"):
                continue
            try:
                results.append(self.align(str(job["id"]), {"script": script, "max_chars": max_chars}))
            except HTTPException:
                continue
        if not results:
            raise HTTPException(status_code=400, detail="这一批还没有识别完成的字幕")
        return {"batch_id": batch_id, "jobs": results}

    def batch_burn(self, batch_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        """整批烧录：样式统一用前端传的，逐条排队跑（同一时间只有一条在编）。"""
        jobs = self.batch_jobs(batch_id)
        if not jobs:
            raise HTTPException(status_code=404, detail="找不到这一批字幕任务")
        script = str(payload.get("script") or "")
        if script.strip():
            try:
                self.batch_align(batch_id, {"script": script, "max_chars": payload.get("max_chars")})
            except HTTPException:
                pass
        style = dict(DEFAULT_STYLE)
        style.update({k: v for k, v in (payload.get("style") or {}).items() if k in DEFAULT_STYLE})
        if payload.get("font"):
            style["font"] = str(payload["font"])
        pending: list[str] = []
        waiting: list[str] = []
        for job in jobs:
            job_id = str(job["id"])
            if not job.get("cues"):
                waiting.append(job_id)
                continue
            if str(job.get("status")) == "burning":
                continue
            self.export(job_id, {"style": style, "font": style.get("font")})
            record = self.get(job_id)
            record.update({"status": "burning", "message": "正在烧录硬字幕（这一批按顺序一条条来）…",
                           "progress": 0.05})
            with self._lock:
                self._save(record)
            pending.append(job_id)
        if not pending and not waiting:
            raise HTTPException(status_code=400, detail="这一批没有可以烧录的字幕")
        if pending:
            threading.Thread(target=self._burn_batch, args=(pending,), daemon=True).start()
        return {"batch_id": batch_id, "pending": pending, "waiting": waiting, "jobs": self.batch_jobs(batch_id)}

    def _burn_batch(self, job_ids: list[str]) -> None:
        for job_id in job_ids:
            # _burn 自己会把失败写进 job，这里只要保证一条失败不影响后面的。
            self._burn(job_id)

    def batch_delete(self, batch_id: str) -> dict[str, Any]:
        ids = [str(job["id"]) for job in self.batch_jobs(batch_id)]
        for job_id in ids:
            self.delete(job_id)
        return {"ok": True, "deleted": ids}


manager = SubtitleManager()


def cleanup_orphan_dirs() -> dict[str, Any]:
    """清掉"任务记录已经不在列表里"的字幕产物目录。

    为什么会堆起来：任务管理器只保留最近 HISTORY_LIMIT 条记录，更老的记录被丢掉，
    但 data/subtitles/<任务id>/ 目录还留着。而一键发布的候选列表是按这个目录扫描的，
    于是同一个片子烧过几次就列几条，看着像"一堆重复项目"（用户反馈过）。
    只删烧字幕的产物目录，不动各模块的项目、成片和原片；uploads 目录不碰。
    """
    import shutil

    known = {str(job.get("id") or "") for job in manager.jobs()}
    removed = 0
    for directory in sorted(SUB_DATA_DIR.glob("*/")):
        name = directory.name
        if name in known or name == "uploads":
            continue
        shutil.rmtree(directory, ignore_errors=True)
        if not directory.exists():
            removed += 1
    return {"ok": True, "removed": removed, "kept": len(known)}


# ------------------------------------------------------------------ 样式
def load_style() -> dict[str, Any]:
    style = dict(DEFAULT_STYLE)
    if STYLE_PATH.is_file():
        try:
            saved = json.loads(STYLE_PATH.read_text(encoding="utf-8"))
            style.update({k: v for k, v in saved.items() if k in DEFAULT_STYLE})
        except (OSError, ValueError):
            pass
    if not style.get("font"):
        style["font"] = default_font()
    return style


def save_style(payload: dict[str, Any]) -> dict[str, Any]:
    style = load_style()
    style.update({k: v for k, v in (payload or {}).items() if k in DEFAULT_STYLE})
    SUB_DATA_DIR.mkdir(parents=True, exist_ok=True)
    STYLE_PATH.write_text(json.dumps(style, ensure_ascii=False, indent=1), encoding="utf-8")
    return style


# ------------------------------------------------------------------ HTTP 接口
router = APIRouter(prefix="/api/subtitles", tags=["subtitles"])


@router.get("/status")
def subtitle_status() -> dict[str, Any]:
    model = _model_path()
    return {
        "model": str(model) if model else "",
        "model_ready": bool(model),
        "fonts": short_font_list()[:60],
        # 有真正粗体字面的字体（注册表里存在 "<名字> Bold" 这一条）。
        # 界面用它提示"当前字体没有粗体字面" —— SimHei / SimSun 这类只有一个字重，
        # 勾了加粗也只能靠合成加粗，效果有限，得让用户知道。
        "bold_fonts": bold_font_list(),
        "default_font": default_font(),
        "style": load_style(),
        "video_gate_active": False,
        "jobs": len(manager.jobs()),
    }


@router.get("/videos")
def subtitle_videos() -> dict[str, Any]:
    return {"videos": list_videos()}


@router.post("/upload")
async def subtitle_upload(file: UploadFile = File(...)) -> dict[str, Any]:
    """上传自己的视频来上字幕：不建项目，直接放进 data/subtitles/uploads/ 并登记索引。"""
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in VIDEO_SUFFIX:
        raise HTTPException(status_code=400, detail="请上传 mp4 / mov / mkv / webm 视频")
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    upload_id = uuid.uuid4().hex[:12]
    target = UPLOADS_DIR / f"{upload_id}{suffix}"
    try:
        with target.open("wb") as handle:
            while chunk := await file.read(1 << 20):
                handle.write(chunk)
        if target.stat().st_size <= 0:
            raise HTTPException(status_code=400, detail="上传的视频是空文件")
        duration = _probe_seconds(target)
    except Exception:
        target.unlink(missing_ok=True)
        raise
    entry = {
        "id": upload_id, "name": Path(file.filename or target.name).name,
        "path": str(target), "duration": duration, "created_at": _now(),
    }
    items = [item for item in _uploaded_videos() if str(item.get("id")) != upload_id] + [entry]
    _write_uploaded_videos(items)
    return {"id": upload_id, "name": entry["name"], "video_path": str(target), "duration": duration}


@router.delete("/uploads/{upload_id}")
def subtitle_delete_upload(upload_id: str) -> dict[str, Any]:
    items = _uploaded_videos()
    removed = next((item for item in items if str(item.get("id")) == upload_id), None)
    if removed is None:
        raise HTTPException(status_code=404, detail="这个上传视频不存在")
    Path(str(removed.get("path") or "")).unlink(missing_ok=True)
    _write_uploaded_videos([item for item in items if str(item.get("id")) != upload_id])
    return {"ok": True}


@router.get("/uploads/{upload_id}/file")
def subtitle_upload_file(upload_id: str) -> FileResponse:
    """预览用：把上传的视频本体返回给页面播放（支持 Range，浏览器能拖动进度条）。"""
    entry = next((item for item in _uploaded_videos() if str(item.get("id")) == upload_id), None)
    path = Path(str((entry or {}).get("path") or ""))
    if not path.is_file():
        raise HTTPException(status_code=404, detail="上传的视频不存在")
    return FileResponse(path, media_type="video/mp4", filename=None)


@router.get("/jobs")
def subtitle_jobs() -> list[dict[str, Any]]:
    return manager.jobs()


@router.get("/jobs/{job_id}")
def subtitle_job(job_id: str) -> dict[str, Any]:
    return manager._public(manager.get(job_id))


@router.post("/jobs")
def subtitle_create(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
    return manager.submit(payload)


@router.post("/batch")
def subtitle_batch_create(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
    return manager.batch_submit(payload)


@router.post("/batch/{batch_id}/align")
def subtitle_batch_align(batch_id: str, payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
    return manager.batch_align(batch_id, payload)


@router.post("/batch/{batch_id}/burn")
def subtitle_batch_burn(batch_id: str, payload: dict[str, Any] = Body(default={})) -> dict[str, Any]:
    return manager.batch_burn(batch_id, payload)


@router.post("/batch/{batch_id}/delete")
def subtitle_batch_delete(batch_id: str) -> dict[str, Any]:
    return manager.batch_delete(batch_id)


@router.post("/jobs/{job_id}/align")
def subtitle_align(job_id: str, payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
    return manager.align(job_id, payload)


@router.post("/jobs/{job_id}/export")
def subtitle_export(job_id: str, payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
    return manager.export(job_id, payload)


@router.post("/jobs/{job_id}/burn")
def subtitle_burn(job_id: str, payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
    return manager.burn(job_id, payload)


@router.post("/jobs/{job_id}/delete")
def subtitle_delete(job_id: str) -> dict[str, Any]:
    return manager.delete(job_id)


@router.post("/jobs/clear")
def subtitle_clear() -> dict[str, Any]:
    """清空"最近任务"：和单条删除同一套语义 —— 只删字幕任务记录与它们的产物，
    各模块的项目 / 成片 / 分镜一律不动。"""
    return manager.clear()


@router.get("/jobs/{job_id}/file/{name}")
def subtitle_file(job_id: str, name: str) -> FileResponse:
    if name not in {"out.srt", "out.ass", "final_subtitled.mp4"}:
        raise HTTPException(status_code=400, detail="文件名不合法")
    path = SUB_DATA_DIR / job_id / name
    if not path.is_file():
        raise HTTPException(status_code=404, detail="文件不存在")
    media = "video/mp4" if name.endswith(".mp4") else "text/plain; charset=utf-8"
    return FileResponse(path, media_type=media, filename=name)


@router.post("/style")
def subtitle_style(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
    return save_style(payload)
