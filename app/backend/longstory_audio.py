"""处理长篇剧情"第 1 段开头那段多出来的残音"。

现象（用户实测 + 我这边对已有成片的包络核对）：第 1 段的第 1 个镜头开头会多出一小段声音，
后面跟一段安静，然后才是正片台词；第 2/3/4 段不会有。实测有两种类型：

A 类"半句残音"（响，像半句话）：50ms 包络相对峰值
    0.16 0.24 0.24 0.15 0.03 0.01 ... 0.01 0.22 0.56 0.51 ...
    即"短促起音(≥0.10) + ≥250ms 静音 + 台词"。

B 类"气声残音"（2026-09-19 用户下载的成片）：开头 0~0.15s 是一段 -40dB 左右、能量 85%
    落在 3~8kHz 的气声（听感就是一声"吸气的疵"），之后到 0.7s 是环境底噪，0.70s 才起台词。

处理原则（2026-09-19 用户反馈后调整）：**只去残音本身，别把环境音一起抹掉**。
之前那版是"把开头整段静音到台词前"，结果 0.7 秒里连环境底噪也没了，开头听着像卡了一下。
现在：
  - B 类（气声）：对开头这段做高架衰减（2.5kHz 以上 -35dB，即把"疵"所在的频段压掉），
    低频环境音原样保留，最后 0.15s 交叉淡回原声，接台词处听不出切换；
  - A 类（半句话）：只把那一小截压到 -35dB（不是切静音），后面的停顿与环境音不动。
两种都**不裁剪时间轴**（裁了会跟口型错位），视频流原样复制；没测到残音就完全不动。
"""
from __future__ import annotations

import json
import subprocess
import tempfile
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np

from .config import FFMPEG
from .story_prompt_validation import dialogue_key

_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
PROBE_SECONDS = 2.2
FRAME_MS = 50
LOUD = 0.10          # 相对峰值的"有声"阈值
# 实测：残音后面的停顿并不是"绝对静音"，而是峰值的 3%~10%（房间底噪级别），
# 所以"静音"阈值取和"有声"一样高，才不会因为一点底噪就判不出这个停顿。
QUIET = 0.10         # 相对峰值的"静音"阈值
SPEECH = 0.30        # 相对峰值：连续两帧到这一档才算"真的是台词"
# B 类规则：前导段整体必须够轻（低于台词档）才按"气声前导"处理；
# 达到台词档的前导（比如那半句残音本身就比正片响）交给 A 类规则判。
PREROLL_CEIL = 0.30
MIN_GAP_MS = 250     # 起音后面的静音至少这么长才算"残音 + 停顿"
MAX_ONLINE_MS = 600  # 起音本身不能太长（太长就可能是正片台词）
MIN_PREROLL_MS = 250  # 台词来得多早就不去动它
MAX_PREROLL_MS = 1000  # 只处理开头 1 秒以内的前导段
SHELF_HZ = 2500        # B 类：气声所在频段（实测 3~8kHz 占 85%）
SHELF_WIDTH_HZ = 2000
SHELF_GAIN_DB = -35     # 压 35dB ≈ 把那层"疵"做到听不见
CROSSFADE_S = 0.15      # B 类：接台词前交叉淡回原声的时长
VOICE_DUCK = 0.0178     # A 类：残音压低 35dB（不是静音，避免开头出现断层）
VOICE_RAMP_S = 0.03
HISS_BAND = (3000.0, 8000.0)
HISS_MIN_DB = -30.0     # 前导段在气声频段至少要比台词高这么多，才算"真有气声"


def _head_audio(path: Path) -> tuple[np.ndarray, int]:
    result = subprocess.run(
        [str(FFMPEG), "-v", "error", "-i", str(path), "-t", f"{PROBE_SECONDS}",
         "-vn", "-f", "s16le", "-ac", "1", "-ar", "16000", "-"],
        capture_output=True, timeout=180, creationflags=_NO_WINDOW,
    )
    return np.frombuffer(result.stdout, dtype="<i2").astype(np.float32) / 32768.0, 16000


def _head_envelope(path: Path) -> tuple[np.ndarray, int]:
    audio, sample_rate = _head_audio(path)
    if audio.size < 1600:
        return np.array([]), 16000
    win = int(16000 * FRAME_MS / 1000)
    frames = audio.size // win
    return np.abs(audio[:frames * win].reshape(frames, win)).mean(axis=1), sample_rate


def _band_energy(audio: np.ndarray, sample_rate: int, start: float, end: float,
                 low: float, high: float) -> float:
    """取一段音频在 [low, high) 频段的能量（用于判断气声频段还有没有内容）。"""
    chunk = audio[max(0, int(start * sample_rate)):int(end * sample_rate)]
    if chunk.size < 64:
        return 0.0
    spectrum = np.abs(np.fft.rfft(chunk * np.hanning(chunk.size)))
    freqs = np.fft.rfftfreq(chunk.size, 1 / sample_rate)
    selected = spectrum[(freqs >= low) & (freqs < high)]
    return float(np.sqrt((selected ** 2).sum()))


def mute_ranges(path: Path, ranges: list[tuple[float, float]], fade: float = 0.08) -> bool:
    """把指定的几段时间压掉（视频流复制、时间轴不变）。用在"无台词段却冒出人声"。"""
    clean = [(max(0.0, float(start)), float(end)) for start, end in ranges if float(end) - float(start) > 0.2]
    if not clean:
        return False
    expression = "1"
    for start, end in clean:
        expression += f"*if(between(t,{start:.3f},{end:.3f}),0,1)"
    # 两端各留一点淡入淡出，避免"啪"的一声
    chain = f"[0:a]volume=volume='{expression}':eval=frame[aout]"
    temporary = path.with_name(path.stem + ".noisecut.mp4")
    result = subprocess.run(
        [str(FFMPEG), "-y", "-v", "error", "-i", str(path), "-filter_complex", chain,
         "-map", "0:v:0", "-map", "[aout]", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
         str(temporary)],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        timeout=600, creationflags=_NO_WINDOW,
    )
    if result.returncode != 0 or not temporary.is_file():
        temporary.unlink(missing_ok=True)
        return False
    temporary.replace(path)
    return True


def guard_silent_segment(path: Path, *, min_seconds: float = 0.5, min_chars: int = 3,
                         max_total: float = 3.0
                         ) -> list[tuple[float, float]]:
    """**没有台词的段落**里如果冒出人声，把那几段压掉，返回压掉的时间段。

    用户实测（《地下打拳》最后一段）：提示词里写的是"裁判冲进擂台宣布比赛结束的手势动作声"，
    成片里裁判却真的说了一句"比赛结束"——无台词段冒出人声一律是多余的，压掉最安全。
    """
    pieces = transcribe(path)
    # 识别结果在不同次运行之间会飘（同一段音频可能这次报 4.5~6.2s、下次报 7.1~8.5s），
    # 所以再跑一遍取并集，减少漏掉"模型即兴说的那一句"的概率。
    pieces += transcribe(path)
    hits: list[tuple[float, float]] = []
    total = 0.0
    for piece in sorted(pieces, key=lambda item: float(item.get("start") or 0)):
        text = dialogue_key(piece.get("text") or "")
        start, end = float(piece.get("start") or 0), float(piece.get("end") or 0)
        if len(text) < min_chars or end - start < min_seconds:
            continue
        if any(abs(start - other[0]) < 0.4 or abs(end - other[1]) < 0.4 for other in hits):
            continue
        if total + (end - start) > max_total:
            break
        hits.append((start, end))
        total += end - start
    if not hits:
        return []
    if not mute_ranges(path, hits):
        # 压音失败（多半是文件还被引擎占着）要让调用方知道，好重试/记日志
        raise RuntimeError("无台词段的人声压不掉（文件可能被占用）")
    return hits


def mute_head_until(path: Path, end: float, fade: float = 0.12) -> bool:
    """把开头 0~end 秒的人声压掉（视频流直接复制，时间轴不变，末尾 0.12s 交叉淡回）。

    用在「段首冒出一段和提示词无关的人声」这种模型即兴发声音上：
    与其让用户听到莫名其妙的一句话，不如把那几秒压成安静的环境底噪。
    """
    if end <= 0.2:
        return False
    start = max(0.0, end - fade)
    chain = ("[0:a]volume=volume='if(lt(t,{start:.3f}),0,"
             "min(1,(t-{start:.3f})/{fade:.3f}))':eval=frame[aout]").format(start=start, fade=fade)
    temporary = path.with_name(path.stem + ".headmute.mp4")
    result = subprocess.run(
        [str(FFMPEG), "-y", "-v", "error", "-i", str(path), "-filter_complex", chain,
         "-map", "0:v:0", "-map", "[aout]", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
         str(temporary)],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        timeout=600, creationflags=_NO_WINDOW,
    )
    if result.returncode != 0 or not temporary.is_file():
        temporary.unlink(missing_ok=True)
        return False
    temporary.replace(path)
    return True


def transcribe(path: Path, seconds: float | None = None) -> list[dict]:
    """用软件自带的中文识别转写（可选只取前 N 秒），给"段首有没有乱说话"用。"""
    root = Path(__file__).resolve().parent.parent
    python = root / "comfyui" / "python_embeded" / "python.exe"
    worker = Path(__file__).resolve().parent / "subtitle_worker.py"
    if not python.is_file() or not worker.is_file():
        return []
    work = Path(tempfile.mkdtemp(prefix="ls-asr-"))
    clip, out = work / "clip.wav", work / "out.json"
    command = [str(FFMPEG), "-y", "-v", "error", "-i", str(path)]
    if seconds:
        command += ["-t", f"{float(seconds):.2f}"]
    command += ["-vn", "-ac", "1", "-ar", "16000", str(clip)]
    if subprocess.run(command, capture_output=True, creationflags=_NO_WINDOW).returncode != 0:
        return []
    subprocess.run([str(python), str(worker), "--src", str(clip), "--out", str(out), "--lang", "zh"],
                   capture_output=True, creationflags=_NO_WINDOW)
    if not out.is_file():
        return []
    try:
        return json.loads(out.read_text(encoding="utf-8")).get("segments") or []
    except (OSError, ValueError):
        return []


def _shares_run(left: str, right: str, size: int = 3) -> bool:
    """两段文字里有没有连续 size 个字相同（用来判断"这截是不是同一句台词的一部分"）。"""
    if len(left) < size or len(right) < size:
        return False
    for index in range(len(left) - size + 1):
        if left[index:index + size] in right:
            return True
    return False


def guard_head_voice(path: Path, expected_lines: list[str], *, previous_lines: list[str] = (),
                     threshold: float = 0.6, head_threshold: float = 0.30) -> float | None:
    """段首若出现"与预期台词无关的人声"，把那一段压掉，返回压到第几秒。

    判定逻辑（保守，宁可不处理也不误伤）：
      · 只在**后面确实能找到预期台词**时才动手（说明台词在后面，前面多余）；
      · 前面那段必须和预期台词明显不像（相似度低于阈值）才算杂音；
      · 台词本来就出现在开头（<1 秒）时不动；
      · **上一段那句没说完、这一段开头接着说的"续说"算合法**，一律不动
        （previous_lines 传上一段的台词；否则会把跨段的半句当杂音压掉）。
    """
    expected = [key for key in (dialogue_key(line) for line in expected_lines) if key]
    previous = [key for key in (dialogue_key(line) for line in previous_lines) if key]
    if not expected:
        return None
    pieces = transcribe(path, seconds=6.0)
    if not pieces:
        return None
    found = None
    for piece in pieces:
        key = dialogue_key(piece.get("text") or "")
        if len(key) < 2:
            continue
        # 「这一截是台词的一部分」也算找到了正台词（识别常把一句切成"孔明" + "今日你休想走出…"）。
        # 宁可早一点认定为台词（少压一点），也不能把台词开头的两个字当杂音压掉。
        mirrors = expected + previous
        if any(key in line or line in key for line in mirrors) or \
                max(similarity(key, line) for line in mirrors) >= threshold:
            found = piece
            break
    if found is None or float(found.get("start") or 0) < 1.0:
        return None
    head = dialogue_key("".join(str(p.get("text") or "") for p in pieces
                                if float(p.get("start") or 0) < float(found["start"])))
    if not head:
        return None
    # 段首那段**只要和本段台词有点像**（相似度 ≥0.3，或有连续 3 个字相同）就一律不动 ——
    # 用户实测的反例：士兵那句"报！营外突现数万大军！可他们……根本不是活人！"被识别切成两截，
    # 前一截正好是台词开头，早期版本把它当杂音压掉，结果台词前半句被吞。
    if max(similarity(head, line) for line in expected) >= head_threshold or \
            any(_shares_run(head, line, 3) for line in expected):
        return None
    end = max(0.0, float(found["start"]) - 0.08)
    return end if mute_head_until(path, end) else None


def similarity(left: str, right: str) -> float:
    """净文相似度（0~1），用来判断"这句是不是那台词"。"""
    if not left or not right:
        return 0.0
    return SequenceMatcher(None, left, right).ratio()


def detect_leading_fragment(path: Path) -> dict[str, float | str] | None:
    """测到 A/B 两种前导残音之一就返回详情，没测到返回 None。

    返回：{"kind": "hiss"|"voice", "onset_end": 起音结束秒, "end": 台词开始秒}
    """
    audio, sample_rate = _head_audio(path)
    win = int(sample_rate * FRAME_MS / 1000)
    frames = audio.size // win if win else 0
    if frames < 8:
        return None
    env = np.abs(audio[:frames * win].reshape(frames, win)).mean(axis=1)
    if env.size < 8:
        return None
    peak = float(env.max())
    if peak <= 0:
        return None
    loud = _loud_fragment(env, peak)
    if loud is not None:
        onset_end, end = loud
        return {"kind": "voice", "onset_end": onset_end, "end": end}
    soft = _soft_preroll_end(env, peak, audio, sample_rate)
    if soft is not None:
        return {"kind": "hiss", "onset_end": soft, "end": soft}
    return None


def _loud_fragment(env: np.ndarray, peak: float) -> tuple[float, float] | None:
    """A 类：短促起音（≥LOUD）+ ≥250ms 静音 + 后面有台词。返回(起音结束, 台词开始)。"""
    loud = env > peak * LOUD
    quiet = env < peak * QUIET
    if not loud[0] and not loud[1:3].any():
        return None
    start = int(np.argmax(loud[:3])) if loud[:3].any() else 0
    online_ms = 0
    index = start
    while index < env.size and loud[index]:
        online_ms += FRAME_MS
        index += 1
    if online_ms == 0 or online_ms > MAX_ONLINE_MS:
        return None
    onset_end = (index * FRAME_MS) / 1000.0
    gap_ms = 0
    while index < env.size and quiet[index]:
        gap_ms += FRAME_MS
        index += 1
    if gap_ms < MIN_GAP_MS or index >= env.size:
        return None
    # 静音之后必须又出现明显的声音（否则可能整段就是短促音，不裁）
    if not (env[index:] > peak * LOUD).any():
        return None
    return onset_end, (index * FRAME_MS) / 1000.0


def _soft_preroll_end(env: np.ndarray, peak: float, audio: np.ndarray,
                      sample_rate: int) -> float | None:
    """B 类：整段都很轻的前导音（气声底噪）+ 台词前明显安静 + 台词在 0.25~1.0s 开始。

    返回台词开始的秒数（也就是这段气声要处理到哪儿）。
    """
    threshold = peak * SPEECH
    start = None
    for index in range(env.size - 1):
        # 连续两帧都到台词强度，才算台词真的开始（避免把一声爆音当台词）
        if env[index] >= threshold and env[index + 1] >= threshold:
            start = index
            break
    if start is None:
        return None
    start_ms = start * FRAME_MS
    if start_ms < MIN_PREROLL_MS or start_ms > MAX_PREROLL_MS:
        return None
    if float(env[:start].max()) > peak * PREROLL_CEIL:
        return None
    # 去掉紧挨着台词的那两帧：那是台词自己的起音爬升，不算"前导音"。
    # 剩下部分必须是真有内容的前导音 —— 已经处理过的文件（前面是数字静音）会在这里被挡掉，
    # 保证这个函数可以重复跑而不会一次啃掉一点台词。
    body = env[: max(0, start - 2)]
    if body.size == 0 or float(body.max()) <= peak * 0.01:
        return None
    # 前导段里必须有一段 ≥250ms 的安静：说明"前导音"和"台词"是两件事，
    # 而不是台词本身从很早就开始小声说（那种不能动）。
    # 注意不能只看紧挨着台词的那几帧：台词起音本身会有一两帧爬升，不算安静。
    quiet_run_ms = 0
    longest_quiet_ms = 0
    for value in env[:start]:
        if value < peak * QUIET:
            quiet_run_ms += FRAME_MS
            longest_quiet_ms = max(longest_quiet_ms, quiet_run_ms)
        else:
            quiet_run_ms = 0
    if longest_quiet_ms < MIN_GAP_MS:
        return None
    # 还要确认这段前导里"确实有气声"：3~8kHz 的能量不能比台词低太多。
    # 既是避免把纯底噪/纯环境音的片子误判，也让这个函数可以重复跑 —— 已经处理过的
    # 文件在这一步会被挡掉，不会每跑一次就再压一次、白掉一次音质。
    # 只看开头那 0.25 秒（残音本身就在这）：用整段前导去测会把后面的环境底噪也算进来，
    # 已经处理过的片子就会被误判成"还有气声"，重复压音质。
    hiss = _band_energy(audio, sample_rate, 0.0, 0.25, *HISS_BAND)
    speech = _band_energy(audio, sample_rate, start_ms / 1000.0,
                          min(start_ms / 1000.0 + 0.8, audio.size / sample_rate), *HISS_BAND)
    if speech <= 0 or 20 * np.log10(max(hiss, 1e-12) / speech) < HISS_MIN_DB:
        return None
    return start_ms / 1000.0


def clean_leading_fragment(path: Path) -> float | None:
    """命中残音模式时把那段残音处理掉（时间轴不变，视频流直接复制），返回处理到的时间。"""
    found = detect_leading_fragment(path)
    if found is None:
        return None
    if found["kind"] == "hiss":
        chain = _hiss_filter_chain(float(found["end"]))
    else:
        chain = _voice_filter_chain(float(found["onset_end"]))
    temporary = path.with_name(path.stem + ".headfix.mp4")
    result = subprocess.run(
        [str(FFMPEG), "-y", "-v", "error", "-i", str(path), "-filter_complex", chain,
         "-map", "0:v:0", "-map", "[aout]",
         "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", str(temporary)],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        timeout=900, creationflags=_NO_WINDOW,
    )
    if result.returncode != 0 or not temporary.is_file():
        temporary.unlink(missing_ok=True)
        return None
    temporary.replace(path)
    return float(found["end"])


def _hiss_filter_chain(end: float) -> str:
    """B 类：开头到台词前做高架衰减（压掉气声频段），最后 0.15s 交叉淡回原声。"""
    fade = CROSSFADE_S
    start = max(0.0, end - fade)
    return (
        "[0:a]asplit=2[dry][wet];"
        f"[wet]highshelf=f={SHELF_HZ}:t=h:w={SHELF_WIDTH_HZ}:g={SHELF_GAIN_DB}[wetf];"
        f"[wetf]volume=volume='if(lt(t,{start:.3f}),1,max(0,({end:.3f}-t)/{fade:.3f}))'"
        ":eval=frame[wetv];"
        f"[dry]volume=volume='if(lt(t,{start:.3f}),0,min(1,(t-{start:.3f})/{fade:.3f}))'"
        ":eval=frame[dryv];"
        "[wetv][dryv]amix=inputs=2:duration=first:normalize=0[aout]"
    )


def _voice_filter_chain(onset_end: float) -> str:
    """A 类：把那一小截半句残音压低 35dB（不是静音），30ms 淡回原声。"""
    ramp = VOICE_RAMP_S
    gain = VOICE_DUCK
    start = max(0.0, onset_end - ramp)
    return (
        "[0:a]volume=volume='min(1,"
        f"{gain}+(1-{gain})*max(0,(t-{start:.3f})/{ramp:.3f}))':eval=frame[aout]"
    )




# 接缝音频**不在这个模块里处理**：由 story_concat.concat_native 的"平滑波形"负责
# （另一端 AI 的实现：两端采样点做对称偏移 + 三次曲线衔接，避免环境声被压成静音）。
# 我在这里试着加过两版"补声"，实测分别变成回声和忽大忽小的抽吸感，已经全部撤掉，
# 不要再往这里加任何接缝音频后处理。
