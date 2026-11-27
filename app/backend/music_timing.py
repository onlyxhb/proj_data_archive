"""Exact user-selected vocal boundary; intro clips are integer 4–8 seconds."""
import math
from typing import Any
from .audio import plan_local

def intro_lengths(start_second):
    if start_second in (None, ""):
        return []
    value = float(start_second)
    if not math.isfinite(value) or not value.is_integer() or value < 1:
        raise ValueError("开唱秒数必须是大于等于1的整数")
    total = int(value) - 1
    if not total:
        return []
    if total < 4:
        raise ValueError("前奏不足4秒，无法拆成4–8秒镜头；请选择自动或第5秒及以后开唱")
    count = math.ceil(total / 8)
    q, r = divmod(total, count)
    return [q + (i < r) for i in range(count)]

def auto_intro_lengths(onset, duration=None):
    """音频分析检测到的人声起点：把 [0, onset] 切成 4–8 秒的前奏镜头。

    检测值不是用户输入，不能因为"前奏太短/歌曲太短"就让整次拆镜失败，
    所以这里只返回能安全切分的长度列表，切不出来时退回整首按停顿拆镜。
    """
    if onset in (None, ""):
        return []
    try:
        value = float(onset)
    except (TypeError, ValueError):
        return []
    if not math.isfinite(value) or value < 4:
        return []
    total = value
    if duration is not None:
        # 起唱后至少保留 4 秒，避免把整首歌都当成前奏。
        total = min(total, float(duration) - 4)
    if total < 4:
        return []
    count = math.ceil(total / 8)
    edges = [total * i / count for i in range(count + 1)]
    return [round(edges[i + 1] - edges[i], 3) for i in range(count)]


def music_base(script, duration, pauses, start_second, detected_onset=None):
    lengths = intro_lengths(start_second)
    if not lengths and start_second in (None, ""):
        # 没填起唱时间时，用 Demucs 分离出的人声起点自动拆前奏，
        # 让前奏镜头真正拿到 mv_instrumental（第三步摘掉音频、全程闭口）。
        lengths = auto_intro_lengths(detected_onset, duration)
    boundary = round(sum(lengths), 3)
    if boundary and duration - boundary < 4:
        raise ValueError("开唱后至少需要保留4秒音频")
    singing = plan_local(script, duration - boundary, [p-boundary for p in pauses if p>boundary], target_seconds=6)
    intro = []
    cursor = 0
    for length in lengths:
        shot = plan_local("纯音乐前奏，角色闭口欣赏音乐", length, [], target_seconds=8)[0]
        shot.update(start=cursor, end=cursor+length, duration=length, mv_instrumental=True)
        intro.append(shot)
        cursor += length
    for shot in singing:
        shot.update(start=round(shot["start"]+boundary,3),end=round(shot["end"]+boundary,3),mv_instrumental=False)
    result = intro + singing
    for i,shot in enumerate(result,1):shot["index"]=i
    return result


def _piece_edges(start: float, end: float, count: int) -> list[float]:
    return [round(start + (end - start) * index / count, 3) for index in range(count + 1)]


def _tidy_marks(values: list[float], start: float, end: float, tol: float = 0.02) -> list[float]:
    """去掉取整造成的近似重复分界点，并把时间轴两端吸附到真实起止。

    再计时是逐段累加取整的，最后一段的末尾可能和音频分析给出的区间端点差几毫秒；
    不去掉就会切出一个 0.00 秒的空镜头。
    """
    marks: list[float] = []
    for value in values:
        if value <= start + tol:
            value = start
        elif value >= end - tol:
            value = end
        if marks and value - marks[-1] <= tol:
            continue
        marks.append(value)
    if not marks or marks[0] != start:
        marks.insert(0, start)
    if marks[-1] != end:
        marks.append(end)
    return marks


def _drop_short_marks(marks: list[float], fixed: set[float], min_shot: float) -> list[float]:
    """把短于 min_shot 的片段并进相邻片段；fixed 里的分界点（纯音乐区间端点）不动。"""
    guard = 0
    index = 0
    while index < len(marks) - 1 and guard < 500:
        guard += 1
        if marks[index + 1] - marks[index] >= min_shot - 1e-9:
            index += 1
            continue
        left_ok = index > 0 and marks[index] not in fixed
        right_ok = index + 1 < len(marks) - 1 and marks[index + 1] not in fixed
        if left_ok and right_ok:
            # 并进较短的一侧，避免某一边越滚越长。
            left_ok = (marks[index] - marks[index - 1]) <= (marks[index + 2] - marks[index + 1])
            right_ok = not left_ok
        if left_ok:
            marks.pop(index)
            index = max(0, index - 1)
        elif right_ok:
            marks.pop(index + 1)
        else:
            # 两侧都是固定分界点：保留这个短片段，不去破坏间奏边界。
            index += 1
    return marks


def align_instrumental_gaps(
    shots: list[dict[str, Any]],
    gaps: list[list[float]] | None,
    min_gap: float = 4.0,
    min_shot: float = 2.5,
    max_gap_piece: float = 8.0,
    min_video_shot: float = 4.0,
) -> list[dict[str, Any]]:
    """把长纯音乐区间（间奏/尾奏）吸附成独立镜头。

    为什么需要这一步：第三步只有在"本镜几乎整段没有人声"时才会摘掉音频、全程闭口。
    如果间奏正好被两个跟唱镜头劈开，两个镜头各带一点人声，就都不会被判成闭口，
    间奏那几秒仍然会跟着音乐动嘴。这里把 ≥ min_gap 的纯音乐区间对齐成独立镜头
    （超过 max_gap_piece 再均分），过短的碎片并进相邻的非纯音乐镜头里。

    开头的前奏不在这里处理（由起唱时间 / 自动识别的人声起点负责）。
    """
    if not shots or not gaps:
        return shots
    ordered = sorted(shots, key=lambda item: float(item.get("start") or 0.0))
    start = float(ordered[0].get("start") or 0.0)
    end = float(ordered[-1].get("end") or 0.0)
    windows: list[tuple[float, float]] = []
    for raw in gaps:
        try:
            window_start, window_end = float(raw[0]), float(raw[1])
        except (TypeError, ValueError, IndexError):
            continue
        window_start = max(start, min(end, window_start))
        window_end = max(start, min(end, window_end))
        if window_end - window_start < min_gap:
            continue
        if window_start <= start + 0.05:
            continue
        windows.append((window_start, window_end))
    # 两段纯音乐之间若只隔一个很短的"人声碎片"（Demucs 在换气/混响尾巴处常报出 1–2 秒的
    # 假人声），就把这个碎片并进纯音乐：否则会切出一个比 H3 最短 4 秒还短、几乎没法生成的
    # 小镜头（实测会出现 0.7 秒的镜头）。间隔 ≥ min_shot 才认为是一段真正的演唱。
    merged: list[tuple[float, float]] = []
    for window_start, window_end in sorted(windows):
        if merged and window_start - merged[-1][1] < min_shot:
            merged[-1] = (merged[-1][0], max(merged[-1][1], window_end))
        else:
            merged.append((window_start, window_end))
    windows = merged
    pins: set[float] = set()
    for window_start, window_end in windows:
        count = max(1, math.ceil((window_end - window_start) / max_gap_piece))
        pins.update(_piece_edges(window_start, window_end, count))
    if not pins:
        return shots
    marks = sorted({round(start, 3), round(end, 3)} | {round(float(shot["start"]), 3) for shot in ordered})
    for window_start, window_end in windows:
        marks = [value for value in marks if not (window_start + 0.05 < value < window_end - 0.05)]
    marks = sorted(set(marks) | pins)
    fixed = set(pins) | {round(start, 3), round(end, 3)}
    marks = _tidy_marks(marks, start, end)
    # H3 单个镜头最短 4 秒：比 4 秒还短的碎片照样要并进相邻镜头，否则要"生成 4 秒再裁掉"，
    # 既浪费算力、剪出来也别扭（对齐间奏会从原来的长镜头里切出这种 1–3 秒的边角）。
    marks = _drop_short_marks(marks, fixed, min_video_shot)

    pieces: list[dict[str, Any]] = []
    for index in range(len(marks) - 1):
        begin, finish = marks[index], marks[index + 1]
        # 取"重叠最多"的原镜头做父本（新片段可能横跨两个原镜头）。
        parent = max(
            ordered,
            key=lambda shot: min(finish, float(shot["end"])) - max(begin, float(shot["start"])),
        )
        contained = (
            float(parent["start"]) - 1e-6 <= begin
            and finish <= float(parent["end"]) + 1e-6
        )
        piece = dict(parent)
        piece["start"] = begin
        piece["end"] = finish
        piece["duration"] = round(finish - begin, 3)
        # 只有"整段落在纯音乐区间里"，或"整段继承自一个闭口镜头"才标闭口；
        # 横跨两个原镜头的碎片一律按跟唱处理，绝不误判成闭口。
        in_gap = any(
            window_start - 1e-6 <= begin and finish <= window_end + 1e-6
            for window_start, window_end in windows
        )
        piece["mv_instrumental"] = bool(in_gap or (contained and parent.get("mv_instrumental")))
        pieces.append(piece)
    for index, piece in enumerate(pieces, 1):
        piece["index"] = index
    return pieces
