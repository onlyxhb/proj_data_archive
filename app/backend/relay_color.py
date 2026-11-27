"""Conservative fixed-background color stabilization for fixed-camera relays.

Always measure original pixels against clip one; never feed corrected video
back to H3. Moving subjects and scene changes must not drive exposure.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import cv2
import numpy as np


def _color_space(path, ffmpeg):
    probe = Path(ffmpeg).with_name('ffprobe.exe' if str(ffmpeg).endswith('.exe') else 'ffprobe')
    result = subprocess.run([str(probe), '-v', 'error', '-select_streams', 'v:0',
        '-show_entries', 'stream=color_space,color_range', '-of', 'json', str(path)],
        capture_output=True, check=True, timeout=30,
        creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    stream = json.loads(result.stdout)['streams'][0]
    matrix = stream.get('color_space', 'smpte170m')
    if matrix not in {'bt709', 'smpte170m', 'bt470bg', 'bt2020nc'}:
        raise ValueError(f'不支持的接龙色彩空间：{matrix}')
    value_range = 'full' if stream.get('color_range') == 'pc' else 'limited'
    decode = f'zscale=matrixin={matrix}:rangein={value_range}:matrix=gbr:range=full,format=gbrp'
    return matrix, value_range, decode


def fit_background(reference, frame, mask, *, story=False):
    x = frame[mask].astype(np.float64)
    y = reference[mask].astype(np.float64)
    identity = (np.ones(3), np.zeros(3))
    if len(x) < 300:
        return identity
    # Ignore pixels whose structure changed (person, product, moving fabric).
    delta = y - x
    # A median alone follows the foreground once it covers over half of the
    # mask. Find the strongest coherent color-shift cluster instead.
    bins, counts = np.unique(np.floor(delta / 8), axis=0, return_counts=True)
    candidates = [np.median(delta, axis=0)]
    candidates.extend((bins[np.argsort(counts)[-8:]] + .5)*8)
    center = max(candidates, key=lambda value: np.count_nonzero(np.max(np.abs(delta-value), axis=1) < 12))
    residual = np.max(np.abs(delta - center), axis=1)
    keep = residual < 12
    # Presenter close-ups can occlude most of the side strips. A coherent
    # minority is still useful; unrelated scenes have very few such matches.
    if keep.mean() < .30 or keep.sum() < 300:
        return identity
    x, y = x[keep], y[keep]
    gains, offsets = [], []
    for channel in range(3):
        a, b = np.linalg.lstsq(np.column_stack((x[:, channel], np.ones(len(x)))), y[:, channel], rcond=None)[0]
        endpoints = np.quantile(x[:, channel], [.05, .95])
        # Intercept is the extrapolated change at black, not the correction
        # applied to visible background. Judge the supported intensity range.
        fitted_change = max(abs((a - 1)*endpoints + b))
        low, high = (.65, 1.35) if story else (.85, 1.15)
        if np.std(x[:, channel]) < 15 or not (low < a < high and fitted_change < (45 if story else 30)):
            return identity
        a = float(np.clip(a, .75 if story else .92, 1.25 if story else 1.08))
        # Preserve the fitted midpoint when limiting slope. Independently
        # clipping the intercept used to leave darker clips under-corrected.
        b = float(np.median(y[:, channel] - a*x[:, channel]))
        endpoints = np.quantile(x[:, channel], [.05, .95])
        maximum_change = max(abs((a - 1)*endpoints + b))
        amount = min(1., (28. if story else 18.) / max(maximum_change, 1e-6))
        gains.append(1 + (a - 1)*amount)
        offsets.append(b*amount)
    return np.array(gains), np.array(offsets)


def _samples(path, ffmpeg=None, *, dense_edges=False):
    if ffmpeg is None:
        from .config import FFMPEG
        ffmpeg = str(FFMPEG)
    cap = cv2.VideoCapture(str(path))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if fps <= 0 or count < 1:
            raise ValueError(f"无法读取接龙视频：{path}")
        indices = sorted(set([0, count - 1, *range(0, count, max(1, round(fps / 2)))]))
        if dense_edges:
            edge = min(count, max(1, round(fps)))
            indices = sorted(set(indices) | set(range(edge)) | set(range(count-edge, count)))
        select = '+'.join(f'eq(n,{index})' for index in indices)
        _, _, decode = _color_space(path, ffmpeg)
        result = subprocess.run([str(ffmpeg), '-v', 'error', '-i', str(path),
            '-vf', f"select='{select}',{decode},scale=192:192:flags=area", '-fps_mode', 'passthrough',
            '-f', 'rawvideo', '-pix_fmt', 'bgr24', 'pipe:1'], capture_output=True, timeout=120,
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        if result.returncode or len(result.stdout) != len(indices)*192*192*3:
            raise RuntimeError(f"接龙色彩采样失败：{path}")
        return indices, np.frombuffer(result.stdout, np.uint8).reshape(-1,192,192,3), fps
    finally:
        cap.release()


def relay_fits(reference, frames, indices, fps, mask, previous_tail):
    fits = [fit_background(reference, frame, mask) for frame in frames]
    gains = np.array([v[0] for v in fits])
    offsets = np.array([v[1] for v in fits])
    # Smooth the interior only. Smoothing a compensating offset at an edge
    # would reintroduce the very exposure flash it is meant to cancel.
    edges = (np.asarray(indices) <= fps) | (np.asarray(indices) >= indices[-1]-fps)
    for values in (gains, offsets):
        raw = values.copy()
        padded = np.pad(values, ((1, 1), (0, 0)), mode='edge')
        values[:] = (padded[:-2] + 2*padded[1:-1] + padded[2:]) / 4
        values[edges] = raw[edges]
    for position, index in enumerate(indices):
        if index >= fps:
            break
        local_gain, local_offset = fit_background(previous_tail, frames[position], mask)
        t = index / fps
        weight = 1 - t*t*(3 - 2*t)
        gains[position] = weight*local_gain + (1-weight)*gains[position]
        offsets[position] = weight*local_offset + (1-weight)*offsets[position]
    return gains, offsets


def fit_story_seam(reference, frame):
    """Match only geometrically verified scene content; reject cuts/occlusions."""
    identity = (np.ones(3), np.zeros(3))
    current = cv2.cvtColor(frame.astype(np.uint8), cv2.COLOR_BGR2GRAY)
    previous = cv2.cvtColor(reference.astype(np.uint8), cv2.COLOR_BGR2GRAY)
    points = cv2.goodFeaturesToTrack(current, 600, .01, 4)
    if points is None or len(points) < 20:
        return identity, False
    tracked, status, _ = cv2.calcOpticalFlowPyrLK(current, previous, points, None)
    returned, back_status, _ = cv2.calcOpticalFlowPyrLK(previous, current, tracked, None)
    keep = (status[:, 0] > 0) & (back_status[:, 0] > 0)
    keep &= np.linalg.norm(returned - points, axis=2)[:, 0] < 1
    if keep.sum() < 20:
        return identity, False
    transform, inliers = cv2.estimateAffinePartial2D(
        points[keep], tracked[keep], method=cv2.RANSAC, ransacReprojThreshold=1.5)
    if transform is None or inliers.sum() < max(20, len(points)*.12):
        return identity, False
    selected = points[keep][inliers[:, 0].astype(bool), 0]
    if np.prod(np.ptp(selected, axis=0)) < current.size*.2:
        return identity, False
    height, width = current.shape
    warped = cv2.warpAffine(reference.astype(np.float32), transform, (width, height),
                           flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    valid = cv2.warpAffine(np.ones(current.shape, np.uint8), transform, (width, height),
                          flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP).astype(bool)
    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    valid &= np.abs(cv2.Laplacian(current, cv2.CV_32F) - cv2.Laplacian(gray, cv2.CV_32F)) < 8
    valid &= (frame.min(axis=2) > 15) & (frame.max(axis=2) < 240)
    support = np.zeros(current.shape, dtype=np.uint8)
    for x, y in selected:
        cv2.circle(support, (round(float(x)), round(float(y))), 6, 1, -1)
    valid &= support.astype(bool)
    gain, offset = fit_background(warped, frame, valid, story=True)
    if np.allclose(gain, 1) and np.allclose(offset, 0) and valid.sum() >= 600:
        # Dark action scenes may not have enough intensity range for a slope.
        # Use only a coherent additive shift, with a tighter amplitude limit.
        delta = warped[valid] - frame[valid].astype(float)
        center = np.median(delta, axis=0)
        coherent = np.max(np.abs(delta-center), axis=1) < 6
        if coherent.mean() >= .4 and np.max(np.abs(center)) < 18:
            offset = np.median(delta[coherent], axis=0)
    return (gain, offset), True


def story_seam_fits(previous_tail, frames, indices, fps):
    # Local one-second repair, never pull a new scene toward clip one's lighting.
    gains = np.ones((len(indices), 3))
    offsets = np.zeros((len(indices), 3))
    matched = 0
    for position, index in enumerate(indices):
        if index >= fps:
            break
        (gain, offset), reliable = fit_story_seam(previous_tail, frames[position])
        if not reliable:
            # Lost tracking is not evidence of an exposure change. Retire the
            # last correction smoothly instead of switching it off in one frame.
            if position:
                for following in range(position, len(indices)):
                    distance = indices[following] - indices[position-1]
                    t = min(1., distance / max(1., fps*.25))
                    weight = 1 - t*t*(3-2*t)
                    gains[following] = 1 + (gains[position-1]-1)*weight
                    offsets[following] = offsets[position-1]*weight
                    if t == 1:
                        break
            break  # A cut ends this seam's scope; later shots are independent.
        t = index / fps
        weight = 1 - t*t*(3 - 2*t)
        gains[position] = 1 + (gain - 1)*weight
        offsets[position] = offset*weight
        matched += 1
    if matched == 0 and len(frames) >= 7 and list(indices[:7]) == list(range(7)):
        # A real scene cut can prevent cross-clip matching while its first
        # frame still contains a decoder flash. Verify against THIS shot.
        reference = np.median(frames[3:7], axis=0).astype(np.uint8)
        checks = [fit_story_seam(reference, frame) for frame in frames[:7]]
        stable = all(ok and np.max(np.abs(g*100+o-100)) < 2
                     for (g, o), ok in checks[3:7])
        if stable:
            for position in range(3):
                (g, o), ok = checks[position]
                change = np.max(np.abs(g*100+o-100))
                if ok and change > 2:
                    gains[position], offsets[position] = g, o
    return gains, offsets, matched


def stabilize_relay(paths, directory: Path, ffmpeg: str, *, strategy="presenter"):
    directory.mkdir(parents=True, exist_ok=True)
    _, first, _ = _samples(paths[0], ffmpeg)
    reference = np.median(first, axis=0)
    # Background at the sides only; low temporal variation excludes gestures.
    border = np.zeros((192, 192), dtype=bool)
    border[:, :38] = True
    border[:, -38:] = True
    mask = border & (np.max(np.std(first.astype(float), axis=0), axis=2) < 4)
    mask &= (reference.min(axis=2) > 15) & (reference.max(axis=2) < 240)
    outputs, report = [paths[0]], []
    previous_tail = first[-1].astype(float)
    for number, path in enumerate(paths[1:], 2):
        indices, frames, fps = _samples(path, ffmpeg, dense_edges=True)
        matched = None
        if strategy == "story":
            gains, offsets, matched = story_seam_fits(previous_tail, frames, indices, fps)
        elif strategy == "presenter":
            gains, offsets = relay_fits(reference, frames, indices, fps, mask, previous_tail)
        else:
            raise ValueError(f"Unknown relay color strategy: {strategy}")
        previous_tail = np.clip(frames[-1].astype(float)*gains[-1] + offsets[-1], 0, 255)
        report.append({'source': str(path), 'frames': indices, 'gain_bgr': gains.tolist(),
                       'offset_bgr': offsets.tolist(), 'matched_head_frames': matched})
        if np.allclose(gains, 1) and np.allclose(offsets, 0):
            outputs.append(path)
            continue
        output = directory / f"segment_{number:03d}_stable.mp4"
        temporary = output.with_suffix('.tmp.mp4')
        cap = cv2.VideoCapture(str(path))
        width, height = int(cap.get(3)), int(cap.get(4))
        cap.release()
        log_path = directory / f"segment_{number:03d}_encode.log"
        matrix, value_range, decode = _color_space(path, ffmpeg)
        try:
            with log_path.open('wb') as log:
                decoder = subprocess.Popen([str(ffmpeg), '-v', 'error', '-i', str(path),
                    '-vf', decode, '-f', 'rawvideo', '-pix_fmt', 'bgr24', 'pipe:1'], stdout=subprocess.PIPE,
                    stderr=log, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
                proc = subprocess.Popen([str(ffmpeg), '-y', '-v', 'error', '-f', 'rawvideo',
                    '-pix_fmt', 'bgr24', '-s', f'{width}x{height}', '-r', str(fps),
                    '-i', 'pipe:0',
                    # 第二路输入是原始片段：只借它的音轨（-c:a copy 原样搬过来）。
                    # 电商那条链的片段本身没有声音（人声是最后单独贴的），所以以前 -an 没事；
                    # 但长篇剧情的每段是"人物自己说话"的原生 AV，-an 会把 2/3/4 段的声音全丢掉。
                    '-i', str(path),
                    '-map', '0:v:0', '-map', '1:a?', '-c:a', 'copy',
                    '-vf', f'format=gbrp,zscale=matrix={matrix}:range={value_range}:dither=error_diffusion,format=yuv420p',
                    '-colorspace', matrix, '-color_range', 'pc' if value_range == 'full' else 'tv',
                    '-c:v', 'libx264', '-preset', 'fast',
                    '-crf', '16', '-pix_fmt', 'yuv420p', str(temporary)],
                    stdin=subprocess.PIPE, stderr=log, stdout=subprocess.DEVNULL,
                    creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
                try:
                    index = 0
                    while True:
                        data = decoder.stdout.read(width*height*3)
                        if not data:
                            break
                        if len(data) != width*height*3:
                            raise RuntimeError(f"接龙视频帧不完整：{path}")
                        frame = np.frombuffer(data, np.uint8).reshape(height,width,3)
                        gain = np.array([np.interp(index, indices, gains[:, c]) for c in range(3)], dtype=np.float32)
                        offset = np.array([np.interp(index, indices, offsets[:, c]) for c in range(3)], dtype=np.float32)
                        corrected = np.clip(frame.astype(np.float32)*gain + offset, 0, 255).round().astype(np.uint8)
                        proc.stdin.write(corrected.tobytes())
                        index += 1
                    proc.stdin.close()
                    if proc.wait(timeout=120) or decoder.wait(timeout=120) or index != indices[-1] + 1:
                        raise RuntimeError(f"接龙稳色编码失败：{log_path}")
                finally:
                    if proc.poll() is None:
                        proc.kill()
                        proc.wait()
                    if decoder.poll() is None:
                        decoder.kill()
                        decoder.wait()
                    decoder.stdout.close()
            temporary.replace(output)
        finally:
            cap.release()
            temporary.unlink(missing_ok=True)
        outputs.append(output)
    (directory / 'color_report.json').write_text(json.dumps({'strategy': strategy, 'background_pixels': int(mask.sum()), 'segments': report}, indent=2), encoding='utf-8')
    return outputs
