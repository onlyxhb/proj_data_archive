"""Frame-clock concatenation with one continuous audio encode for native H3 AV."""
from fractions import Fraction
import json
from pathlib import Path
import subprocess


def concat_native(parts, output, ffmpeg, *, audio_contexts=None):
    from .story_audio_overlap import compose_audio
    probe = Path(ffmpeg).with_name('ffprobe.exe' if str(ffmpeg).endswith('.exe') else 'ffprobe')
    inputs, videos, filters, labels, timeline = [], [], [], [], []
    for index, part in enumerate(parts):
        result = subprocess.run([str(probe), '-v', 'error', '-show_streams', '-of', 'json', str(part)],
            capture_output=True, check=True, timeout=30,
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        streams = json.loads(result.stdout)['streams']
        video = next(s for s in streams if s['codec_type'] == 'video')
        fps = Fraction(video['r_frame_rate'])
        frames = int(video['nb_frames'])
        inputs += ['-i', str(part)]
        videos.append({'width': int(video['width']), 'height': int(video['height']),
                       'fps': fps, 'frames': frames})
        timeline.append({'source': str(part), 'frames': frames, 'fps': str(fps),
                         'duration': float(frames/fps), 'audio_samples_48000': round(frames/fps*48000),
                         'has_audio': any(s['codec_type'] == 'audio' for s in streams)})

    # Mixed output sizes can happen after changing the project resolution or
    # rerunning only some segments. Keep the highest-detail canvas, fit each
    # clip without stretching it, and pad the remainder instead of failing.
    target = max(videos, key=lambda item: item['width'] * item['height'])
    target_width = max(2, target['width'] // 2 * 2)
    target_height = max(2, target['height'] // 2 * 2)
    mixed_sizes = any(
        item['width'] != target_width or item['height'] != target_height
        for item in videos
    )
    for index, item in enumerate(videos):
        if mixed_sizes:
            video_filter = (
                f'[{index}:v]scale={target_width}:{target_height}:'
                'force_original_aspect_ratio=decrease:force_divisible_by=2,'
                f'pad={target_width}:{target_height}:(ow-iw)/2:(oh-ih)/2:color=black,'
                f'setsar=1,setpts=N/({item["fps"]}*TB)[v{index}]'
            )
        else:
            video_filter = f'[{index}:v]setpts=N/({item["fps"]}*TB),setsar=1[v{index}]'
        filters.append(video_filter)
        labels.append(f'[v{index}]')
    filters.append(''.join(labels) + f'concat=n={len(parts)}:v=1:a=0[v]')
    temporary = Path(output).with_suffix('.joining.mp4')
    audio_file = Path(output).with_suffix('.joining.f32')
    try:
        compose_audio(parts, timeline, audio_contexts, audio_file, ffmpeg)
        result = subprocess.run([str(ffmpeg), '-y', '-v', 'error', *inputs,
            '-f', 'f32le', '-ar', '48000', '-ac', '2', '-i', str(audio_file),
            '-filter_complex', ';'.join(filters), '-map', '[v]', '-map', f'{len(parts)}:a:0',
            '-fps_mode', 'passthrough', '-c:v', 'libx264', '-crf', '16', '-preset', 'fast',
            '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-b:a', '192k', '-movflags', '+faststart', str(temporary)],
            capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=3600,
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        if result.returncode:
            raise RuntimeError(f'长片音视频拼接失败：{result.stderr[-1000:]}')
        temporary.replace(output)
        Path(output).with_suffix('.timeline.json').write_text(json.dumps(timeline, indent=2), encoding='utf-8')
    finally:
        temporary.unlink(missing_ok=True)
        audio_file.unlink(missing_ok=True)
