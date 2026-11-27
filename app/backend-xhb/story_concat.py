"""Frame-clock concatenation with one continuous audio encode for native H3 AV."""
from fractions import Fraction
import json
from pathlib import Path
import subprocess


def concat_native(parts, output, ffmpeg, *, audio_contexts=None):
    from .story_audio_overlap import compose_audio
    probe = Path(ffmpeg).with_name('ffprobe.exe' if str(ffmpeg).endswith('.exe') else 'ffprobe')
    inputs, filters, labels, timeline = [], [], [], []
    for index, part in enumerate(parts):
        result = subprocess.run([str(probe), '-v', 'error', '-show_streams', '-of', 'json', str(part)],
            capture_output=True, check=True, timeout=30,
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        streams = json.loads(result.stdout)['streams']
        video = next(s for s in streams if s['codec_type'] == 'video')
        fps = Fraction(video['r_frame_rate'])
        frames = int(video['nb_frames'])
        inputs += ['-i', str(part)]
        filters.append(f'[{index}:v]setpts=N/({fps}*TB),setsar=1[v{index}]')
        labels.append(f'[v{index}]')
        timeline.append({'source': str(part), 'frames': frames, 'fps': str(fps),
                         'duration': float(frames/fps), 'audio_samples_48000': round(frames/fps*48000),
                         'has_audio': any(s['codec_type'] == 'audio' for s in streams)})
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
