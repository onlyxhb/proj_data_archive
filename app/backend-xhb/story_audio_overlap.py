"""Join native audio using the model's discarded, time-aligned context head."""
import subprocess
from pathlib import Path
import numpy as np


def decode_audio(path, ffmpeg):
    result = subprocess.run([str(ffmpeg), '-v', 'error', '-i', str(path), '-vn',
        '-ac', '2', '-ar', '48000', '-f', 'f32le', '-'], capture_output=True,
        check=True, timeout=180, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    return np.frombuffer(result.stdout, dtype='<f4').reshape(-1, 2).copy()


def mix_context_tail(previous, context):
    """Both buffers represent the SAME time before the seam; no timeline shift."""
    count = min(len(previous), len(context), 5760)  # 120ms, entirely before seam
    t = np.linspace(0, 1, count, dtype=np.float32)[:, None]
    weight = t*t*(3-2*t)
    return previous[-count:]*(1-weight) + context[-count:]*weight


def compose_audio(parts, timeline, contexts, destination, ffmpeg):
    with Path(destination).open('w+b') as stream:
        for index, (part, entry) in enumerate(zip(parts, timeline)):
            count = entry['audio_samples_48000']
            context = contexts[index] if contexts and index < len(contexts) else None
            head = None
            if context and not Path(context['path']).is_file():
                raise ValueError('长片重叠音频文件丢失，请恢复项目文件或重新生成该段')
            if context and Path(context['path']).is_file():
                full = decode_audio(context['path'], ffmpeg)
                cut = round(float(context['trim_seconds'])*48000)
                if cut < 1 or len(full) < cut+count-480:
                    raise ValueError('长片重叠音频与分段长度不匹配，请重新生成该段')
                head, audio = full[:cut], full[cut:cut+count]
                entry['audio_join'] = 'model_context_overlap_120ms'
            else:
                audio = decode_audio(part, ffmpeg) if entry['has_audio'] else np.zeros((count, 2), np.float32)
                audio = audio[:count]
                entry['audio_join'] = 'endpoint_only_no_context' if index else 'original'
            if len(audio) < count:
                audio = np.pad(audio, ((0, count-len(audio)), (0, 0)))
            if index:
                end = stream.tell()
                available = min(end//8, 5760 if head is not None else 144, len(audio))
                stream.seek(end-available*8)
                previous = np.frombuffer(stream.read(available*8), '<f4').reshape(-1, 2).copy()
                if head is not None:
                    previous = mix_context_tail(previous, head)
                else:
                    # Compatibility for legacy clips: repair only a click. Do
                    # not loop speech or pretend absent overlap was available.
                    delta = (audio[0]-previous[-1])/2
                    t = np.linspace(0, 1, available, dtype=np.float32)[:, None]
                    ramp = t*t*(3-2*t)
                    previous += delta*ramp
                    audio[:available] -= delta*(1-ramp)
                stream.seek(end-len(previous)*8)
                stream.write(np.clip(previous, -1, 1).astype('<f4').tobytes())
                stream.seek(end)
            stream.write(np.clip(audio, -1, 1).astype('<f4').tobytes())
