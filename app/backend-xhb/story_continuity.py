"""Project-owned AV context and voice-reference semantics for longstory."""
from pathlib import Path
import re
from .story_prompt_validation import align_speech_marks


def repair_speech_prompt(prompt):
    """Reconcile speech constraints without editing literal dialogue or inventing it."""
    if not isinstance(prompt, str) or not prompt.strip():
        return prompt
    dialogues = []
    def protect(match):
        dialogues.append(match.group(0))
        return f'\x00DIALOGUE_{len(dialogues)-1}\x00'
    text = re.sub(r'<d>\s*\[[^\]\n]+\][\s\S]*?</d>', protect, prompt)
    # Regenerate our own rule when the user adds/removes dialogue later.
    text = re.sub(r'(?m)^(?:语音仅限 detailed_description 中(?:各角色的 <d> 台词|已标注的角色台词)，按原文逐字说出；'
                  r'台词开始前及结束后不额外说话，不复读参考音频，不添加口头禅、含糊碎语、旁白或画外音。'
                  r'|本段没有台词：角色不说话，不生成任何可辨识语句或含糊碎语；保留剧情需要的呼吸、动作声和环境声。)'
                  r'(?: 人群声仅为无词的欢呼或惊呼，不生成额外观众台词，不由主角代说。)?\n?', '', text)
    if dialogues:
        # Remove only global mute clauses, not individual silent characters.
        text = re.sub(r'(?:全程|本段)(?:无任何语音|无语音|无对白)[：:]?'
                      r'(?:[，,、\s]*(?:无对白|无旁白|无画外音))*[，,。；;]?', '', text)
        rule = ('语音仅限 detailed_description 中已标注的角色台词，按原文逐字说出；'
                '台词开始前及结束后不额外说话，不复读参考音频，不添加口头禅、含糊碎语、旁白或画外音。')
        # Existing S identifiers remain supported; Chinese names are inferred
        # only from explicit subject definitions and the clause introducing d.
        subjects = re.findall(r'(?m)^<Subject\s+\d+>\s*[:：]\s*([^，,。\n(（]+)', text)
        speakers = set(re.findall(r'\((S\d+)\)[^\n]{0,12}says', text))
        def mark(match):
            line = match.group(0)
            names = [name.strip() for name in subjects if re.search(r'[:：]\s*'+re.escape(name)+r'[，,。]', line)]
            explicit = any(f'({speaker})' in line for speaker in speakers)
            for name in names:
                explicit |= bool(re.search(re.escape(name)+r'[^。！？\n]{0,50}(?:说|说道|says)\s*[:：]\s*\x00DIALOGUE_', text))
            return line.replace('本段不开口说话', '本段开口说话') if explicit else line
        text = re.sub(r'(?m)^<Subject\s+\d+>\s*[:：][^\n]*', mark, text)
    else:
        text = text.replace('本段开口说话', '本段不开口说话')
        # H3 会把 detailed_description 里的“压低声音吩咐/小声问”等
        # 语言行为当成实际台词，即使整段没有 <d>。无台词段只保留可见动作。
        speech_cue = (
            r'(?:压低声音|压低声|低声|轻声|小声|沉声|厉声|高声|大声|温声|柔声|冷声|怒声)'
            r'(?:地)?(?:说道|说|问道|问|喊道|喊|吩咐|命令|回答|答道|回应|开口)'
        )
        text = re.sub(speech_cue, '用手势示意', text)
        text = re.sub(
            r'(?:压低声音|压低声|低声道?|轻声道?|小声道?|沉声道?|厉声道?|高声|大声)(?:地)?',
            '',
            text,
        )
        text = re.sub(r'(?<!不)(?<!没)(?<!未)吩咐', '示意', text)
        rule = '本段没有台词：角色不说话，不生成任何可辨识语句或含糊碎语；保留剧情需要的呼吸、动作声和环境声。'
    if re.search(r'(?m)^\[Shot\s+1\]', text) and not re.search(r'(?m)^detailed_description\s*:', text):
        text = re.sub(r'(?m)^(\[Shot\s+1\])', r'detailed_description:\n\1', text, count=1)
    if (re.search(r'(?m)^\s*\[Shot\s+\d+\]', text)
            and not re.search(r'(?m)^\s*\[Shot\s+1\]', text)):
        text = re.sub(
            r'(?m)^(detailed_description\s*:\s*\n?)',
            r'\1[Shot 1]\n',
            text,
            count=1,
        )
    if '观众' in text and '人群声仅为无词的欢呼或惊呼' not in text:
        rule += ' 人群声仅为无词的欢呼或惊呼，不生成额外观众台词，不由主角代说。'
    if rule not in text:
        if re.search(r'(?m)^overall_soundscape\s*:', text):
            text = re.sub(r'(?m)^(overall_soundscape\s*:)', lambda m: m[0]+'\n'+rule, text, count=1)
        elif re.search(r'(?m)^non_diegetic_music\s*:', text):
            text = re.sub(r'(?m)^(non_diegetic_music\s*:)', lambda m: 'overall_soundscape:\n'+rule+'\n\n'+m[0], text, count=1)
        else:
            text += '\noverall_soundscape:\n'+rule
    for index, dialogue in enumerate(dialogues):
        text = text.replace(f'\x00DIALOGUE_{index}\x00', dialogue)
    return align_speech_marks(text)


def planning_time_rules(project):
    seconds = float(project.get('segment_seconds') or 8)
    return (f'【时间与台词优先级】以本次指定的段数和每段 {seconds:g} 秒为准。'
            '故事原文的【0—4秒】等累计时间标注仅表示原有事件顺序和节奏参考，'
            '不是新生成段落的起止时间；按当前段数重新安排动作，禁止据此改变段数或每段秒数。'
            '各生成段从本段0秒开始计时，不把全片累计时间写进单段提示词。'
            '逐字保留原文明确指定的台词与说话角色，每句只安排一次，完整放在同一段；'
            '不得因时长增加而编造台词、碎语或复读，剩余时间安排动作、反应和环境声。'
            '只描述说话但未给出原句的行为，不自行补写具体台词。\n')


def context_slot(project_id, index):
    if not re.fullmatch(r'[a-zA-Z0-9_-]+', str(project_id)) or int(index) < 1:
        raise ValueError('Invalid longstory context identity')
    return f'h3_context/longstory/{project_id}/clip_{int(index):05d}.safetensors'


def require_previous_context(project, index, output_dir):
    """第 N 段（N≥2）要有"上一段那份接龙缓存"才能真正接得上。

    用户实测的反例（打拳那个项目）：第 1 段的视频明明还在，点第 2 段「重跑本段」却被拦下来报
    "缺少与当前视频匹配的接龙缓存"。原因是以前要求上一段必须是 done —— 而"改过提示词"或
    "上次生成被中断"都会把它退回 pending，缓存其实一点没坏。

    所以这里只认**缓存本身**：路径记录对得上 + 文件在 + mtime 一致，就说明接力真的可用。
    这三样缺了才是真拦，并说清怎么重建（从那段点「重跑本段及后续」）。
    """
    ordered = sorted(project.get("segments") or [], key=lambda item: int(item.get("index") or 0))
    position = next((position for position, item in enumerate(ordered)
                     if int(item.get("index") or 0) == int(index)), -1)
    if position <= 0:
        return
    previous = ordered[position - 1]
    previous_index = int(previous.get("index") or index - 1)
    previous_context_index = int(previous.get("context_index") or previous_index)
    expected = context_slot(project['id'], previous_context_index)
    path = Path(output_dir) / expected
    try:
        unchanged = path.is_file() and previous.get('context_mtime_ns') == path.stat().st_mtime_ns
    except OSError:
        unchanged = False
    if previous.get('context_path') == expected and unchanged:
        return
    has_video = bool(str(previous.get('video_path') or '')) and Path(str(previous.get('video_path'))).is_file()
    if has_video:
        raise RuntimeError(f'第 {previous_index} 段的接龙缓存和当前视频对不上了（缓存被清理过，或换过项目），'
                           f'没法从它接着往下生成。点第 {previous_index} 段的「重跑本段及后续」重跑一遍就会重建缓存；'
                           '已有成片仍可播放和重新合成。')
    raise RuntimeError(f'第 {previous_index} 段还没有可用的成片，没法从它接着生成。'
                       '请先跑完上一段，或从第 1 段点「重跑本段及后续」。')


def voice_reference_prompt(prompt, has_voices):
    if not has_voices:
        return prompt
    # Protect dialogue verbatim, even if the character says a reserved token.
    pieces = re.split(r'(<d>\s*\[[^\]\n]+\].*?</d>)', prompt, flags=re.S)
    for i in range(0, len(pieces), 2):
        text = pieces[i]
        text = re.sub(r'\baudio reuse\b', 'audio reference', text, flags=re.I)
        text = re.sub(r'(?m)^(\s*<Audio\s+\d+>\s*[:：])\s*(?:fully_copy|partially_copy)\b[^\n]*',
                      r'\1 reference - 仅参考对应角色的音色与说话方式；根据本段台词生成新语音，不复制原录音内容。', text)
        text = re.sub(r'Any music already contained in[^\n]*reused source signal\.[^\n]*',
                      'N/A', text, flags=re.I)
        text = text.replace('环境声随完整供应信号保留，不额外增加对白或音效。',
                            '环境声按本段场景生成并自然承接上段，不复读参考录音中的台词。')
        pieces[i] = text
    return ''.join(pieces)
