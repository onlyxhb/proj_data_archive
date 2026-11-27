"""Validate one H3 document per segment before publishing a new plan."""
from collections import Counter
import re

FIELDS = ('subject_definitions', 'summary', 'retention_analysis',
          'detailed_description', 'overall_soundscape', 'non_diegetic_music')
# 字段名行：允许前面带 - * # 这类列表符号，也允许 **加粗** 包裹（模型偶尔这么写）。
# 以前只认"行首就是字段名"，于是 "- summary:"、"**summary**:" 会被当成"缺少字段"而误拦。
HEADER = re.compile(r'^\s*(?:[-*#]+\s*)?(?:\*\*)?('+'|'.join(FIELDS)+r')\s*(?:\*\*)?\s*[:：]\s*', re.M)
DIALOGUE = re.compile(r'<d>\s*\[[^\]\n]+\]\s*(.*?)\s*</d>', re.S)
SPEAK_VERBS = (
    '说道|说|问道|问|喊道|喊|高喊|大喊|齐喊|呐喊|喝道|齐呼|高呼|呼喊|惊呼|答道|回答|'
    '笑道|冷笑|低语|低声道|沉声道|厉声道|宣布|念道|唱道|喃喃|自语|骂道|吼道|'
    '补充道|解释道|开口说|开口'
)
# "必须逐字保留"的台词：说话动词后面直接跟引号 —— 用户说的就是这一条
#（"引号里不一定都是台词，只有 说道： 后面加引号才是"）。
SOURCE_LINE = re.compile(
    # 允许动词和引号之间夹几个字："喊了一声：“冲啊！”"、"低声问了一句：“你怕吗？”"。
    # 以前只允许紧跟冒号，这类写法会被漏掉（→ 台词不算"必须保留"，重复次数也数错）。
    r'(?:' + SPEAK_VERBS + r')[^“”\"\n]{0,4}[:：]?\s*[“\"]([^”\"\n]{1,60})[”\"]')
# 显式标记：写成「【台词】角色：内容」或「台词：内容」就一定算台词（不要求说话动词）。
# 这样用户如果要给别的 AI 一份固定剧本格式，可以用这个标记做到 100% 可靠识别。
EXPLICIT_LINE = re.compile(r'(?m)^\s*(?:【台词】|台词[:：])\s*(.{1,80}?)\s*$')
# "允许出现"的台词：故事里任何引号内容。模型把它们写进提示词不算错，但不强制。
ANY_QUOTE = re.compile(r'[“\"]([^”\"\n]{1,60})[”\"]')


def dialogue_key(value):
    """比对台词时用的"净文"：去掉空白和常见标点。

    AI 经常只改标点（逗号→破折号、句末少个句号），按字面比会把这种当成"漏了原文"误报。
    """
    return re.sub(r'[\s，。！？、…—～·,.!?;；:："“”\'‘’（）()【】《》\[\]]+', '', str(value or ''))


def source_dialogues(story):
    # Only explicit spoken quotations. Product titles and descriptive quotes
    # are not assumed to be dialogue; unquoted "宣布比赛结束" invents no words.
    return [dialogue_key(m.group(1)) for m in SOURCE_LINE.finditer(story)]


def source_dialogue_lines(story):
    """**必须逐字保留**的台词：说话动词（说道/喊道/齐呼…）后面跟的引号内容。

    用户明确要求按这条来：引号里不一定都是台词，只有"说道："后面加引号才算。
    所以这里保持严格（动词 + 引号），其它引号内容见 quoted_lines()：允许出现、但不强制。
    """
    lines: list[str] = []
    seen: set[str] = set()
    for match in SOURCE_LINE.finditer(str(story or '')):
        text = match.group(1).strip()
        key = dialogue_key(text)
        if not key or key in seen:
            continue
        seen.add(key)
        lines.append(text)
    for match in EXPLICIT_LINE.finditer(str(story or '')):
        text = match.group(1).strip()
        text = re.sub(r'^[^：:\n]{0,12}[:：]\s*', '', text)      # 去掉"角色："前缀
        text = text.strip('“”"\' ')
        key = dialogue_key(text)
        if not key or key in seen:
            continue
        seen.add(key)
        lines.append(text)
    return lines


def quoted_lines(story):
    """故事里出现的**所有引号内容**（含没有说话动词的写法，比如"令牌：“撤军！”"）。

    这些不进"必须保留"清单（可能只是标题、术语、引用），但模型把它们写进提示词不算错。
    """
    lines: list[str] = []
    seen: set[str] = set()
    for match in ANY_QUOTE.finditer(str(story or '')):
        text = match.group(1).strip()
        key = dialogue_key(text)
        if not key or key in seen:
            continue
        seen.add(key)
        lines.append(text)
    return lines


def dialogue_occurrence_counts(story) -> dict[str, int]:
    """每句台词在故事原文里**出现了几次**（按 dialogue_key 归一化）。

    2026-09-25：文案里本来就可以复读同一句（用户实测："丞相，后世真的没有忘记您。"
    在诸葛亮告别那两段各说一次），旧校验要求"一句只能归一段"，于是这种项目**永远拆不过**，
    重试多少次都一样。这里给出真实出现次数，让大纲允许把它分给同样多的段。

    三个 pattern 会互相重叠（一句"说道："X""同时命中 SOURCE_LINE 和 ANY_QUOTE），
    所以逐 pattern 计数后取**最大值**，既不重复计数也不漏计。
    """
    story = str(story or '')
    quoted = Counter(dialogue_key(match.group(1)) for match in ANY_QUOTE.finditer(story))
    spoken = Counter(dialogue_key(match.group(1)) for match in SOURCE_LINE.finditer(story))
    explicit: Counter = Counter()
    for match in EXPLICIT_LINE.finditer(story):
        text = re.sub(r'^[^：:\n]{0,12}[:：]\s*', '', match.group(1).strip()).strip('“”"\' ')
        key = dialogue_key(text)
        if key:
            explicit[key] += 1
    keys = set(quoted) | set(spoken) | set(explicit)
    return {key: max(quoted.get(key, 0), spoken.get(key, 0), explicit.get(key, 0))
            for key in keys if key}


def single_prompt(prompt):
    """Reorder unique fields; reject duplicates rather than guessing which wins."""
    text = str(prompt or '').strip()
    matches = list(HEADER.finditer(text))
    counts = Counter(m.group(1) for m in matches)
    repeated = [key for key, count in counts.items() if count > 1]
    if repeated:
        raise ValueError('一段中混入多套提示词，重复字段：'+', '.join(repeated))
    # Old prompts sometimes omit the heading immediately before Shot 1.
    if not counts['detailed_description'] and re.search(r'(?m)^\s*\[Shot\s+1\]', text):
        text = re.sub(r'(?m)^(\s*\[Shot\s+1\])', r'detailed_description:\n\1', text, count=1)
        return single_prompt(text)
    missing = [key for key in FIELDS if not counts[key]]
    if missing:
        raise ValueError('提示词缺少字段：'+', '.join(missing))
    sections = {m.group(1): text[m.end():matches[i+1].start() if i+1<len(matches) else len(text)].strip()
                for i, m in enumerate(matches)}
    # 模型有时用"第 1 至第 3 秒…"这类说法写完整段，却一个 [Shot N] 都不写。
    # 这种不用整段重写（重写还会再犯）：补一个 [Shot 1] 就是"一条连续镜头"的真实意思。
    if not re.search(r'\[Shot\s+\d+\]', sections['detailed_description']):
        sections['detailed_description'] = '[Shot 1] ' + sections['detailed_description']
    elif (not re.search(r'\[Shot\s+1\]', sections['detailed_description'])
          and re.search(r'(?m)^\s*\[Shot\s+\d+\]', sections['detailed_description'])):
        # 模型从 [Shot 2] 开始写时，前面那段实际就是第 1 镜。补回标记，
        # 避免 H3 把第一个无标记段落当成前文说明、从第二镜才开始正式执行。
        sections['detailed_description'] = (
            '[Shot 1]\n' + sections['detailed_description']
        )
    # 只要求"有镜头标记"就够：模型偶尔接着上一段继续编号（[Shot 5]、[Shot 6]…），
    # 那对生成没有任何影响，没必要求它必须从 [Shot 1] 开始（以前会因此整份重写）。
    for key, value in sections.items():
        if key != 'detailed_description' and DIALOGUE.search(value):
            raise ValueError('台词只能放在 detailed_description，不能放在 '+key)
    prefix = text[:matches[0].start()].strip()
    return (prefix+'\n\n' if prefix else '')+'\n\n'.join(key+':\n'+sections[key] for key in FIELDS)


def indexed_items(data, start, end):
    items = data.get('segments') if isinstance(data, dict) else data
    if not isinstance(items, list) or not all(isinstance(item, dict) for item in items):
        raise ValueError('segments 必须是分段对象列表')
    indices = [item.get('index') for item in items]
    if any(type(index) is not int for index in indices) or sorted(indices) != list(range(start, end+1)):
        raise ValueError(f'必须恰好返回第 {start}-{end} 段，编号不得缺失、重复或越界')
    return sorted(items, key=lambda item:item['index'])


def validate_dialogues(segments, story, *, complete=True):
    expected = Counter(source_dialogues(story))
    actual = Counter(dialogue_key(m.group(1)) for item in segments for m in DIALOGUE.finditer(item['prompt']))
    # 用户的故事通常只是一段"梗概"，AI 拆段时本来就要把对白写出来 —— 所以
    # **新增台词不算错**（以前这里把"故事里没有的台词"当错误，结果 5 次里有 4 次拆分失败）。
    # 真正要拦的是两种：同一句台词在拆出来的提示词里**重复出现**（多半是两套提示词串了），
    # 以及故事里写明的台词被**漏掉**。
    # 同一句台词重复出现要拦（多半是两套提示词串了），但**故事里本来就说两次的**不算错：
    # 比如"曹操喊：冲啊！士兵跟着喊：冲啊！"——写成两遍才对，以前会把这种整份拦掉。
    repeated = [line for line, count in actual.items()
                if count > max(1, int(expected.get(line, 0)))]
    # 故事里的台词要"照顾到"，但允许被拆开或稍作改动：只要某段里有一句把它包含进去
    # （或它包含了某句）就算没漏 —— 以前是严格逐字比对，AI 润色一下就误报。
    missing = Counter()
    if complete:
        for line, count in expected.items():
            if not any(line in got or got in line for got in actual):
                missing[line] = count
    if repeated or missing:
        errors = []
        if repeated: errors.append('台词重复出现：'+'；'.join(repeated))
        if missing: errors.append('遗漏原文台词：'+'；'.join(missing))
        raise ValueError('；'.join(errors))
    for item in segments:
        validate_speakers(item['prompt'], story)


def validate_speakers(prompt, story):
    definitions = re.search(r'subject_definitions\s*[:：](.*?)(?=\n\s*summary\s*[:：])', prompt, re.S)
    if not definitions:
        return
    aliases = {}
    for line in definitions[1].splitlines():
        subject = re.match(r'\s*(<Subject\s+\d+>)\s*(.*)', line)
        if not subject:
            continue
        name = re.match(r'[:：]\s*([^，,。\n（(]+)', subject[2]) or re.search(r'来自\s*<Picture\s+\d+>\s*的([^，,。\n（(]+)', subject[2])
        name = name or re.search(r'本段([^，,。\n（(]+)', subject[2])
        if name and name[1].strip() in story:
            human = name[1].strip()
            aliases[subject[1]] = human
            aliases[human] = human
            for sid in re.findall(r'\(S\d+\)', subject[2]): aliases[sid] = human
    def speaker(prefix):
        clause = re.split(r'[。！？\n]', prefix.rstrip())[-1]
        hits = [(m.start(), person) for alias, person in aliases.items()
                for m in re.finditer(re.escape(alias), clause)]
        comma = max(clause.rfind('，'), clause.rfind(','))
        direct = [hit for hit in hits if hit[0]>comma]
        return min(direct or hits)[1] if hits else None
    expected = {}
    for match in SOURCE_LINE.finditer(story):
        who = speaker(story[:match.start()])
        if who: expected.setdefault(dialogue_key(match[1]), set()).add(who)
    for match in DIALOGUE.finditer(prompt):
        who = speaker(prompt[:match.start()])
        allowed = expected.get(dialogue_key(match[1]))
        if who and allowed and who not in allowed:
            raise ValueError(f'台词说话人错误：{match[1]} 应由 {"/".join(sorted(allowed))} 说出，不能交给 {who}')


def validate_material_refs(prompt, refs):
    # 除了官方的 <Picture N> / <Audio N>，模型偶尔会写成中文"图1""音1"（抄模板里的示例）。
    # 这里两种写法都查：编号超出实际上传数量就拦下。
    # 前面的 (?<![一-龥]) 是为了避开"地图3""声音1"这类正常词。
    chinese_picture = re.compile(r'(?<![\u4e00-\u9fa5])图\s*(\d+)')
    chinese_audio = re.compile(r'(?<![\u4e00-\u9fa5])音\s*(\d+)')
    for kind, tag in [('images', 'Picture'), ('audios', 'Audio')]:
        entries = refs.get(kind, [])
        for number in re.findall(r'<'+tag+r'\s+(\d+)>', prompt):
            if not 1 <= int(number) <= len(entries):
                raise ValueError(f'引用了不存在的参考素材：<{tag} {number}>')
        chinese = chinese_picture if kind == 'images' else chinese_audio
        for number in chinese.findall(prompt):
            if not 1 <= int(number) <= len(entries):
                raise ValueError(f'引用了不存在的参考素材：{tag} {number}（本项目只上传了 {len(entries)} 个）')
        if kind == 'images':
            definitions = prompt.split('summary:', 1)[0]
            for index, entry in enumerate(entries, 1):
                if not re.search(r'场景|环境|布景', entry.get('label', '')):
                    continue
                lines = [line for line in definitions.splitlines() if f'<Picture {index}>' in line]
                # 只要这句里能看出"它被当成场景/背景来用"就不拦；
                # 以前只认 场景/环境/空间/布景，写成"作为背景参考"会被误判成"绑给人物"。
                if lines and any(not re.search(r'场景|环境|空间|布景|背景|场地|实景', line) for line in lines):
                    raise ValueError(f'<Picture {index}> 是场景参考，不能按角色顺序绑定给人物')


def align_speech_marks(text):
    """Resolve explicit speakers, including '<Subject 1> 来自 ... 的男主'."""
    headers = list(HEADER.finditer(text))
    definition = next((m for m in headers if m.group(1)=='subject_definitions'), None)
    if not definition:
        return text
    stop = next((m.start() for m in headers if m.start()>definition.start()), len(text))
    block = text[definition.end():stop]
    rows = list(re.finditer(r'(?m)^\s*(<Subject\s+\d+>)[^\n]*', block))
    aliases = {}
    for row in rows:
        line = row[0]; names = [row[1]]
        named = re.search(r'^\s*<Subject\s+\d+>\s*[:：]\s*([^，,。\n（(]+)', line)
        if named: names.append(named[1].strip())
        names += re.findall(r'\((S\d+)\)', line)
        names += re.findall(r'(?:来自\s*<Picture\s+\d+>\s*的)([^，,。\n（(]+)', line)
        names += re.findall(r'本段([^，,。\n（(]+)', line)
        aliases[row[1]] = names
    speakers = set(); unresolved = False
    for dialogue in DIALOGUE.finditer(text):
        before = text[:dialogue.start()].rstrip()
        # Last sentence/clause introducing this utterance, not earlier action.
        clause = re.split(r'[。！？\n]', before)[-1]
        hits = []
        for subject, names in aliases.items():
            for name in names:
                for hit in re.finditer(re.escape(name), clause):
                    if re.search(r'(?:说|道|问|喊|says|asks|speaks)[^。！？]*[:：]\s*$', clause[hit.end():]):
                        hits.append((hit.start(), subject))
        # Prefer a named subject after the last comma. Otherwise the leading
        # subject remains the speaker ("女主盯着男主，冷冷说道" is the woman).
        comma = max(clause.rfind('，'), clause.rfind(','))
        direct = [hit for hit in hits if hit[0] > comma]
        if hits: speakers.add(min(direct or hits)[1])
        else: unresolved = True
    def fix(row):
        line = row[0]; subject = re.search(r'<Subject\s+\d+>', line)[0]
        if subject in speakers:
            return line.replace('本段不开口说话', '本段开口说话')
        if not unresolved:
            return line.replace('本段开口说话', '本段不开口说话')
        return line
    block = re.sub(r'(?m)^\s*<Subject\s+\d+>[^\n]*', fix, block)
    text = text[:definition.end()]+block+text[stop:]
    # 说话标记必须和 Subject 编号一致。模型会写
    # "<Subject 2> (S1) says"，H3 会把声纹/人物归属拆成两套编号。
    return re.sub(
        r'(?m)^(\s*<Subject\s+(\d+)>)\s*\((S\d+)\)(?=[^\n]{0,24}says\s*:)',
        lambda match: f"{match.group(1)} (S{match.group(2)})",
        text,
    )
