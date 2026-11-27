from __future__ import annotations

import re
from typing import Any


# ---------------------------------------------------------------- 文案语种判断
#
# 只按"文字体系"判断，不猜具体语种：拉丁字母（英/西/法/德…）统一算 latin，
# 因为在提示词里让模型"跟旁白用同一种语言"比本地硬猜更准。
_TEXT_LANGUAGE_NAMES = {
    "ja": "日文",
    "ko": "韩文",
    "ar": "阿拉伯文",
    "ru": "俄文",
    "latin": "拉丁字母语言（英文 / 西班牙文 / 法文 / 德文 等）",
}

_KANA_RANGE = ("\u3040", "\u30ff")            # 平假名 + 片假名
_HANGUL_RANGES = (("\u1100", "\u11ff"), ("\uac00", "\ud7af"))
_ARABIC_RANGE = ("\u0600", "\u06ff")
_CYRILLIC_RANGE = ("\u0400", "\u04ff")
_CJK_RANGE = ("\u4e00", "\u9fff")

# 分镜提示词里"画面文字"那一行（允许 markdown 粗体和中英文两套字段名）。
_SCREEN_TEXT_LINE = re.compile(
    r"^[ \t]*(?:\*\*)?(画面文字|screen\s*text)(?:\*\*)?[ \t]*[:：][^\n]*$",
    re.I | re.M,
)
# 中文 + 日文假名：非中文文案的画面文字里不该出现这些字符。
_CJK_AND_KANA = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")


def _count_range(text: str, start: str, end: str) -> int:
    return sum(1 for char in text if start <= char <= end)


def text_script_language(value: Any) -> str:
    """文案用的是哪种文字体系：zh（默认）/ ja / ko / ar / ru / latin。"""
    text = str(value or "")
    latin = sum(1 for char in text if char.isascii() and char.isalpha())
    if _count_range(text, *_KANA_RANGE):
        return "ja"
    if any(_count_range(text, *pair) for pair in _HANGUL_RANGES):
        return "ko"
    cjk = _count_range(text, *_CJK_RANGE)
    arabic = _count_range(text, *_ARABIC_RANGE)
    cyrillic = _count_range(text, *_CYRILLIC_RANGE)
    if arabic and arabic >= latin:
        return "ar"
    if cyrillic and cyrillic >= latin:
        return "ru"
    if latin >= 8 and latin > cjk * 2:
        return "latin"
    return "zh"


def screen_text_language_rule(script: Any) -> str:
    """文案不是中文时，追加一段"画面文字跟着旁白语言"的规则覆盖。

    中文文案返回空串 —— 调用方拼上去等于什么都没改，老提示词逐字节不变。
    """
    lang = text_script_language(script)
    if lang == "zh":
        return ""
    name = _TEXT_LANGUAGE_NAMES.get(lang, "与旁白相同的语言")
    return (
        "\n\n# 画面文字语言覆盖（本条文案不是中文）\n"
        f"本项目旁白文案使用的是{name}。分镜图里允许出现的那组少量可读文字，必须使用与旁白相同的语言，"
        "不得出现任何中文字符；数字照常。若不确定该语言的正确写法，就干脆不写任何文字，也不要写中文。\n"
    )


def screen_text_fallback(script: Any) -> str:
    """兜底模板里"画面文字"那一句；中文文案逐字保持原样。"""
    lang = text_script_language(script)
    if lang == "zh":
        return "画面文字：最多一组 2–6 字中文关键词或必要数字，不出现字幕。"
    name = _TEXT_LANGUAGE_NAMES.get(lang, "与旁白相同的语言")
    return (
        f"画面文字：最多一组 1–3 个与旁白同语言的短关键词（{name}）或必要数字，"
        "不得出现中文，不出现字幕。"
    )


def sanitize_screen_text(prompt: Any, script: Any) -> str:
    """本地保险：文案不是中文时，把"画面文字"那一行的中文清掉。

    - 中文文案：原样返回，一个字都不动。
    - 日文文案：整行没有假名（多半被写成了中文）就直接去掉文字内容 ——
      日文本身就用汉字，不能按字符删。
    - 其它语言：清掉中文字符，保留数字与拉丁/其它字母；清空了写"无画面文字"。
    """
    text = str(prompt or "")
    lang = text_script_language(script)
    if not text or lang == "zh":
        return text

    def fix(match: re.Match[str]) -> str:
        line = match.group(0)
        sep = "：" if "：" in line else (":" if ":" in line else "")
        head, body = line.split(sep, 1) if sep else ("", line)
        if lang == "ja" and re.search(r"[\u3040-\u30ff]", body):
            return line
        body = re.sub(r"[ \t]{2,}", " ", _CJK_AND_KANA.sub(" ", body))
        body = body.strip(" \t-—–、,，。;；:：")
        if not body:
            body = "无画面文字"
        return f"{head}{sep}{body}" if sep else body

    return _SCREEN_TEXT_LINE.sub(fix, text)


_MOJIBAKE_MARKERS = ("Ã", "Â", "â", "å", "æ", "ç", "è", "é", "ä", "ï", "ð", "�")


def looks_mojibake(value: str) -> bool:
    """Detect the common UTF-8-as-Latin-1 corruption seen in RH SSE output."""
    text = str(value or "")
    marker_count = sum(text.count(marker) for marker in _MOJIBAKE_MARKERS)
    return "�" in text or marker_count >= max(2, len(text) // 24)


def repair_mojibake(value: str) -> str:
    """Reverse a lossless UTF-8/Latin-1 mix-up when that clearly improves text."""
    text = str(value or "")
    if not looks_mojibake(text):
        return text
    try:
        repaired = text.encode("latin-1").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return text
    original_markers = sum(text.count(marker) for marker in _MOJIBAKE_MARKERS)
    repaired_markers = sum(repaired.count(marker) for marker in _MOJIBAKE_MARKERS)
    original_cjk = sum("\u3400" <= char <= "\u9fff" for char in text)
    repaired_cjk = sum("\u3400" <= char <= "\u9fff" for char in repaired)
    return repaired if repaired_markers < original_markers and repaired_cjk >= original_cjk else text
