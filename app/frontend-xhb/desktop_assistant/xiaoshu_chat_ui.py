"""小数独立聊天窗的圆角控件、消息布局与过渡动效。"""
from __future__ import annotations

import ctypes
import time
import tkinter as tk
import tkinter.font as tkfont
from collections.abc import Callable, Sequence
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageTk


# 输入框的占位文字（放在模块级：_restore_placeholder / get_draft 都要拿它比对，
# 用来判断"框里是占位文字，还是用户真打进去的内容"）
_PLACEHOLDER_TEXT = "从一个想法开始，描述你想创作的内容…"

# 中文换行规则（Tk 默认"按空格断词"，中文没空格就会在任意字符处断，于是出现
# "标点跑到行首""30 与 秒被拆成两行"这种难看的排法）。这里自己按宽度贪心排。
_NO_LINE_START = "，。、；：？！）】》」』’”…～!?,.;:)]}"
_NO_LINE_END = "（【《「『‘“([{"
_UNIT_CHARS = "秒分字个张条次倍%‰"


def _split_tokens(text: str) -> list[str]:
    """切成"不可再分的块"：ASCII 单词整体、数字+单位（如「30 秒」）整体、其余逐字。

    另外把**相邻的短英文词组**粘在一起（API Key / MiniMax H3 / 4 / 6 / 8 / 10），
    否则换行会正好落在它们中间（用户实测：「开…API」换行后下一行以「Key，」开头，很难看）。
    """
    tokens: list[str] = []
    index, length = 0, len(text)
    while index < length:
        char = text[index]
        if char.isalnum() or char in "._-":
            end = index
            while end < length and (text[end].isalnum() or text[end] in "._-%"):
                end += 1
            probe = end
            while probe < length and text[probe] == " ":
                probe += 1
            if probe > end and probe < length and text[probe] in _UNIT_CHARS:
                end = probe + 1          # 「30 秒」粘成一块，不拆行
            tokens.append(text[index:end])
            index = end
        else:
            tokens.append(char)
            index += 1
    return _merge_ascii_phrases(tokens)


def _is_ascii_word(token: str) -> bool:
    return bool(token) and all(char.isascii() and (char.isalnum() or char in "._-%")
                               for char in token)


_PHRASE_SYMBOLS = {"/", "+", "~", "×", "&"}


def _is_phrase_part(token: str) -> bool:
    """能粘进英文词组的：单词本身，或中间的 / + ~ × & 这种符号（例如 4 / 6 / 8 / 10）。"""
    return _is_ascii_word(token) or token in _PHRASE_SYMBOLS


def _merge_ascii_phrases(tokens: list[str], limit: int = 16) -> list[str]:
    """把用单个空格隔开的短英文词粘成一个整体（超过 limit 才允许断开）。"""
    merged: list[str] = []
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if _is_ascii_word(token):
            phrase = token
            cursor = index + 1
            while (cursor + 1 < len(tokens) and tokens[cursor] == " "
                   and _is_phrase_part(tokens[cursor + 1])
                   and len(phrase) + 1 + len(tokens[cursor + 1]) <= limit):
                phrase = phrase + " " + tokens[cursor + 1]
                cursor += 2
            merged.append(phrase)
            index = cursor
        else:
            merged.append(token)
            index += 1
    return merged


def _wrap_with(text: str, measure, width: int) -> str:
    """按宽度排中文：标点不落行首、开括号不落行尾、数字与其单位不拆开。

    measure 是一个"给字符串返回像素宽"的函数 —— Tk 字体传 font.measure，
    PIL 字体传 font.getlength，两种排版共用同一套规则。
    """
    if width <= 24:
        return str(text)
    lines: list[str] = []
    for paragraph in str(text).split("\n"):
        tokens = _split_tokens(paragraph)
        current = ""
        for position, token in enumerate(tokens):
            if token == " ":
                if current and position + 1 < len(tokens):
                    current += " "
                continue
            trial = current + token
            if current and measure(trial) > width:
                if token[0] in _NO_LINE_START:
                    current = trial                    # 标点挤在上一行，不另起一行
                    continue
                if current[-1] in _NO_LINE_END:
                    moved = current[-1]                # 开括号/开引号带到下一行
                    current = current[:-1]
                    if current:
                        lines.append(current.rstrip())
                    current = moved + token
                    continue
                lines.append(current.rstrip())
                current = token
            else:
                current = trial
        lines.append(current.rstrip())
    return "\n".join(lines)


def _wrap_text(text: str, font: tkfont.Font, width: int) -> str:
    """Tk 字体版本（消息区用）。"""
    return _wrap_with(text, font.measure, width)


def _pil_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    path = Path("C:/Windows/Fonts/msyhbd.ttc" if bold else "C:/Windows/Fonts/msyh.ttc")
    return ImageFont.truetype(str(path), size) if Path(path).is_file() else ImageFont.load_default()


_user = ctypes.windll.user32
_dwm = ctypes.windll.dwmapi
_user.GetParent.argtypes = [ctypes.c_void_p]
_user.GetParent.restype = ctypes.c_void_p
_dwm.DwmSetWindowAttribute.argtypes = [ctypes.c_void_p, ctypes.c_uint,
                                      ctypes.c_void_p, ctypes.c_uint]


def _rounded_image(width: int, height: int, radius: int, fill: str,
                   border: str | None = None,
                   end_fill: str | None = None) -> ImageTk.PhotoImage:
    scale = 3
    image = Image.new("RGBA", (width * scale, height * scale))
    bounds = (1, 1, width * scale - 2, height * scale - 2)
    if end_fill:
        start = tuple(int(fill[index:index + 2], 16) for index in (1, 3, 5))
        end = tuple(int(end_fill[index:index + 2], 16) for index in (1, 3, 5))
        stripe = Image.new("RGBA", (1, height * scale))
        stripe.putdata([(*[round(start[i] * (1 - t) + end[i] * t)
                            for i in range(3)], 255)
                        for y in range(height * scale)
                        for t in (y / max(1, height * scale - 1),)])
        image.paste(stripe.resize(image.size))
        mask = Image.new("L", image.size)
        ImageDraw.Draw(mask).rounded_rectangle(bounds, radius=radius * scale, fill=255)
        image.putalpha(mask)
        if border:
            ImageDraw.Draw(image).rounded_rectangle(bounds, radius=radius * scale,
                                                   outline=border, width=scale)
    else:
        ImageDraw.Draw(image).rounded_rectangle(
            bounds, radius=radius * scale, fill=fill,
            outline=border, width=scale if border else 1)
    return ImageTk.PhotoImage(image.resize((width, height), Image.Resampling.LANCZOS))


def _bubble_pil(width: int, height: int, fill: str, *, radius: int = 18,
                sharp_corner: str = "br", sharp_radius: int = 6) -> Image.Image:
    """用户气泡底：四角三个大圆角、一个偏直角（像聊天软件那种"尾巴"角）。

    实现：先画四角同半径的圆角矩形，再把"尾巴"那个角用更小半径重画一遍（取并集），
    于是那一个角看起来更方正 —— 纯 PIL 完成，不依赖 Tk 的圆角能力。
    """
    scale = 3
    mask = Image.new("L", (width * scale, height * scale), 0)
    painter = ImageDraw.Draw(mask)
    painter.rounded_rectangle((0, 0, width * scale - 1, height * scale - 1),
                              radius=radius * scale, fill=255)
    # 补角方块要小于气泡本身，否则它自己的直角边会把相邻角也切方：
    # 取 min(70, 高-圆角-4, 宽-圆角-4)，保证补角只落在"尾巴"那个角附近。
    patch = int(max(6, min(70, height - radius - 4, width - radius - 4))) * scale
    boxes = {
        "tl": (0, 0, patch, patch),
        "tr": (width * scale - patch, 0, width * scale - 1, patch),
        "bl": (0, height * scale - patch, patch, height * scale - 1),
        "br": (width * scale - patch, height * scale - patch,
               width * scale - 1, height * scale - 1),
    }
    if sharp_corner in boxes:
        # PIL 的 corners 参数是四元组，顺序固定：左上、右上、右下、左下
        corners = (sharp_corner == "tl", sharp_corner == "tr",
                   sharp_corner == "br", sharp_corner == "bl")
        painter.rounded_rectangle(boxes[sharp_corner], radius=sharp_radius * scale,
                                  fill=255, corners=corners)
    mask = mask.resize((width, height), Image.Resampling.LANCZOS)
    image = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    body = Image.new("RGBA", (width, height), fill)
    body.putalpha(mask)
    image.alpha_composite(body)
    return image


def _user_bubble(message: str, fill: str, text_fill: str, max_text_width: int,
                 *, container_width: int, font_size: int = 15, line_h: int = 24,
                 pad_x: int = 16, pad_y: int = 8, radius: int = 11,
                 sharp_radius: int = 4) -> ImageTk.PhotoImage:
    """把用户消息烘成一张**与整行同宽**的图片，气泡画在图片右侧。

    为什么不用 Tk 的右对齐：Text 里 `justify` 对图片不生效、`image_create` 又不支持 -tags，
    所以干脆让图片自己占满一行，把气泡画在右边 —— 视觉上就是"用户消息靠右"。
    """
    font = _pil_font(font_size)
    lines = _wrap_with(message, font.getlength, max_text_width).split("\n")
    text_w = max(int(font.getlength(line)) for line in lines)
    box_w = min(max_text_width + pad_x * 2, text_w + pad_x * 2)
    box_h = len(lines) * line_h + pad_y * 2
    width = max(int(box_w), int(container_width))
    image = Image.new("RGBA", (width, box_h), (0, 0, 0, 0))
    # 半径 11（气泡高 40px）：三个角是"圆角矩形"而不是"胶囊"；右下角只用 4px，
    # 看着略方 —— 就是参考图那种聊天尾巴角。半径再大（18）会变成椭圆端，用户反馈不对。
    bubble = _bubble_pil(int(box_w), int(box_h), fill, radius=radius,
                         sharp_corner="br", sharp_radius=sharp_radius)
    left = width - int(box_w)
    image.alpha_composite(bubble, (left, 0))
    painter = ImageDraw.Draw(image)
    top = pad_y + (box_h - pad_y * 2 - len(lines) * line_h) // 2
    for index, line in enumerate(lines):
        painter.text((left + pad_x, top + index * line_h), line, font=font, fill=text_fill)
    return ImageTk.PhotoImage(image)


def _lighten(color: str, amount: float) -> str:
    values = [int(color[index:index + 2], 16) for index in (1, 3, 5)]
    return "#" + "".join(f"{round(value + (255 - value) * amount):02x}" for value in values)


def _ellipsize(text: str, font: tkfont.Font, width: int) -> str:
    if font.measure(text) <= width:
        return text
    while text and font.measure(text + "…") > width:
        text = text[:-1]
    return text + "…"


def _canvas_card(canvas: tk.Canvas, x: int, y: int, box_width: int, height: int,
                 radius: int = 10, **options) -> int:
    r = min(radius, box_width // 2, height // 2)
    return canvas.create_polygon(
        x+r, y, x+box_width-r, y, x+box_width, y, x+box_width, y+r,
        x+box_width, y+height-r, x+box_width, y+height, x+box_width-r, y+height,
        x+r, y+height, x, y+height, x, y+height-r, x, y+r, x, y,
        smooth=True, splinesteps=12, **options)


def _window_hwnd(window: tk.Toplevel) -> int:
    return _user.GetParent(window.winfo_id()) or window.winfo_id()


def _round_window(window: tk.Toplevel) -> None:
    # 在首帧映射前启用平滑圆角和无边框色，整个淡入过程保持同一轮廓。
    hwnd = _window_hwnd(window)
    corner = ctypes.c_int(2)  # DWMWCP_ROUND
    no_border = ctypes.c_uint(0xFFFFFFFE)  # DWMWA_COLOR_NONE
    _dwm.DwmSetWindowAttribute(hwnd, 33, ctypes.byref(corner), ctypes.sizeof(corner))
    _dwm.DwmSetWindowAttribute(hwnd, 34, ctypes.byref(no_border), ctypes.sizeof(no_border))


class RoundedButton(tk.Canvas):
    def __init__(self, parent: tk.Misc, text: str, command: Callable[[], None],
                 palette: dict[str, str], *, accent: bool = False,
                 gradient: bool = False,
                 width: int | None = None, height: int = 38,
                 font_size: int = 9, radius: int = 10,
                 align: str = "center", dropdown: bool = False) -> None:
        self.label = text
        self.command = command
        self.palette = palette
        self.accent = accent
        self.gradient = gradient
        self.radius = radius
        self.align = align
        self.dropdown = dropdown
        self.expanded = False
        self.selected = False
        self.focused = False
        self.pressed = False
        self.hover = False
        self.disabled = False
        self.font = tkfont.Font(family="Microsoft YaHei UI", size=font_size)
        parent_bg = parent.cget("bg")
        target_width = width or max(42, self.font.measure(text) + 28)
        super().__init__(parent, width=target_width, height=height, bg=parent_bg,
                         highlightthickness=0, bd=0, cursor="hand2",
                         takefocus=True)
        self._photo: ImageTk.PhotoImage | None = None
        self._draw_key = None
        self.bind("<Configure>", lambda _event: self._draw())
        self.bind("<Enter>", self._enter)
        self.bind("<Leave>", self._leave)
        self.bind("<ButtonPress-1>", self._press)
        self.bind("<ButtonRelease-1>", self._release)
        self.bind("<FocusIn>", lambda _event: self._focus(True))
        self.bind("<FocusOut>", lambda _event: self._focus(False))
        self.bind("<Return>", lambda _event: self.invoke() or "break")
        self.bind("<space>", lambda _event: self.invoke() or "break")
        self._draw()

    def _enter(self, _event: tk.Event) -> None:
        self.hover = True
        self._draw()

    def _leave(self, _event: tk.Event) -> None:
        self.hover = False
        self._draw()

    def _focus(self, focused: bool) -> None:
        self.focused = focused
        self._draw()

    def _press(self, _event: tk.Event) -> None:
        if not self.disabled:
            self.focus_set()
            self.pressed = True
            self._draw()

    def _release(self, event: tk.Event) -> None:
        invoke = self.pressed and 0 <= event.x < self.winfo_width() and 0 <= event.y < self.winfo_height()
        self.pressed = False
        self._draw()
        if invoke:
            self.invoke()

    def _draw(self) -> None:
        width, height = max(1, self.winfo_width()), max(1, self.winfo_height())
        if width <= 1:
            width = int(self.cget("width"))
        if height <= 1:
            height = int(self.cget("height"))
        key = (width, height, self.label, self.hover, self.disabled, self.focused,
               self.selected, self.expanded, self.pressed)
        if key == self._draw_key:
            return
        self._draw_key = key
        fill = (self.palette.get("action", self.palette["accent"]) if self.accent
                else self.palette.get("selected", self.palette["chip"]) if self.selected
                else self.palette["chip"])
        if self.hover and not self.disabled:
            fill = (self.palette.get("hover_chip", _lighten(fill, 0.07))
                    if not self.accent else _lighten(fill, 0.12))
        border = (self.palette["accent"] if self.selected or self.focused
                  else self.palette.get("hover_border", self.palette["border"])
                  if self.hover and not self.accent else self.palette["border"])
        if self.disabled:
            fill = self.palette["chip"]
        self._photo = _rounded_image(width, height, self.radius, fill,
                                     None if self.accent and not self.disabled and not self.focused else border,
                                     self.palette.get("accent_end") if self.gradient else None)
        self.delete("all")
        self.create_image(0, 0, image=self._photo, anchor="nw")
        foreground = (self.palette["accent_text"] if self.accent
                      else self.palette["accent"] if self.selected else self.palette["text"])
        if self.hover and not self.accent and not self.selected:
            foreground = self.palette.get("hover_text", foreground)
        if self.disabled:
            foreground = self.palette["muted"]
        padding = 48 if self.dropdown else 8 if len(self.label) <= 2 else 20
        label = _ellipsize(self.label, self.font, max(8, width - padding))
        self.create_text(14 if self.align == "left" else width / 2, height / 2,
                         text=label, fill=foreground, font=self.font,
                         anchor="w" if self.align == "left" else "center")
        if self.dropdown:
            self.create_text(width - 18, height / 2, text="▲" if self.expanded else "▼",
                             fill=self.palette["muted"], font=self.font)

    def set_text(self, text: str) -> None:
        self.label = text
        self._draw()

    def set_disabled(self, disabled: bool) -> None:
        self.disabled = disabled
        self.configure(cursor="arrow" if disabled else "hand2")
        self._draw()

    def set_selected(self, selected: bool) -> None:
        self.selected = selected
        self._draw()

    def set_expanded(self, expanded: bool) -> None:
        self.expanded = expanded
        self._draw()

    def invoke(self) -> None:
        if not self.disabled:
            self.command()


class RoundedSurface(tk.Canvas):
    def __init__(self, parent: tk.Misc, palette: dict[str, str], height: int) -> None:
        super().__init__(parent, height=height, bg=parent.cget("bg"),
                         bd=0, highlightthickness=0)
        self.palette = palette
        self.inner = tk.Frame(self, bg=palette["composer"])
        self._photo: ImageTk.PhotoImage | None = None
        self._background = self.create_image(0, 0, anchor="nw")
        self._inner_window = self.create_window(13, 10, anchor="nw", window=self.inner)
        self.bind("<Configure>", self._resize)

    def _resize(self, event: tk.Event) -> None:
        width = max(2, event.width)
        self._photo = _rounded_image(width, max(2, event.height), 14,
                                     self.palette["composer"], self.palette["border"])
        self.itemconfigure(self._background, image=self._photo)
        self.itemconfigure(self._inner_window, width=max(1, width - 26))


class ChatPanel:
    def __init__(self, root: tk.Tk, pet: object, palette: dict[str, str],
                 faq: Sequence[tuple[str, str]], *,
                 on_close: Callable[[], None], on_new: Callable[[], None],
                 on_story: Callable[[], None], on_faq: Callable[[str, str], None],
                 on_send: Callable[[], None], animate: bool = True,
                 defer_show: bool = False,
                 skills: Sequence[tuple[str, str, str, str]] = (),
                 on_skill: Callable[[str], None] | None = None) -> None:
        self.root = root
        self.pet = pet
        self.palette = palette
        self.on_close = on_close
        self.width = max(350, round(pet.screen_w / 5))
        self.height = max(480, round(pet.screen_h / 2))
        self.target_x, self.target_y = self._target_position()
        self.window = tk.Toplevel(root)
        self.window.withdraw()
        self.window.overrideredirect(True)
        self.window.attributes("-topmost", True)
        self.window.configure(bg=palette["bg"])
        self.window.geometry(f"{self.width}x{self.height}+{self.target_x}+{self.target_y}")
        self.window.bind("<Escape>", self._escape)
        self.window.bind("<Button-1>", self._outside_skill_click)
        self.closing = False
        self.thinking_tick = 0
        self.placeholder = False
        self.move_start: tuple[int, int, int, int] | None = None
        # 多 skill 下拉（2026-09-25 新增）：skills 是 (id, 名字, 引导语, 对应模块)，选中后交给 on_skill
        self.skills = list(skills)
        self.on_skill = on_skill
        self.skill_id = ""
        self._menu_open = False
        self._menu_render_key = None
        self._menu_focus: str | None = None
        self._menu_cards: dict[str, tuple[int, int, int]] = {}
        self._menu_rows: list[str] = []
        # 只有"本来就在底部"时才跟着新消息滚到底：用户翻上去看历史时不要把他拽回来
        self._stick_to_bottom = True
        # 字体缓存 / 消息与图片引用（Canvas 图元不会自己持有 PhotoImage，必须留引用）
        self._fonts: dict[tuple[int, bool], tkfont.Font] = {}
        self._messages: list[tuple[str, str]] = []
        self._message_photos: list[ImageTk.PhotoImage] = []
        self._menu_photos: list[ImageTk.PhotoImage] = []
        self._copy_tags: dict[str, tuple[int, str]] = {}
        self._view_width = self.width - 36
        self._cursor = 0
        self._busy = False
        # 滚轮事件合并：触控板一次滑动会连发几十个事件，逐个重画才卡
        self._wheel_pending = 0
        self._wheel_job: str | None = None
        self._wheel_target = "chat"
        # 每条消息在 Text 里的字符区间：拖选时把选区夹在"点下去的那一条"里，
        # 不让它跨到别的对话，也不让用户气泡那张图被整块选上（Text 是连续文档，默认会跨）。
        self._blocks: list[tuple[str, str]] = []
        self._sel_anchor: tuple[str, tuple[str, str]] | None = None
        self._build(faq, on_new, on_story, on_faq, on_send)
        self.window.update_idletasks()
        _round_window(self.window)
        if not defer_show:
            self.show(animate)

    def _target_position(self) -> tuple[int, int]:
        return (max(8, min(self.pet.screen_w - self.width - 8,
                           self.pet.x - self.width - 18)),
                max(8, min(self.pet.screen_h - self.height - 42,
                           self.pet.y + self.pet.height - self.height)))

    def show(self, animate: bool = True) -> None:
        self.target_x, self.target_y = self._target_position()
        self.window.geometry(f"{self.width}x{self.height}+{self.target_x}+{self.target_y}")
        if animate:
            # 首帧先以极低可见度绘制完整内容，淡入时只改 alpha，不触发布局/窗口位移。
            self.window.attributes("-alpha", 0.01)
            self.window.deiconify()
            self.window.update()
            self.window.after(16, lambda: self._open_step(1))
        else:
            self.window.deiconify()

    def _build(self, faq: Sequence[tuple[str, str]], on_new: Callable[[], None],
               on_story: Callable[[], None], on_faq: Callable[[str, str], None],
               on_send: Callable[[], None]) -> None:
        p = self.palette
        panel = tk.Frame(self.window, bg=p["bg"])
        panel.pack(fill="both", expand=True)
        self.panel = panel
        header = tk.Frame(panel, bg=p["bg"], padx=18, pady=12)
        header.pack(fill="x")
        mark = tk.Label(header, text="✦", bg=p["bg"], fg=p["accent"],
                        font=("Microsoft YaHei UI", 14))
        mark.pack(side="left", padx=(0, 7))
        title = tk.Label(header, text="小数", bg=p["bg"], fg=p["text"],
                         font=("Microsoft YaHei UI", 13, "bold"))
        title.pack(side="left")
        RoundedButton(header, "×", self.on_close, p, width=34, height=32,
                      font_size=15, radius=9).pack(side="right")
        RoundedButton(header, "＋ 新对话", on_new, p, width=88, height=32,
                      radius=9).pack(side="right", padx=(0, 7))
        for widget in (header, title, mark):
            widget.bind("<ButtonPress-1>", self._start_move)
            widget.bind("<B1-Motion>", self._move)

        story_row = tk.Frame(panel, bg=p["bg"], padx=18)
        self.story_row = story_row
        story_row.pack(fill="x")
        self.story_button = RoundedButton(
            story_row, self._bar_text(), on_story, p,
            height=40, font_size=10, radius=10, align="left", dropdown=True)
        self.story_button.pack(fill="x")

        # skill 下拉列表（默认收起）：用 Canvas 撑限高，十几条也能滚
        self.skill_menu = tk.Frame(panel, bg=p["surface"], highlightthickness=1,
                                   highlightbackground=p["border"], padx=6, pady=6)
        search_row = tk.Frame(self.skill_menu, bg=p["surface"])
        search_row.pack(fill="x", padx=5, pady=(2, 7))
        tk.Label(search_row, text="搜索 skill", bg=p["surface"], fg=p["muted"],
                 font=("Microsoft YaHei UI", 8)).pack(side="left", padx=(0, 8))
        self.skill_query = tk.StringVar(master=self.window)
        self.skill_search = tk.Entry(search_row, textvariable=self.skill_query,
                                     bg=p["composer"], fg=p["text"],
                                     insertbackground=p["text"], relief="flat", bd=0,
                                     selectbackground=p["selection_bg"], selectforeground=p["selection_text"],
                                     font=("Microsoft YaHei UI", 9))
        self.skill_search.pack(side="left", fill="x", expand=True, ipady=5)
        self._skill_trace = self.skill_query.trace_add("write", lambda *_args: self._render_skill_menu() if self._menu_open else None)
        for key, step in (("<Down>", 1), ("<Up>", -1)):
            self.skill_search.bind(key, lambda _event, step=step: self._navigate_skill(step))
        self.skill_search.bind("<Return>", lambda _event: self._choose_focused_skill())
        menu_body = tk.Frame(self.skill_menu, bg=p["surface"])
        menu_body.pack(fill="both", expand=True)
        self.skill_scroll = tk.Scrollbar(menu_body, orient="vertical", width=10,
                                         bd=0, relief="flat", bg=p["border"],
                                         troughcolor=p["surface"], activebackground=p["muted"])
        self.skill_scroll.pack(side="right", fill="y")
        self.skill_canvas = tk.Canvas(menu_body, bg=p["surface"], bd=0,
                                      highlightthickness=0, height=1, yscrollincrement=26)
        self.skill_canvas.pack(side="left", fill="both", expand=True)
        self.skill_canvas.configure(yscrollcommand=self.skill_scroll.set)
        self.skill_scroll.configure(command=self.skill_canvas.yview)
        self.skill_canvas.bind("<Configure>", lambda _event: self._render_skill_menu())

        bottom = tk.Frame(panel, bg=p["bg"], padx=14, pady=14)
        self.bottom = bottom
        bottom.pack(side="bottom", fill="x")
        composer = RoundedSurface(bottom, p, height=116)
        composer.pack(fill="x")
        entry = tk.Text(composer.inner, height=3, width=1, wrap="word",
                        bg=p["composer"], fg=p["text"], insertbackground=p["text"],
                        relief="flat", bd=0, font=("Microsoft YaHei UI", 10))
        entry.configure(selectbackground=p["selection_bg"], selectforeground=p["selection_text"])
        entry.pack(fill="x")
        entry.bind("<FocusIn>", lambda _event: self._clear_placeholder())
        entry.bind("<FocusOut>", lambda _event: self._restore_placeholder())
        # 兜底：只要开始打字就先清掉占位文字。光靠 FocusIn 会漏 —— 清空草稿后输入框仍持有焦点时，
        # 占位文字是被直接插进去的，那时用户一打字就得先手动删掉它（用户实测反馈）。
        entry.bind("<KeyPress>", lambda _event: self._clear_placeholder())
        entry.bind("<Control-Return>", lambda _event: on_send() or "break")
        entry.bind("<<Modified>>", self._draft_changed)
        self.input_box = entry
        self._restore_placeholder()
        footer = tk.Frame(composer.inner, bg=p["composer"])
        footer.pack(fill="x", pady=(3, 0))
        tk.Label(footer, text="文本 token 计费 · Ctrl+Enter",
                 bg=p["composer"], fg=p["muted"],
                 font=("Microsoft YaHei UI", 8),
                 anchor="w", justify="left", wraplength=max(120, self.width-150)).pack(side="left", fill="x", expand=True)
        self.send_button = RoundedButton(footer, "发送 ↑", on_send, p,
                                         accent=True, width=76, height=34,
                                         radius=10)
        self.send_button.pack(side="right")
        self._update_send_state()

        self.content = tk.Frame(panel, bg=p["bg"])
        self.content.pack(fill="both", expand=True, padx=18, pady=(8, 0))
        # 消息区改用一个只读 Text：文字可以鼠标拖选/复制（Canvas 里的文字选不了），
        # 整段对话只占一个控件，滚动同样顺。用户气泡烘成图片插进来，才有"三个圆角 + 一个偏直角"。
        self.text = tk.Text(self.content, bg=p["bg"], bd=0, highlightthickness=0,
                            wrap="word", cursor="arrow", padx=0, pady=0, relief="flat",
                            state="disabled", spacing1=0, spacing2=0, spacing3=0,
                            selectbackground=p["selection_bg"], selectforeground=p["selection_text"],
                            insertwidth=0, takefocus=True)
        self.text.bind("<Configure>", self._resize_messages)
        self.text.bind("<MouseWheel>", self._on_text_wheel)
        self.text.bind("<Button-1>", self._on_text_press)
        self.text.bind("<B1-Motion>", self._on_text_drag)
        self.text.bind("<Control-c>", self._copy_selection)
        self.text.bind("<Control-a>", self._select_all)
        # skill 列表（Canvas）的滚轮仍走窗口级绑定，鼠标不在列表上就不管
        self.window.bind("<MouseWheel>", self._on_wheel)

        self.hero = tk.Frame(self.content, bg=p["bg"])
        compact = self.height < 520
        tk.Label(self.hero, text="你好，我是小数", bg=p["bg"], fg=p["muted"],
                 font=("Microsoft YaHei UI", 11)).pack(pady=(0, 4 if compact else 6))
        tk.Label(self.hero, text="今天一起创作点什么？", bg=p["bg"], fg=p["text"],
                 font=("Microsoft YaHei UI", 16 if compact else 18, "bold"),
                 wraplength=self.width - 55).pack()
        tk.Label(self.hero, text="问我软件怎么用，或从一个灵感开始。",
                 bg=p["bg"], fg=p["muted"],
                 font=("Microsoft YaHei UI", 9)).pack(pady=(6, 12) if compact else (9, 18))
        chips = tk.Frame(self.hero, bg=p["bg"])
        chips.pack()
        short_questions = ("生成中切换模块", "批量生图入门", "长篇剧情分段",
                           "模型与 API 设置", "生成队列", "生成步数怎么选")
        for index, (question, answer) in enumerate(faq):
            chip = RoundedButton(chips, short_questions[index] if index < len(short_questions) else question,
                                 lambda q=question, a=answer: on_faq(q, a),
                                 p, width=(self.width-52)//2, height=30 if compact else 34, font_size=9, radius=10)
            chip.grid(row=index // 2, column=index % 2,
                      padx=4, pady=3 if compact else 4, sticky="ew")
        chips.grid_columnconfigure(0, weight=1)
        chips.grid_columnconfigure(1, weight=1)
        self.hero.place(relx=0.5, rely=0.48, anchor="center")

    def _resize_messages(self, event: tk.Event) -> None:
        width = max(140, event.width)
        # 只在"宽度真的变了"时重排：开窗淡入时高度每帧都在变，每次都重画会卡
        if abs(width - self._view_width) < 2:
            return
        self._view_width = width
        self._render_messages()

    def _update_scroll(self) -> None:
        if self._stick_to_bottom:
            self.text.yview_moveto(1.0)

    def _note_scroll_position(self) -> None:
        """记一下"用户是不是还在底部"，决定要不要继续跟着新消息往下走。"""
        try:
            self._stick_to_bottom = self.text.yview()[1] >= 0.999
        except tk.TclError:
            self._stick_to_bottom = True

    def _ancestor_has(self, widget: tk.Misc | None, container: tk.Misc) -> bool:
        """widget 是不是在 container 里面（沿 master 往上找）。"""
        while widget is not None:
            if widget is container:
                return True
            widget = getattr(widget, "master", None)
        return False

    def _on_wheel(self, event: tk.Event) -> None:
        """窗口级滚轮：只负责 skill 列表（消息区由 Text 自己的绑定处理）。"""
        try:
            widget = self.window.winfo_containing(event.x_root, event.y_root)
        except (tk.TclError, KeyError):
            return
        if widget is None:
            return
        if self._menu_open and self._ancestor_has(widget, self.skill_canvas):
            self._queue_wheel(event.delta, "menu")

    def _on_text_wheel(self, event: tk.Event) -> str:
        """消息区滚轮：自己合并事件（返回 break 阻止 Text 逐事件滚动，那样会卡）。"""
        self._queue_wheel(event.delta, "text")
        return "break"

    def _queue_wheel(self, delta: int, target: str) -> None:
        # 触控板一次滑动会连发几十个事件：攒起来 16ms 只滚一次，才不会卡
        self._wheel_target = target
        self._wheel_pending += int(delta)
        if self._wheel_job is None:
            self._wheel_job = self.window.after(16, self._flush_wheel)

    def _flush_wheel(self) -> None:
        self._wheel_job = None
        delta, self._wheel_pending = self._wheel_pending, 0
        if not delta:
            return
        units = int(delta / 60) or (1 if delta > 0 else -1)
        try:
            if self._wheel_target == "menu":
                self.skill_canvas.yview_scroll(-units, "units")
            else:
                self.text.yview_scroll(-units, "units")
                self._note_scroll_position()
        except tk.TclError:
            return

    def _start_move(self, event: tk.Event) -> None:
        self.move_start = (event.x_root, event.y_root,
                           self.window.winfo_x(), self.window.winfo_y())

    def _move(self, event: tk.Event) -> None:
        if self.move_start:
            sx, sy, x, y = self.move_start
            self.window.geometry(f"+{x + event.x_root - sx}+{y + event.y_root - sy}")

    def _open_step(self, step: int) -> None:
        if not self.window.winfo_exists() or self.closing:
            return
        t = min(1.0, step / 6)
        eased = t * t * (3 - 2 * t)
        self.window.attributes("-alpha", eased)
        if step < 6:
            self.window.after(16, lambda: self._open_step(step + 1))

    def close(self, animate: bool = True) -> None:
        if not self.window.winfo_exists() or self.closing:
            return
        self.closing = True
        if self._skill_trace:
            self.skill_query.trace_remove("write", self._skill_trace)
            self._skill_trace = None
        if self._wheel_job is not None:
            self.window.after_cancel(self._wheel_job)
            self._wheel_job = None
        if animate:
            self._close_step(0)
        else:
            self.window.destroy()

    def _close_step(self, step: int) -> None:
        if not self.window.winfo_exists():
            return
        t = min(1.0, step / 6)
        eased = t * t * (3 - 2 * t)
        self.window.attributes("-alpha", 1 - eased)
        if step < 6:
            self.window.after(16, lambda: self._close_step(step + 1))
        else:
            self.window.destroy()

    def _clear_placeholder(self) -> None:
        if self.placeholder:
            self.input_box.delete("1.0", "end")
            self.input_box.configure(fg=self.palette["text"])
            self.placeholder = False

    def _restore_placeholder(self) -> None:
        current = self.input_box.get("1.0", "end-1c")
        if self._input_focused():
            # 输入框还拿着焦点：不铺占位文字。否则用户一打字就是"先删掉这行字"（用户实测反馈）。
            self.input_box.configure(fg=self.palette["text"])
            self.placeholder = False
            if current.strip() == _PLACEHOLDER_TEXT.strip():
                self.input_box.delete("1.0", "end")
            return
        if not current.strip():
            self.input_box.delete("1.0", "end")
            self.input_box.insert("1.0", _PLACEHOLDER_TEXT)
            self.input_box.configure(fg=self.palette["muted"])
            self.placeholder = True
        else:
            self.input_box.configure(fg=self.palette["text"])
            self.placeholder = False

    def _input_focused(self) -> bool:
        try:
            return self.window.focus_get() is self.input_box
        except (tk.TclError, KeyError):
            return False

    def get_draft(self) -> str:
        text = self.input_box.get("1.0", "end-1c")
        if self.placeholder and text.strip() != _PLACEHOLDER_TEXT.strip():
            # 标记过期：用户手动删掉占位文字后又打了字。以真实内容为准，
            # 否则 get_draft() 一直返回空 → 点「发送」毫无反应（用户实测反馈）。
            self.placeholder = False
            self.input_box.configure(fg=self.palette["text"])
        return "" if self.placeholder else text

    def set_draft(self, text: str) -> None:
        self._clear_placeholder()
        self.input_box.delete("1.0", "end")
        self.input_box.insert("1.0", text)
        self._update_send_state()

    def clear_draft(self) -> None:
        self.input_box.delete("1.0", "end")
        self.placeholder = False
        self._restore_placeholder()
        self._update_send_state()

    def _draft_changed(self, _event: tk.Event) -> None:
        if self.input_box.edit_modified():
            self.input_box.edit_modified(False)
            self._update_send_state()

    def _update_send_state(self) -> None:
        if hasattr(self, "send_button"):
            text = self.input_box.get("1.0", "end-1c").strip()
            self.send_button.set_disabled(self._busy or not text or text == _PLACEHOLDER_TEXT)

    def _escape(self, _event: tk.Event | None = None) -> str:
        if self._menu_open:
            self._toggle_skill_menu(False)
            self.story_button.focus_set()
        else:
            self.on_close()
        return "break"

    def _outside_skill_click(self, event: tk.Event) -> None:
        if (self._menu_open and event.widget is not self.story_button
                and not self._ancestor_has(event.widget, self.skill_menu)):
            self._toggle_skill_menu(False)

    # ---------------------------------------------------------------- 多 skill 下拉
    def _bar_text(self) -> str:
        name = next((n for i, n, _h, _m in self.skills if i == self.skill_id), "")
        if self.skill_id and name:
            return f"✦  {name} · 使用中"
        if self.skills:
            return "✦  选择创作 skill"
        return "✦  选择创作 skill"

    def open_skill_menu(self) -> None:
        self._toggle_skill_menu(True)

    def toggle_skill_menu(self) -> None:
        self._toggle_skill_menu()

    def _toggle_skill_menu(self, open_menu: bool | None = None) -> None:
        """在技能入口下展开浮层，不挤压消息区或输入框。"""
        want = (not self._menu_open) if open_menu is None else bool(open_menu)
        if want == self._menu_open:
            return
        self._menu_open = want
        self.story_button.set_expanded(want)
        if want:
            self._menu_focus = self.skill_id
            self._menu_render_key = None
            self.skill_query.set("")
            self._render_skill_menu()
            self.skill_menu.lift()
            self._scroll_skill_into_view(self._menu_focus)
            self.skill_search.focus_set()
        else:
            self.skill_menu.place_forget()

    def _hover_skill(self, skill_id: str | None) -> None:
        old, self._menu_focus = self._menu_focus, skill_id
        p = self.palette
        for sid in (old, skill_id):
            if sid not in self._menu_cards:
                continue
            active = sid == self.skill_id
            self.skill_canvas.itemconfigure(
                self._menu_cards[sid][0],
                fill=p["selected"] if active else p["hover_chip"] if sid == skill_id else p["chip"],
                outline=p["accent"] if active or sid == skill_id else p["border"])

    def _navigate_skill(self, step: int) -> str:
        if self._menu_rows:
            index = self._menu_rows.index(self._menu_focus) if self._menu_focus in self._menu_rows else -1
            self._hover_skill(self._menu_rows[(index + step) % len(self._menu_rows)])
            self._scroll_skill_into_view(self._menu_focus)
        return "break"

    def _choose_focused_skill(self) -> str:
        if self._menu_focus in self._menu_rows:
            self._pick_skill(self._menu_focus)
        return "break"

    def _scroll_skill_into_view(self, skill_id: str | None) -> None:
        if skill_id not in self._menu_cards:
            return
        _, y, height = self._menu_cards[skill_id]
        canvas = self.skill_canvas
        top = canvas.canvasy(0)
        visible = max(1, int(canvas.cget("height")))
        total = max(1, float(canvas.cget("scrollregion").split()[-1]))
        if y < top:
            canvas.yview_moveto(y / total)
        elif y + height > top + visible:
            canvas.yview_moveto((y + height - visible) / total)

    def _render_skill_menu(self) -> None:
        """卡片只用矢量图元；搜索与宽度变化时重排，悬停仅改两张卡片的颜色。"""
        if not self._menu_open:
            return
        p = self.palette
        canvas = self.skill_canvas
        width = canvas.winfo_width()
        if width <= 1:
            width = self.width - 60
        width = max(200, width)
        query = self.skill_query.get().strip().casefold()
        top = self.story_row.winfo_y() + self.story_row.winfo_height() + 7
        search_height = self.skill_search.master.winfo_reqheight()
        limit = max(72, min(300, self.bottom.winfo_y() - top - search_height - 22))
        key = (width, query, self.skill_id, limit)
        if key == self._menu_render_key:
            return
        self._menu_render_key = key
        canvas.delete("all")
        self._menu_photos.clear()
        self._menu_cards.clear()
        title_font = self._font(10, True)
        hint_font = self._font(8)
        rows: list[tuple[str, str, str, str]] = [("", "普通对话", "询问软件用法，或自由讨论创作想法。", "")]
        rows += [(i, n, h, m) for i, n, h, m in self.skills] or [
            ("longstory", "长篇剧情模式故事", "", "长篇剧情模块")]
        rows = [row for row in rows if not query or query in " ".join(row[1:]).casefold()]
        self._menu_rows = [row[0] for row in rows]
        if self._menu_focus not in self._menu_rows:
            self._menu_focus = self.skill_id if self.skill_id in self._menu_rows else self._menu_rows[0] if rows else None
        y = 3
        bottoms: list[int] = []
        for skill_id, name, hint, module in rows:
            active = (skill_id == self.skill_id) if skill_id else not self.skill_id
            title = _ellipsize(name, title_font, width - 48)
            description = f"{module} · {hint}" if module else hint
            lines = _wrap_text(description, hint_font, width - 32).split("\n") if description else []
            hint_text = "\n".join(lines[:2])
            if len(lines) > 2:
                hint_text = "\n".join([lines[0], _ellipsize(lines[1] + "…", hint_font, width - 32)])
            hint_lines = hint_text.split("\n") if hint_text else []
            line_height = hint_font.metrics("linespace") + 2
            block_h = 36 + len(hint_lines) * line_height + 8
            card_w = width - 6
            card_fill = p["selected"] if active else p["chip"]
            card_line = p["accent"] if active else p["border"]
            tag = f"sk{skill_id}"
            background = _canvas_card(canvas, 3, y, card_w, block_h,
                                      fill=card_fill, outline=card_line, width=1, tags=(tag,))
            self._menu_cards[skill_id] = (background, y, block_h)
            canvas.create_text(15, y + 9, text=title, anchor="nw",
                               fill=p["accent"] if active else p["text"], font=title_font,
                               tags=(tag,))
            if active:
                canvas.create_line(width-28, y+18, width-24, y+22, width-17, y+14,
                                   fill=p["accent"], width=2, tags=(tag,))
            if hint_text:
                canvas.create_text(15, y + 32, text=hint_text, anchor="nw",
                                   fill=p["muted"], font=hint_font, tags=(tag,))
            y += block_h + 6
            bottoms.append(y)                     # 这张卡片的底边
        self._menu_bottoms = bottoms              # 每张卡片的底边（测试/排查用）
        if not rows:
            canvas.create_text(width/2, 35, text="没有匹配的 skill，换个关键词试试。",
                               fill=p["muted"], font=hint_font)
            y = 72
        canvas.configure(scrollregion=(0, 0, width, y + 4))
        fits = [bottom for bottom in bottoms if bottom <= limit]
        target = int(max(fits) if fits else min(limit, y + 4))
        if int(canvas.cget("height")) != target:
            canvas.configure(height=target)
        self.skill_menu.place(x=18, y=top, width=self.width-36,
                              height=target+search_height+21)
        for skill_id, *_rest in rows:
            tag = f"sk{skill_id}"
            canvas.tag_bind(tag, "<ButtonRelease-1>",
                            lambda _event, sid=skill_id: self._pick_skill(sid))
            canvas.tag_bind(tag, "<Enter>", lambda _event, sid=skill_id: (
                canvas.configure(cursor="hand2"), self._hover_skill(sid)))
            canvas.tag_bind(tag, "<Leave>", lambda _event: canvas.configure(cursor=""))
        canvas.yview_moveto(0)

    def _pick_skill(self, skill_id: str) -> None:
        self._toggle_skill_menu(False)
        if skill_id == self.skill_id:
            self.focus_input()
            return
        if self.on_skill is not None:
            self.on_skill(skill_id)
        else:
            self.set_active_skill(skill_id)

    def set_active_skill(self, skill_id: str) -> None:
        """更新当前技能；skill_id 为空表示普通对话。"""
        self.skill_id = skill_id or ""
        self.story_button.set_text(self._bar_text())
        self.story_button.set_selected(bool(self.skill_id))
        if self._menu_open:
            self._render_skill_menu()

    def set_story_active(self, active: bool) -> None:
        """旧接口保留（其它代码还在用它开关「长篇剧情模式故事」）。"""
        self.set_active_skill("longstory" if active else "")

    def _show_messages(self) -> None:
        self.hero.place_forget()
        if not self.text.winfo_manager():
            self.text.pack(fill="both", expand=True)

    def add_message(self, role: str, message: str, when: str = "") -> None:
        self._messages.append((role, message, when or time.strftime("%H:%M")))
        self._messages = self._messages[-40:]
        # 来新消息＝回到跟随状态（用户之前翻上去看历史，也会因为新消息自动回到底部）
        self._stick_to_bottom = True
        self._show_messages()
        self._render_messages()

    def _font(self, size: int, bold: bool = False) -> tkfont.Font:
        key = (size, bold)
        if key not in self._fonts:
            self._fonts[key] = tkfont.Font(family="Microsoft YaHei UI", size=size,
                                           weight="bold" if bold else "normal")
        return self._fonts[key]

    def _render_messages(self) -> None:
        """把整段对话重写进只读 Text（可拖选/复制），用户气泡烘成图片插进来。

        间距按"聊天软件"的节奏来（参考用户给的样例）：
          正文行高 26px（字体 20 + spacing1 6）、左右页边距 14px、顶部留白 16px；
          用户消息下面跟一行时间（右对齐小字），用户气泡与 AI 回复之间留 ~40px；
          AI 回复与下一条消息之间再留 12px。
        """
        p = self.palette
        self.text.configure(state="normal")
        self.text.delete("1.0", "end")
        self._message_photos.clear()
        self._copy_tags.clear()
        self._blocks.clear()
        width = self._view_width
        font = self._font(10)
        small = self._font(8)
        side = 14
        # 行距 = 字体行高(约 20) + spacing1(6) = 26px；spacing1 在行框内部，
        # 所以上下行框是紧挨着的 —— 拖选时是一整条连续窄带，不会一段一段断开。
        self.text.tag_configure("body", font=font, foreground=p["text"], justify="left",
                                lmargin1=side, lmargin2=side, rmargin=side,
                                spacing1=6, spacing2=0, spacing3=0)
        self.text.tag_configure("bubble", justify="right", rmargin=side, spacing1=18)
        self.text.tag_configure("time", font=small, foreground=p["muted"], justify="right",
                                rmargin=side, spacing1=2, spacing3=10)
        self.text.tag_configure("think", font=font, foreground=p["muted"],
                                lmargin1=side, lmargin2=side, spacing1=10)
        # 自己画选区：Tk 自带的 sel 会把"换行符"也涂满到行尾（用户实测：行右边多出一块高亮），
        # 所以选中的字符用自定义标签上底，换行不涂。
        self.text.tag_configure("picksel", background=p["selection_bg"],
                                foreground=p["selection_text"])
        # 留 12px 余量：宁可提前换行，也别让 Tk 再对我们的行做二次换行
        # （二次换行会按空格断，正好可能把 "API Key" 拆开）
        usable = max(150, width - side * 2 - 12)
        for index, (role, message, when) in enumerate(self._messages):
            if role == "user":
                # 用户消息烘成一张气泡图片：三个大圆角 + 右下角偏直（像聊天软件的尾巴）
                photo = _user_bubble(message, p["user"], p["text"], max(140, usable - 90),
                                     container_width=max(140, usable))
                self._message_photos.append(photo)
                self.text.insert("end", "\n", "bubble")
                self.text.image_create("end-1c", image=photo, padx=0, pady=2)
                if when:
                    self.text.insert("end", "\n" + when + "\n", "time")
                continue
            text = _wrap_text(message, font, usable)
            block_start = self.text.index("end-1c")
            self.text.insert("end", text + "\n", "body")
            # 区间取到"最后一个字符"，不含那个换行 —— 否则拖选到末尾时高亮会拖到下一行（看着像选了空白）
            self._blocks.append((block_start, self.text.index("end-1c -1c")))
            copy_tag = f"copy{index}"
            self.text.tag_configure(copy_tag, font=self._font(11), foreground=p["muted"],
                                    lmargin1=side, lmargin2=side,
                                    # spacing1 与正文行距里的那 6px 相同 → 图标与正文"等距"
                                    spacing1=6, spacing3=16)
            self.text.insert("end", "⧉\n", copy_tag)
            self._copy_tags[copy_tag] = (copy_tag, message)
            self.text.tag_bind(copy_tag, "<Button-1>",
                               lambda _event, tag=copy_tag: self._copy_message(tag))
            self.text.tag_bind(copy_tag, "<Enter>", lambda _event, tag=copy_tag: (
                self.text.configure(cursor="hand2"),
                self.text.tag_configure(tag, foreground=p["text"])))
            self.text.tag_bind(copy_tag, "<Leave>", lambda _event, tag=copy_tag: (
                self.text.configure(cursor=""),
                self.text.tag_configure(tag, foreground=p["muted"])))
        if self._busy:
            self.text.insert("end", "✦  小数正在思考\n", "think")
        self.text.configure(state="disabled")
        self._update_scroll()

    # ---------------------------------------------------------------- 按消息夹住选区
    def _clear_selection(self) -> None:
        self.text.tag_remove("picksel", "1.0", "end")
        self.text.tag_remove("sel", "1.0", "end")

    def _apply_selection(self, first: str, last: str) -> None:
        """只给"真实字符"上高亮：整段上标签后，把范围内每一行的换行符单独去掉。"""
        self._clear_selection()
        if self.text.compare(first, ">=", last):
            return
        self.text.tag_add("picksel", first, last)
        # Tk 里"换行符被选中"会把高亮一直画到行尾（用户实测：行右边多出一块方框），
        # 所以把范围内每行末尾的那个换行从高亮里摘掉（只遍历行，不遍历字符，拖起来不卡）。
        first_line = int(self.text.index(first).split(".")[0])
        last_line = int(self.text.index(last).split(".")[0])
        for number in range(first_line, last_line + 1):
            mark = f"{number}.end"
            if (self.text.compare(mark, ">=", first)
                    and self.text.compare(mark, "<", last)):
                self.text.tag_remove("picksel", mark, f"{mark} +1c")

    def _copy_selection(self, _event: tk.Event | None = None) -> str:
        """Ctrl+C：复制我们自己的高亮区（含换行，粘出去就是原文）。"""
        ranges = self.text.tag_ranges("picksel") or self.text.tag_ranges("sel")
        if not ranges:
            return "break"
        payload = self.text.get(ranges[0], ranges[-1])
        self.window.clipboard_clear()
        self.window.clipboard_append(payload)
        self.window.update()
        return "break"

    def _select_all(self, _event: tk.Event | None = None) -> str:
        self._apply_selection("1.0", "end-1c")
        return "break"

    def _block_for(self, index: str) -> tuple[str, str] | None:
        for start, end in self._blocks:
            if (self.text.compare(index, ">=", start)
                    and self.text.compare(index, "<=", end)):
                return start, end
        return None

    def _on_text_press(self, event: tk.Event) -> str | None:
        """点下去时记住"这条消息"的区间；点在用户气泡图片上则不产生选区。"""
        self._sel_anchor = None
        try:
            index = self.text.index("@%d,%d" % (event.x, event.y))
        except tk.TclError:
            return None
        block = self._block_for(index)
        if block is None:
            self._clear_selection()
            return "break"
        self._sel_anchor = (index, block)
        return None

    def _on_text_drag(self, event: tk.Event) -> str | None:
        """拖选时把选区夹在这条消息内部（不跨对话、不选到气泡图片）。"""
        if self._sel_anchor is None:
            # 起点不在可选消息里（空白处/气泡上）：吞掉拖动，别让 Tk 用上次的锚点继续拉，
            # 否则会把下面的空白整片框进去（用户实测反馈）。
            self._clear_selection()
            return "break"
        anchor, (start, end) = self._sel_anchor
        try:
            current = self.text.index("@%d,%d" % (event.x, event.y))
        except tk.TclError:
            return None
        first, last = ((anchor, current) if self.text.compare(anchor, "<=", current)
                       else (current, anchor))
        if self.text.compare(first, "<", start):
            first = start
        if self.text.compare(last, ">", end):
            last = end
        self._apply_selection(first, last)
        return "break"

    def _copy_message(self, tag: str) -> None:
        entry = self._copy_tags.get(tag)
        if not entry:
            return
        _, message = entry
        self.window.clipboard_clear()
        self.window.clipboard_append(message)
        self.window.update()
        # 把这一行图标换成"✓ 已复制"，1.2 秒后换回来（Text 里改字要临时解禁）
        try:
            ranges = self.text.tag_ranges(tag)
            if not ranges:
                return
            self.text.configure(state="normal")
            self.text.delete(ranges[0], ranges[1])
            self.text.insert(ranges[0], "✓ 已复制\n", tag)
        except tk.TclError:
            return
        finally:
            self.text.configure(state="disabled")

        def restore() -> None:
            try:
                ranges = self.text.tag_ranges(tag)
                if not ranges:
                    return
                self.text.configure(state="normal")
                self.text.delete(ranges[0], ranges[1])
                self.text.insert(ranges[0], "⧉\n", tag)
                self.text.configure(state="disabled")
            except tk.TclError:
                pass

        self.window.after(1200, restore)

    def _animate_thinking(self) -> None:
        if not self._busy:
            return
        ranges = self.text.tag_ranges("think")
        if ranges:
            self.thinking_tick += 1
            try:
                self.text.configure(state="normal")
                self.text.delete(ranges[0], ranges[1])
                self.text.insert(ranges[0],
                                 "✦  小数正在思考" + "·" * (self.thinking_tick % 4) + "\n",
                                 "think")
                self.text.configure(state="disabled")
            except tk.TclError:
                return
        self.window.after(340, self._animate_thinking)

    def set_busy(self, busy: bool) -> None:
        self.send_button.set_text("思考中" if busy else "发送 ↑")
        was_busy = self._busy
        self._busy = bool(busy)
        self._update_send_state()
        if busy:
            self._show_messages()
            self._stick_to_bottom = True
        self._render_messages()
        if self._busy and not was_busy:
            self.window.after(340, self._animate_thinking)

    def reset_conversation(self) -> None:
        self._toggle_skill_menu(False)
        self.set_busy(False)
        self._messages.clear()
        self._render_messages()
        self.text.pack_forget()
        self.hero.place(relx=0.5, rely=0.48, anchor="center")
        self.set_story_active(False)
        self.clear_draft()
        self.text.yview_moveto(0)

    def focus_input(self) -> None:
        self.input_box.focus_set()
