"""小数：随软件启动的桌面精灵与独立聊天窗。"""
from __future__ import annotations

import ctypes
import json
import os
import queue
import random
import sys
import threading
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


# 便携 Python 的 Tk 标准库和 Tcl 资源随整合包附带。
RUNTIME = Path(sys.executable).resolve().parent
sys.path.insert(0, str(RUNTIME / "Lib"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ["TCL_LIBRARY"] = str(RUNTIME / "tcl" / "tcl8.6")
os.environ["TK_LIBRARY"] = str(RUNTIME / "tcl" / "tk8.6")

import tkinter as tk  # noqa: E402
from PIL import Image, ImageDraw, ImageFont, ImageTk  # noqa: E402
from xiaoshu_chat_ui import ChatPanel  # noqa: E402
from xiaoshu_visual import LayeredPet  # noqa: E402


BASE = "http://127.0.0.1:8765"
STARTUP_GREETING = "嗨！我是小数，隐掉页面挂机创作时，我会帮你盯着进度哦"
GREETINGS = (
    "有什么想法都可以告诉小数。", "今天创作点什么呢？", "去忙吧，任务挂着就好，我会提醒你。",
    "灵感来了就点我一下。", "想写故事？小数在这里。", "正在等你的下一个好点子。",
    "先喝口水，创作慢慢来。", "视频任务交给队列，我帮你留意。", "要不要试试长篇剧情模式？",
    "一句话也能开始一个故事。", "有疑问就问我呀。", "素材准备好了，随时可以继续。",
    "忙别的也没关系，完成了我会叫你。", "来聊聊你的新作品吧。", "需要文案灵感，我可以帮忙。",
)
FAQ = (
    ("生成中能切换模块吗？", "可以。生成队列汇总全软件正在运行和排队的任务。切换模块不会取消任务；小数会留意完成提醒。"),
    ("批量生图怎么开始？", "在「批量生图」新建项目，填写提示词、选择比例与数量。需要参考图时先上传，再点击生成。结果会保存在项目里。"),
    ("长篇剧情怎么描述段数？", "说清总时长、段数、单段时长和故事大意，例如「90 秒，9 段，每段 10 秒」。点击上方「长篇剧情模式故事 skill」可以先写角色设定提示词和分段剧本。"),
    ("模型和 API Key 在哪里设置？", "打开软件右上角「设置」→「服务与模型设置」，选择 RunningHub 站点，填写当前站点的 API Key，并设置文本模型。小数聊天会使用这里的文本模型。"),
    ("生成队列有什么用？", "所有模块的运行和排队任务会汇总在生成队列。你可以查看进度、切换页面继续工作，或按需取消任务。"),
    ("不同步数有什么影响吗？",
     "目前一采和二采都提供 4 步、6 步，共用新版加速 LoRA，切换步数不用更换 LoRA。\n"
     "默认是一采 6 步＋二采 4 步。普通剧情可以先用默认组合；武戏打斗或复杂动作可以尝试 6＋6。\n"
     "开启 SelfLift 二采时，先完成一采，再提升分辨率继续二采；关闭二采时使用普通采样器，只运行一采。步数以面板的一采、二采设置为准。\n"
     "4 步通常更快，6 步通常更耗时。画面效果还取决于提示词、参考素材、分辨率和 LoRA 参数，增加步数不保证每个镜头都更好。建议先对比一小段，再选择合适的组合。"),
)
THEMES = {
    "dark": {
        "bg": "#0e1117", "surface": "#171c25", "composer": "#10151d",
        "chip": "#191f29", "hover_chip": "#242c3a",
        "hover_border": "#8794ff", "hover_text": "#e3e9f2",
        "selected": "#20263d", "text": "#e3e9f2", "muted": "#8b98ac",
        "border": "#303847", "accent": "#8794ff", "action": "#5864ee",
        "accent_text": "#ffffff", "danger": "#f28b96",
        "selection_bg": "#41444b", "selection_text": "#f3f4f6",
        "user": "#20263d", "assistant": "#171c25",
    },
    "light": {
        "bg": "#f2f5f8", "surface": "#ffffff", "composer": "#ffffff",
        "chip": "#ffffff", "hover_chip": "#edf0f7",
        "hover_border": "#4f5bd5", "hover_text": "#243247",
        "selected": "#edf0ff", "text": "#243247", "muted": "#62748b",
        "border": "#d2dbe5", "accent": "#4f5bd5", "action": "#5864ee",
        "accent_text": "#ffffff", "danger": "#b84253",
        "selection_bg": "#d8dadd", "selection_text": "#243247",
        "user": "#edf0ff", "assistant": "#ffffff",
    },
}

DISPLAY_MODULE_NAMES = {
    "基础生图": "批量生图",
    "基础视频": "批量多模块生视频",
}


MENU_KEY = "#ff00ff"


def _menu_image(labels: tuple[str, str], hover: int,
                palette: dict[str, str]) -> ImageTk.PhotoImage:
    scale, width, height = 2, 144, 84
    image = Image.new("RGBA", (width * scale, height * scale))
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((1, 1, width * scale - 2, height * scale - 5 * scale),
                           radius=12 * scale, fill=palette["surface"],
                           outline=palette["border"], width=scale)
    font_path = Path("C:/Windows/Fonts/msyh.ttc")
    font = (ImageFont.truetype(str(font_path), 10 * scale)
            if font_path.is_file() else ImageFont.load_default())
    for index, label in enumerate(labels):
        y0, y1 = (8 + index * 34) * scale, (38 + index * 34) * scale
        if hover == index:
            draw.rounded_rectangle((6 * scale, y0, 138 * scale, y1),
                                   radius=7 * scale, fill=palette["hover_chip"])
        color = palette["danger"] if index else palette["accent"]
        if index == 0:
            draw.arc((17 * scale, y0 + 7 * scale, 27 * scale, y0 + 17 * scale),
                     180, 360, fill=color, width=2 * scale)
            draw.rounded_rectangle((15 * scale, y0 + 13 * scale, 29 * scale,
                                    y0 + 24 * scale), radius=2 * scale,
                                   outline=color, width=scale)
        else:
            draw.line([(20 * scale, y0 + 7 * scale), (15 * scale, y0 + 7 * scale),
                       (15 * scale, y0 + 24 * scale), (20 * scale, y0 + 24 * scale)],
                      fill=color, width=scale)
            draw.line((22 * scale, y0 + 15 * scale, 31 * scale, y0 + 15 * scale),
                      fill=color, width=scale)
            draw.line([(27 * scale, y0 + 11 * scale), (31 * scale, y0 + 15 * scale),
                       (27 * scale, y0 + 19 * scale)], fill=color, width=scale)
        box = draw.textbbox((0, 0), label, font=font)
        draw.text((40 * scale - box[0],
                   (y0 + y1 - (box[3] - box[1])) / 2 - box[1]),
                  label, font=font, fill=color if index else palette["text"])
    rendered = Image.new("RGBA", image.size, palette["surface"])
    rendered.alpha_composite(image)
    small = rendered.convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
    edge = image.getchannel("A").resize((width, height), Image.Resampling.LANCZOS)
    edge = edge.point(lambda value: 255 if value >= 42 else 0)
    key = Image.new("RGB", (width, height), (255, 0, 255))
    return ImageTk.PhotoImage(Image.composite(small, key, edge))


def request_json(path: str, body: dict | None = None, timeout: int = 5) -> dict:
    data = json.dumps(body, ensure_ascii=False).encode("utf-8") if body is not None else None
    request = Request(BASE + path, data=data,
                      headers={"Content-Type": "application/json"} if data else {},
                      method="POST" if data else "GET")
    try:
        with urlopen(request, timeout=timeout) as response:
            return json.load(response)
    except HTTPError as exc:
        try:
            message = json.load(exc).get("detail")
        except Exception:
            message = None
        raise RuntimeError(str(message or f"请求失败 ({exc.code})")) from exc
    except URLError as exc:
        raise RuntimeError("软件服务暂时无法连接，请稍后重试") from exc


def parent_alive(pid: int) -> bool:
    if pid <= 0:
        return True
    kernel = ctypes.windll.kernel32
    handle = kernel.OpenProcess(0x1000, False, pid)
    if not handle:
        return False
    code = ctypes.c_ulong()
    ok = kernel.GetExitCodeProcess(handle, ctypes.byref(code))
    kernel.CloseHandle(handle)
    return bool(ok and code.value == 259)


class Xiaoshu:
    def __init__(self, parent_pid: int) -> None:
        self.parent_pid = parent_pid
        self.root = tk.Tk()
        self.root.withdraw()
        self.events: queue.Queue[tuple[str, object]] = queue.Queue()
        self.pet = LayeredPet(
            lambda: self.events.put(("open_chat", None)),
            lambda x, y: self.events.put(("context", (x, y))),
        )
        self.theme = "dark"
        self.chat: ChatPanel | None = None
        self.prepared_chat: ChatPanel | None = None
        self.opening_chat = False
        self.menu_window: tk.Toplevel | None = None
        self.mode = "normal"
        self.skill_id = ""
        self.skills: list[tuple[str, str, str]] = []
        self.history: list[dict[str, str]] = []
        self.transcript: list[tuple[str, str, str]] = []
        self.conversation_id = 0
        self.busy = False
        self.closed = False
        self.locked = False
        self.seen: dict[str, str] | None = None
        threading.Thread(target=self._poll_activities, daemon=True).start()
        self.root.after(180, self._drain_events)
        self.root.after(3000, self._check_parent)
        self.root.after(1100, lambda: self.say(STARTUP_GREETING))
        self.root.after(1600, self._prepare_chat)
        self.root.after(120000, self._greet)

    def say(self, message: str, duration: int = 8000) -> None:
        if not self.closed:
            self.pet.say(message)

    def _greet(self) -> None:
        if not self.chat and not self.opening_chat and not self.closed:
            self.say(random.choice(GREETINGS))
        if not self.closed:
            self.root.after(random.randint(115000, 140000), self._greet)

    def _poll_activities(self) -> None:
        while not self.closed:
            try:
                self.events.put(("activities", request_json("/api/xiaoshu/activities", timeout=4)))
            except Exception:
                pass
            for _ in range(50):
                if self.closed:
                    return
                time.sleep(0.1)

    def _drain_events(self) -> None:
        while True:
            try:
                kind, payload = self.events.get_nowait()
            except queue.Empty:
                break
            if kind == "open_chat":
                self.open_chat()
            elif kind == "context":
                x, y = payload
                self._show_context_menu(x, y)
            elif kind == "activities":
                self._activities(payload)
            elif kind == "answer":
                conversation_id, answer, failed = payload
                if conversation_id != self.conversation_id:
                    continue
                self.busy = False
                if self.chat:
                    self.chat.set_busy(False)
                self._append("assistant", answer)
                if not failed:
                    self.history.append({"role": "assistant", "content": answer})
                    self.history = self.history[-8:]
                elif self.history and self.history[-1]["role"] == "user":
                    self.history.pop()
        if not self.closed:
            self.root.after(180, self._drain_events)

    def _activities(self, payload: object) -> None:
        if not isinstance(payload, dict):
            return
        theme = payload.get("theme")
        if theme in THEMES and theme != self.theme:
            self._set_theme(theme)
        items = payload.get("items")
        if not isinstance(items, list):
            return
        self.pet.set_low_power(any(isinstance(row, dict) and row.get("status") in
                                   ("queued", "running") for row in items))
        current = {str(row.get("id")): str(row.get("status"))
                   for row in items if isinstance(row, dict)}
        if self.seen is None:
            self.seen = current
            return
        for row in items:
            if not isinstance(row, dict):
                continue
            previous = self.seen.get(str(row.get("id")))
            if row.get("status") == "complete" and previous != "complete":
                source = str(row.get("module") or "创作")
                if source == "无限画布":
                    name = str(row.get("canvas_name") or "未命名画布")
                    node = str(row.get("node_name") or "生成任务")
                    self.say(f"画布「{name}」的「{node}」好啦！", 10000)
                    continue
                module = DISPLAY_MODULE_NAMES.get(source, source)
                suffix = "" if module == "批量多模块生视频" else "模块"
                self.say(f"{module}{suffix}有一个项目好啦！", 10000)
        self.seen.update(current)
        if len(self.seen) > 3000:
            self.seen = current

    def _set_theme(self, theme: str) -> None:
        self._dismiss_context_menu()
        draft = self.chat.get_draft() if self.chat else ""
        had_chat = self.chat is not None
        self.close_chat(animate=False)
        if self.prepared_chat:
            self.prepared_chat.close(animate=False)
            self.prepared_chat = None
        self.theme = theme
        if had_chat:
            self.open_chat(animate=False)
            if self.chat and draft:
                self.chat.set_draft(draft)
        else:
            self.root.after(100, self._prepare_chat)

    def _prepare_chat(self) -> None:
        if self.closed or self.chat or self.prepared_chat or self.opening_chat:
            return
        self.load_skills()
        self.prepared_chat = ChatPanel(
            self.root, self.pet, THEMES[self.theme], FAQ,
            on_close=self.close_chat,
            on_new=self.new_conversation,
            on_story=self.toggle_skill,
            on_faq=self.answer_faq,
            on_send=self.send,
            defer_show=True,
            skills=self.skills,
            on_skill=self.select_skill,
        )

    def load_skills(self) -> None:
        """拉取小数的 skill 列表；拉不到就退化成只剩「长篇剧情模式故事」。"""
        try:
            data = request_json("/api/xiaoshu/skills", timeout=4)
            items = []
            for item in data.get("skills") or []:
                if isinstance(item, dict) and item.get("id"):
                    items.append((str(item["id"]), str(item.get("name") or item["id"]),
                                  str(item.get("hint") or ""), str(item.get("module") or "")))
            if items:
                self.skills = items
                return
        except Exception:  # noqa: BLE001 - 后端没起来也不该让精灵挂掉
            pass
        if not self.skills:
            self.skills = [("longstory", "长篇剧情模式故事",
                            "请描述故事和分段，例如：90秒、9段、每段10秒；外星人与亚洲女孩在草原上探讨人类起源。请写脚本。",
                            "长篇剧情模块")]

    def _check_parent(self) -> None:
        if not parent_alive(self.parent_pid):
            self.exit()
            return
        self.root.after(3000, self._check_parent)

    def open_chat(self, animate: bool = True) -> None:
        self.pet.hide_bubble()
        if self.opening_chat:
            return
        if self.chat:
            self.chat.window.lift()
            self.chat.focus_input()
            return
        self.opening_chat = True
        try:
            panel = self.prepared_chat
            self.prepared_chat = None
            if panel is None:
                self.load_skills()
                panel = ChatPanel(
                    self.root, self.pet, THEMES[self.theme], FAQ,
                    on_close=self.close_chat,
                    on_new=self.new_conversation,
                    on_story=self.toggle_skill,
                    on_faq=self.answer_faq,
                    on_send=self.send,
                    defer_show=True,
                    skills=self.skills,
                    on_skill=self.select_skill,
                )
            self.chat = panel
            panel.set_active_skill(self.skill_id)
            for entry in self.transcript:
                # 兼容旧的二元组（role, message），新的是（role, message, 时间）
                role, message = entry[0], entry[1]
                when = entry[2] if len(entry) > 2 else ""
                panel.add_message(role, message, when)
            if self.busy:
                panel.set_busy(True)
            panel.show(animate=animate)
        finally:
            self.opening_chat = False

    def close_chat(self, animate: bool = True) -> None:
        if self.chat:
            panel = self.chat
            self.chat = None
            panel.close(animate=animate)
            if not self.closed:
                self.root.after(250, self._prepare_chat)

    def new_conversation(self) -> None:
        self.conversation_id += 1
        self.history.clear()
        self.transcript.clear()
        self.mode = "normal"
        self.skill_id = ""
        self.busy = False
        if self.chat:
            self.chat.reset_conversation()

    def _show_context_menu(self, x: int, y: int) -> None:
        if self.closed:
            return
        self._dismiss_context_menu()
        menu = tk.Toplevel(self.root)
        self.menu_window = menu
        menu.withdraw()
        menu.overrideredirect(True)
        menu.attributes("-topmost", True)
        menu.configure(bg=MENU_KEY)
        menu.attributes("-transparentcolor", MENU_KEY)
        width, height = 144, 84
        menu.geometry(f"{width}x{height}+{max(4, min(self.pet.screen_w - width - 4, x))}"
                      f"+{max(4, min(self.pet.screen_h - height - 4, y))}")
        canvas = tk.Canvas(menu, width=width, height=height, bg=MENU_KEY,
                           bd=0, highlightthickness=0, cursor="hand2")
        canvas.pack()
        labels = ("解锁小数" if self.locked else "锁定小数", "退出小数")
        photos = [_menu_image(labels, hover, THEMES[self.theme]) for hover in (-1, 0, 1)]
        menu.photos = photos
        image_id = canvas.create_image(0, 0, image=photos[0], anchor="nw")
        hovered = [-1]

        def row_at(y: int) -> int:
            return 0 if 8 <= y < 38 else 1 if 42 <= y < 72 else -1

        def move(event: tk.Event) -> None:
            row = row_at(event.y)
            if row != hovered[0]:
                hovered[0] = row
                canvas.itemconfigure(image_id, image=photos[row + 1])

        def choose(row: int) -> str:
            self._dismiss_context_menu()
            if row == 0:
                self.toggle_lock()
            elif row == 1:
                self.exit()
            return "break"

        def select(event: tk.Event) -> str:
            return choose(row_at(event.y))

        def navigate(step: int) -> str:
            hovered[0] = (0 if step > 0 else 1) if hovered[0] < 0 else (hovered[0] + step) % 2
            canvas.itemconfigure(image_id, image=photos[hovered[0] + 1])
            return "break"

        canvas.bind("<Motion>", move)
        def leave(_event: tk.Event) -> None:
            hovered[0] = -1
            canvas.itemconfigure(image_id, image=photos[0])

        canvas.bind("<Leave>", leave)
        canvas.bind("<Button-1>", select)
        menu.bind("<Escape>", lambda _event: self._dismiss_context_menu())
        menu.bind("<Down>", lambda _event: navigate(1))
        menu.bind("<Up>", lambda _event: navigate(-1))
        menu.bind("<Return>", lambda _event: choose(max(0, hovered[0])))
        menu.bind("<Button-1>", lambda _event: self._dismiss_context_menu())
        menu.bind("<FocusOut>", lambda _event: self.root.after(20,
                  lambda: self._dismiss_context_menu(menu)))
        menu.update_idletasks()
        menu.deiconify()
        menu.focus_force()
        menu.grab_set()

    def _dismiss_context_menu(self, expected: tk.Toplevel | None = None) -> None:
        if expected is not None and self.menu_window is not expected:
            return
        menu = self.menu_window
        self.menu_window = None
        if menu and menu.winfo_exists():
            if menu.grab_current() == menu:
                menu.grab_release()
            menu.destroy()

    def toggle_lock(self) -> None:
        self.locked = not self.locked
        self.pet.set_locked(self.locked)
        self.say("小数已锁定，右键可解锁。" if self.locked else "小数已解锁，可以继续拖动啦。")

    def _append(self, role: str, message: str) -> None:
        when = time.strftime("%H:%M")
        self.transcript.append((role, message, when))
        self.transcript = self.transcript[-40:]
        if self.chat:
            self.chat.add_message(role, message, when)

    def answer_faq(self, question: str, answer: str) -> None:
        if self.busy:
            return
        self._append("user", question)
        self.history.append({"role": "user", "content": question})
        self.busy = True
        conversation_id = self.conversation_id
        if self.chat:
            self.chat.set_busy(True)

        def reply() -> None:
            if self.closed or conversation_id != self.conversation_id:
                return
            self.busy = False
            if self.chat:
                self.chat.set_busy(False)
            self._append("assistant", answer)
            self.history.append({"role": "assistant", "content": answer})
            self.history = self.history[-8:]

        self.root.after(950, reply)

    def toggle_skill(self) -> None:
        """点击当前技能，展开或收起选择列表。"""
        if self.chat:
            self.chat.toggle_skill_menu()

    def select_skill(self, skill_id: str) -> None:
        """切换 skill：更新蓝条、写下这一步该干什么（引导语）。"""
        self.skill_id = skill_id or ""
        # 长篇剧情仍走后端的 story 模式（老路径，行为不变）；其它 skill 由后端按 id 加载规则。
        self.mode = "story" if self.skill_id == "longstory" else "normal"
        if self.chat:
            self.chat.set_active_skill(self.skill_id)
        if not self.skill_id:
            self._append("assistant", "已关闭 skill，回到普通对话。")
        else:
            name = next((n for i, n, _h, _m in self.skills if i == self.skill_id), self.skill_id)
            hint = next((h for i, _n, h, _m in self.skills if i == self.skill_id), "")
            module = next((m for i, _n, _h, m in self.skills if i == self.skill_id), "")
            text = f"「{name}」已开启。" + (
                hint or "把你的想法直接告诉小数，它会按这个 skill 的规则写成可粘贴的提示词。")
            if not module:
                # 非"模块专用"的 skill：补一句收尾，告诉用户拿去软件里怎么用
                text += "记得使用时，在软件里点击转成 MiniMax 官方格式哦。"
            self._append("assistant", text)
        if self.chat:
            self.chat.focus_input()

    def send(self) -> None:
        if not self.chat:
            return
        if self.busy:
            # 上一条还在写：给个明确反馈，别让用户以为"点了发送没反应"
            self._append("assistant", "小数还在写上一条，等它答完再发下一条哦。")
            return
        message = self.chat.get_draft().strip()
        if not message:
            return
        if len(message) > 2400:
            self._append("assistant", "这次输入有点长，请控制在 2400 字以内。")
            return
        self.chat.clear_draft()
        self._append("user", message)
        history = self.history[-8:]
        self.history.append({"role": "user", "content": message})
        self.busy = True
        self.chat.set_busy(True)
        mode = self.mode
        skill = self.skill_id
        conversation_id = self.conversation_id

        def worker() -> None:
            try:
                answer = request_json("/api/xiaoshu/chat",
                                      {"message": message, "mode": mode,
                                       "skill": skill, "history": history},
                                      timeout=240)["answer"]
                self.events.put(("answer", (conversation_id, answer, False)))
            except Exception as exc:
                self.events.put(("answer", (conversation_id,
                                             f"这次没连上文本模型：{exc}", True)))
        threading.Thread(target=worker, daemon=True).start()

    def exit(self) -> None:
        if self.closed:
            return
        self.closed = True
        self._dismiss_context_menu()
        self.close_chat(animate=False)
        if self.prepared_chat:
            self.prepared_chat.close(animate=False)
            self.prepared_chat = None
        self.pet.stop()
        self.root.destroy()

    def run(self) -> None:
        self.root.mainloop()


if __name__ == "__main__":
    Xiaoshu(int(sys.argv[1]) if len(sys.argv) > 1 else 0).run()
