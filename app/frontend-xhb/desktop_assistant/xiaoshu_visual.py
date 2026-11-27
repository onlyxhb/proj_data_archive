"""小数的 Windows 逐像素透明动效窗；独立于浏览器和创作模块。"""
from __future__ import annotations

import ctypes
import math
import os
import queue
import random
import threading
import time
from ctypes import wintypes as w
from pathlib import Path
from typing import Callable

from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont, ImageOps


user32 = ctypes.windll.user32
gdi32 = ctypes.windll.gdi32
kernel32 = ctypes.windll.kernel32

WNDPROC = ctypes.WINFUNCTYPE(ctypes.c_ssize_t, w.HWND, w.UINT, w.WPARAM, w.LPARAM)


class WNDCLASSW(ctypes.Structure):
    _fields_ = [("style", w.UINT), ("lpfnWndProc", WNDPROC), ("cbClsExtra", ctypes.c_int),
                ("cbWndExtra", ctypes.c_int), ("hInstance", w.HINSTANCE), ("hIcon", w.HICON),
                ("hCursor", w.HANDLE), ("hbrBackground", w.HBRUSH),
                ("lpszMenuName", w.LPCWSTR), ("lpszClassName", w.LPCWSTR)]


class SIZE(ctypes.Structure):
    _fields_ = [("cx", ctypes.c_long), ("cy", ctypes.c_long)]


class BLENDFUNCTION(ctypes.Structure):
    _fields_ = [("BlendOp", ctypes.c_ubyte), ("BlendFlags", ctypes.c_ubyte),
                ("SourceConstantAlpha", ctypes.c_ubyte), ("AlphaFormat", ctypes.c_ubyte)]


class BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [("biSize", w.DWORD), ("biWidth", ctypes.c_long), ("biHeight", ctypes.c_long),
                ("biPlanes", w.WORD), ("biBitCount", w.WORD), ("biCompression", w.DWORD),
                ("biSizeImage", w.DWORD), ("biXPelsPerMeter", ctypes.c_long),
                ("biYPelsPerMeter", ctypes.c_long), ("biClrUsed", w.DWORD),
                ("biClrImportant", w.DWORD)]


class BITMAPINFO(ctypes.Structure):
    _fields_ = [("bmiHeader", BITMAPINFOHEADER), ("bmiColors", w.DWORD * 3)]


class TRACKMOUSEEVENT(ctypes.Structure):
    _fields_ = [("cbSize", w.DWORD), ("dwFlags", w.DWORD),
                ("hwndTrack", w.HWND), ("dwHoverTime", w.DWORD)]


user32.RegisterClassW.argtypes = [ctypes.POINTER(WNDCLASSW)]
user32.RegisterClassW.restype = w.ATOM
user32.CreateWindowExW.argtypes = [w.DWORD, w.LPCWSTR, w.LPCWSTR, w.DWORD,
                                    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                    w.HWND, w.HMENU, w.HINSTANCE, ctypes.c_void_p]
user32.CreateWindowExW.restype = w.HWND
user32.DefWindowProcW.argtypes = [w.HWND, w.UINT, w.WPARAM, w.LPARAM]
user32.DefWindowProcW.restype = ctypes.c_ssize_t
user32.UpdateLayeredWindow.argtypes = [w.HWND, w.HDC, ctypes.POINTER(w.POINT),
                                        ctypes.POINTER(SIZE), w.HDC, ctypes.POINTER(w.POINT),
                                        w.COLORREF, ctypes.POINTER(BLENDFUNCTION), w.DWORD]
user32.UpdateLayeredWindow.restype = w.BOOL
gdi32.CreateDIBSection.argtypes = [w.HDC, ctypes.POINTER(BITMAPINFO), w.UINT,
                                   ctypes.POINTER(ctypes.c_void_p), w.HANDLE, w.DWORD]
gdi32.CreateDIBSection.restype = w.HBITMAP
gdi32.CreateCompatibleDC.argtypes = [w.HDC]
gdi32.CreateCompatibleDC.restype = w.HDC
gdi32.SelectObject.argtypes = [w.HDC, w.HANDLE]
gdi32.SelectObject.restype = w.HANDLE
gdi32.DeleteObject.argtypes = [w.HANDLE]
gdi32.DeleteDC.argtypes = [w.HDC]
user32.GetDC.argtypes = [w.HWND]
user32.GetDC.restype = w.HDC
user32.ReleaseDC.argtypes = [w.HWND, w.HDC]
kernel32.GetModuleHandleW.argtypes = [w.LPCWSTR]
kernel32.GetModuleHandleW.restype = w.HINSTANCE
user32.ShowWindow.argtypes = [w.HWND, ctypes.c_int]
user32.DestroyWindow.argtypes = [w.HWND]
user32.SetCapture.argtypes = [w.HWND]
user32.GetCursorPos.argtypes = [ctypes.POINTER(w.POINT)]
user32.TrackMouseEvent.argtypes = [ctypes.POINTER(TRACKMOUSEEVENT)]

WS_EX_LAYERED = 0x00080000
WS_EX_TOPMOST = 0x00000008
WS_EX_TOOLWINDOW = 0x00000080
WS_EX_NOACTIVATE = 0x08000000
WS_EX_TRANSPARENT = 0x00000020
WS_POPUP = 0x80000000
SW_SHOWNOACTIVATE = 4
SW_HIDE = 0
ULW_ALPHA = 2


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    path = Path("C:/Windows/Fonts/msyhbd.ttc" if bold else "C:/Windows/Fonts/msyh.ttc")
    return ImageFont.truetype(str(path), size) if path.is_file() else ImageFont.load_default()


def _premultiplied_bgra(image: Image.Image) -> bytes:
    r, g, b, a = image.convert("RGBA").split()
    return Image.merge("RGBA", (ImageChops.multiply(r, a), ImageChops.multiply(g, a),
                                ImageChops.multiply(b, a), a)).tobytes("raw", "BGRA")


def _cloud_gradient() -> Image.Image:
    # 渐变只建一次；逐帧只替换流体轮廓的 alpha，避免在动画线程逐像素跑 Python。
    strip = Image.new("RGBA", (1, 192))
    colors = []
    for y in range(192):
        t = max(0, min(1, (y - 44) / 110))
        top, bottom = (218, 146, 255), (122, 153, 255)
        colors.append((*[round(top[i] * (1 - t) + bottom[i] * t)
                          for i in range(3)], 255))
    strip.putdata(colors)
    return strip.resize((192, 192))


_CLOUD_GRADIENT = _cloud_gradient()


class LayerSurface:
    def __init__(self, hwnd: int, width: int, height: int) -> None:
        self.hwnd = hwnd
        self.width = width
        self.height = height
        self.screen_dc = user32.GetDC(0)
        self.memory_dc = gdi32.CreateCompatibleDC(self.screen_dc)
        info = BITMAPINFO()
        info.bmiHeader = BITMAPINFOHEADER(ctypes.sizeof(BITMAPINFOHEADER), width, -height,
                                          1, 32, 0, width * height * 4, 0, 0, 0, 0)
        self.bits = ctypes.c_void_p()
        self.bitmap = gdi32.CreateDIBSection(self.screen_dc, ctypes.byref(info), 0,
                                              ctypes.byref(self.bits), None, 0)
        if not self.bitmap or not self.bits.value:
            raise OSError("小数透明窗的画布初始化失败")
        self.old_bitmap = gdi32.SelectObject(self.memory_dc, self.bitmap)

    def present(self, image: Image.Image, x: int, y: int,
                opacity: int = 255) -> None:
        data = _premultiplied_bgra(image)
        ctypes.memmove(self.bits, data, len(data))
        point, size, origin = w.POINT(x, y), SIZE(self.width, self.height), w.POINT(0, 0)
        blend = BLENDFUNCTION(0, 0, opacity, 1)
        if not user32.UpdateLayeredWindow(self.hwnd, self.screen_dc, ctypes.byref(point),
                                          ctypes.byref(size), self.memory_dc, ctypes.byref(origin),
                                          0, ctypes.byref(blend), ULW_ALPHA):
            raise OSError(f"小数透明窗绘制失败：{kernel32.GetLastError()}")

    def close(self) -> None:
        gdi32.SelectObject(self.memory_dc, self.old_bitmap)
        gdi32.DeleteObject(self.bitmap)
        gdi32.DeleteDC(self.memory_dc)
        user32.ReleaseDC(0, self.screen_dc)


def cloud_frame(phase: float, hover: bool,
                gaze: tuple[float, float] = (0, 0)) -> Image.Image:
    # 在原始轮廓外留 16px 透明余量，模糊光晕不再被窗口边界切成直线。
    size = 192
    mask = Image.new("L", (160, 160))
    draw = ImageDraw.Draw(mask)
    wave = math.sin(phase) * 3
    breath = math.sin(phase * 0.75) * 2
    draw.ellipse((30 - breath, 40 + wave, 116 + breath, 128 + wave), fill=255)
    draw.ellipse((15 - wave, 65 - breath, 82 - wave, 127 + breath), fill=255)
    draw.ellipse((75 + wave, 55 - breath, 145 + wave, 126 + breath), fill=255)
    draw.ellipse((55 - breath, 25 + wave, 115 + breath, 94 + wave), fill=255)
    mask = ImageOps.expand(mask, border=16, fill=0)
    outer = mask.filter(ImageFilter.GaussianBlur(16))
    glow = Image.new("RGBA", (size, size), (125, 92, 240, 0))
    glow.putalpha(outer.point(lambda v: int(v * (0.39 + 0.06 * math.sin(phase * 1.4)))))
    body_mask = mask.filter(ImageFilter.GaussianBlur(4.6))
    gradient = _CLOUD_GRADIENT.copy()
    gradient.putalpha(body_mask)
    image = Image.new("RGBA", (size, size))
    image.alpha_composite(glow)
    image.alpha_composite(gradient)
    face = ImageDraw.Draw(image, "RGBA")
    eye_y = 97 + int(math.sin(phase * 0.8) * 1.5) + round(gaze[1] * 3)
    for original_cx in (66, 94):
        cx = original_cx + 16 + round(gaze[0] * 4)
        face.ellipse((cx - 4, eye_y - 8, cx + 4, eye_y + (8 if hover else 6)),
                     fill=(34, 30, 63, 250))
        face.ellipse((cx - 2, eye_y - 5, cx - 1, eye_y - 3), fill=(255, 255, 255, 220))
    # 漂浮粒子围着云沿缓慢公转，悬停时多一圈亮点。
    count = 9 if hover else 6
    for index in range(count):
        angle = phase * (0.29 + index % 2 * 0.09) + index * (math.tau / count)
        radius = 59 + 4 * math.sin(phase * 0.7 + index)
        px = 96 + math.cos(angle) * radius
        py = 99 + math.sin(angle) * radius * 0.77
        diameter = 1.4 + (index % 3) * 0.7
        face.ellipse((px - diameter, py - diameter, px + diameter, py + diameter),
                     fill=(232, 200, 255, 120 + index % 3 * 36))
    if hover:
        for x, y in ((38, 56), (148, 56), (154, 131)):
            face.line((x - 4, y, x + 4, y), fill=(255, 229, 255, 220), width=2)
            face.line((x, y - 4, x, y + 4), fill=(255, 229, 255, 220), width=2)
    return image


def _wrap(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont,
          max_width: int) -> list[str]:
    lines: list[str] = []
    line = ""
    for char in text:
        if char == "\n" or draw.textlength(line + char, font=font) > max_width:
            if line:
                lines.append(line)
            line = "" if char == "\n" else char
        else:
            line += char
    if line:
        lines.append(line)
    if len(lines) > 3:
        lines = lines[:3]
        while lines[2] and draw.textlength(lines[2] + "…", font=font) > max_width:
            lines[2] = lines[2][:-1]
        lines[2] += "…"
    return lines


BUBBLE_WIDTH = 344
BUBBLE_HEIGHT = 144


def bubble_frame(message: str) -> Image.Image:
    width, height = BUBBLE_WIDTH, BUBBLE_HEIGHT
    # 高分辨率蒙版只柔化像素锯齿，不在轮廓外铺大面积光晕。
    scale = 3
    large_mask = Image.new("L", (width * scale, height * scale))
    shape = ImageDraw.Draw(large_mask)
    shape.rounded_rectangle((11 * scale, 10 * scale, 331 * scale, 116 * scale),
                            radius=41 * scale, fill=255)
    shape.polygon(((279 * scale, 108 * scale), (298 * scale, 136 * scale),
                   (294 * scale, 110 * scale)), fill=255)
    mask = large_mask.resize((width, height), Image.Resampling.LANCZOS)
    shadow = ImageChops.offset(mask, 0, 2).filter(ImageFilter.GaussianBlur(4))
    image = Image.new("RGBA", (width, height))
    halo = Image.new("RGBA", (width, height), (102, 119, 173, 0))
    halo.putalpha(shadow.point(lambda v: int(v * 0.14)))
    image.alpha_composite(halo)
    # 只在底缘叠一层薄反光；整片叠色会把透明玻璃重新变成实心底。
    rim_mask = ImageChops.subtract(ImageChops.offset(mask, 0, 2), mask)
    rim = Image.new("RGBA", (width, height), (162, 185, 226, 0))
    rim.putalpha(rim_mask.point(lambda value: int(value * 0.2)))
    image.alpha_composite(rim)
    body = Image.new("RGBA", (width, height))
    painter = ImageDraw.Draw(body)
    for y in range(height):
        mix = y / height
        color = (round(227 + 24 * mix), round(236 + 17 * mix), 255, 255)
        painter.line((0, y, width, y), fill=color)
    body.putalpha(mask.point(lambda value: int(value * 0.47)))
    image.alpha_composite(body)
    haze_alpha = Image.new("L", (width, height))
    ImageDraw.Draw(haze_alpha).ellipse((3, -35, 225, 95), fill=40)
    haze_alpha = haze_alpha.filter(ImageFilter.GaussianBlur(19))
    haze = Image.new("RGBA", (width, height), (124, 154, 245, 0))
    haze.putalpha(ImageChops.multiply(haze_alpha, mask))
    image.alpha_composite(haze)
    sheen_alpha = Image.new("L", (width, height))
    sheen_lines = ImageDraw.Draw(sheen_alpha)
    for y in range(14, 78):
        sheen_lines.line((13, y, 330, y), fill=round(58 * (1 - (y - 14) / 64) ** 2))
    sheen = Image.new("RGBA", (width, height), (255, 255, 255, 0))
    sheen.putalpha(ImageChops.multiply(sheen_alpha, mask))
    image.alpha_composite(sheen)
    draw = ImageDraw.Draw(image, "RGBA")
    font = _font(15)
    lines = _wrap(draw, message, font, 266)
    for index, line in enumerate(lines):
        line_y = 63 + (index - (len(lines) - 1) / 2) * 22
        draw.text((171, line_y), line, font=font, anchor="mm",
                  fill=(24, 30, 60, 255))
    return image


def bubble_appearing(image: Image.Image, elapsed: float) -> Image.Image:
    progress = min(1.0, elapsed / 0.29)
    eased = 1 - (1 - progress) ** 3
    scale = 0.24 + 0.76 * eased
    width = max(1, round(BUBBLE_WIDTH * scale))
    height = max(1, round(BUBBLE_HEIGHT * scale))
    small = image.resize((width, height), Image.Resampling.LANCZOS)
    alpha = small.getchannel("A").point(lambda value: int(value * (0.25 + 0.75 * eased)))
    small.putalpha(alpha)
    canvas = Image.new("RGBA", (BUBBLE_WIDTH, BUBBLE_HEIGHT))
    canvas.alpha_composite(small, (BUBBLE_WIDTH - width, BUBBLE_HEIGHT - height))
    return canvas


class LayeredPet:
    width = 192
    height = 192

    def __init__(self, on_click: Callable[[], None],
                 on_context: Callable[[int, int], None] | None = None) -> None:
        self.on_click = on_click
        self.on_context = on_context
        self.screen_w = user32.GetSystemMetrics(0)
        self.screen_h = user32.GetSystemMetrics(1)
        self.x = self.screen_w - 205
        self.y = self.screen_h - 221
        self.commands: queue.Queue[tuple[str, str]] = queue.Queue()
        self.closed = False
        self.locked = False
        self.low_power = False
        self.hover = False
        self.dragging = False
        self.moved = False
        self.bubble_message = ""
        self.bubble_until = 0.0
        self.bubble_start = 0.0
        self.bubble_image: Image.Image | None = None
        self.gaze_x = 0.0
        self.gaze_y = 0.0
        self.hwnd = 0
        self.bubble_hwnd = 0
        self.ready = threading.Event()
        self.error: Exception | None = None
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        self.ready.wait(4)
        if self.error:
            raise self.error

    def say(self, message: str) -> None:
        self.commands.put(("say", message))

    def hide_bubble(self) -> None:
        self.commands.put(("hide", ""))

    def set_locked(self, locked: bool) -> None:
        self.commands.put(("lock", "yes" if locked else "no"))

    def set_low_power(self, low_power: bool) -> None:
        self.commands.put(("low_power", "yes" if low_power else "no"))

    def stop(self) -> None:
        self.closed = True
        self.commands.put(("stop", ""))

    def _bubble_xy(self) -> tuple[int, int]:
        return (max(4, min(self.screen_w - BUBBLE_WIDTH, self.x - 215)),
                max(4, self.y - 102))

    def _update_drag_position(self) -> None:
        point = w.POINT()
        user32.GetCursorPos(ctypes.byref(point))
        sx, sy, x, y = self.drag_start
        dx, dy = point.x - sx, point.y - sy
        self.moved = self.moved or abs(dx) + abs(dy) > 5
        self.x = max(0, min(self.screen_w - self.width, x + dx))
        self.y = max(0, min(self.screen_h - self.height, y + dy))

    def _wndproc(self, hwnd: int, message: int, wparam: int, lparam: int) -> int:
        if hwnd == self.hwnd:
            if message == 0x0201:  # WM_LBUTTONDOWN
                if self.locked:
                    return 0
                point = w.POINT()
                user32.GetCursorPos(ctypes.byref(point))
                self.drag_start = (point.x, point.y, self.x, self.y)
                self.dragging = True
                self.moved = False
                user32.SetCapture(hwnd)
                return 0
            if message == 0x0200:  # WM_MOUSEMOVE
                if self.dragging:
                    self._update_drag_position()
                if not self.hover:
                    self.hover = True
                    track = TRACKMOUSEEVENT(ctypes.sizeof(TRACKMOUSEEVENT), 2, hwnd, 0)
                    user32.TrackMouseEvent(ctypes.byref(track))
                return 0
            if message == 0x02A3:  # WM_MOUSELEAVE
                self.hover = False
                return 0
            if message == 0x0202:  # WM_LBUTTONUP
                if self.dragging:
                    self._update_drag_position()
                    user32.ReleaseCapture()
                    self.dragging = False
                    if not self.moved:
                        self.on_click()
                return 0
            if message == 0x0205:  # WM_RBUTTONUP
                if self.on_context:
                    point = w.POINT()
                    user32.GetCursorPos(ctypes.byref(point))
                    self.on_context(point.x, point.y)
                return 0
        return user32.DefWindowProcW(hwnd, message, wparam, lparam)

    def _make_window(self, class_name: str, title: str, x: int, y: int,
                     width: int, height: int, transparent: bool = False) -> int:
        flags = WS_EX_LAYERED | WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE
        if transparent:
            flags |= WS_EX_TRANSPARENT
        hwnd = user32.CreateWindowExW(flags, class_name, title, WS_POPUP,
                                      x, y, width, height, None, None, self.instance, None)
        if not hwnd:
            raise OSError(f"无法创建小数窗口：{kernel32.GetLastError()}")
        return hwnd

    def _run(self) -> None:
        sprite_surface = bubble_surface = None
        try:
            self.callback = WNDPROC(self._wndproc)
            class_name = f"XiaoshuCloud{os.getpid()}"
            self.instance = kernel32.GetModuleHandleW(None)
            klass = WNDCLASSW(0, self.callback, 0, 0, self.instance, None, None,
                              None, None, class_name)
            if not user32.RegisterClassW(ctypes.byref(klass)):
                raise OSError(f"无法注册小数窗口：{kernel32.GetLastError()}")
            self.hwnd = self._make_window(class_name, "小数", self.x, self.y,
                                          self.width, self.height)
            bx, by = self._bubble_xy()
            self.bubble_hwnd = self._make_window(class_name, "小数提醒", bx, by,
                                                 BUBBLE_WIDTH, BUBBLE_HEIGHT,
                                                 transparent=True)
            sprite_surface = LayerSurface(self.hwnd, self.width, self.height)
            bubble_surface = LayerSurface(self.bubble_hwnd, BUBBLE_WIDTH, BUBBLE_HEIGHT)
            sprite_surface.present(cloud_frame(0, False), self.x, self.y)
            user32.ShowWindow(self.hwnd, SW_SHOWNOACTIVATE)
            self.ready.set()
            start = time.monotonic()
            last_sprite_frame = start
            while not self.closed:
                frame_started = time.perf_counter()
                msg = w.MSG()
                while user32.PeekMessageW(ctypes.byref(msg), 0, 0, 0, 1):
                    user32.TranslateMessage(ctypes.byref(msg))
                    user32.DispatchMessageW(ctypes.byref(msg))
                try:
                    while True:
                        command, value = self.commands.get_nowait()
                        if command == "say":
                            self.bubble_message = value
                            self.bubble_start = time.monotonic()
                            self.bubble_until = self.bubble_start + 8
                            self.bubble_image = bubble_frame(value)
                            bx, by = self._bubble_xy()
                            bubble_surface.present(bubble_appearing(self.bubble_image, 0), bx, by)
                            user32.ShowWindow(self.bubble_hwnd, SW_SHOWNOACTIVATE)
                        elif command == "hide":
                            self.bubble_message = ""
                            user32.ShowWindow(self.bubble_hwnd, SW_HIDE)
                        elif command == "stop":
                            self.closed = True
                        elif command == "lock":
                            self.locked = value == "yes"
                            last_sprite_frame = 0.0
                        elif command == "low_power":
                            self.low_power = value == "yes"
                except queue.Empty:
                    pass
                if self.bubble_message and time.monotonic() > self.bubble_until:
                    self.bubble_message = ""
                    user32.ShowWindow(self.bubble_hwnd, SW_HIDE)
                cursor = w.POINT()
                user32.GetCursorPos(ctypes.byref(cursor))
                target_x = max(-1, min(1, (cursor.x - self.x - 96) / 140))
                target_y = max(-1, min(1, (cursor.y - self.y - 96) / 140))
                self.gaze_x += (target_x - self.gaze_x) * 0.24
                self.gaze_y += (target_y - self.gaze_y) * 0.24
                now = time.monotonic()
                recent_bubble = (self.bubble_message and now - self.bubble_start < 0.4)
                sprite_interval = (0.025 if self.dragging else
                                   0.05 if self.hover or recent_bubble else
                                   0.4 if self.low_power else 0.08)
                if now - last_sprite_frame >= sprite_interval:
                    sprite_surface.present(cloud_frame((now - start) * 1.6,
                                                       self.hover,
                                                       (self.gaze_x, self.gaze_y)),
                                           self.x, self.y,
                                           opacity=128 if self.locked else 255)
                    last_sprite_frame = now
                if self.bubble_message and self.bubble_image:
                    bx, by = self._bubble_xy()
                    elapsed = time.monotonic() - self.bubble_start
                    if elapsed < 0.38 or self.dragging:
                        frame = (bubble_appearing(self.bubble_image, elapsed)
                                 if elapsed < 0.29 else self.bubble_image)
                        bubble_surface.present(frame, bx, by)
                # 消息泵仍保持响应；生成任务运行时只降低静置绘制频率。
                interval = (0.025 if self.dragging else
                            0.05 if self.hover or recent_bubble else 0.08)
                time.sleep(max(0, interval - (time.perf_counter() - frame_started)))
        except Exception as exc:
            self.error = exc
            self.ready.set()
        finally:
            if sprite_surface:
                sprite_surface.close()
            if bubble_surface:
                bubble_surface.close()
            for hwnd in (self.bubble_hwnd, self.hwnd):
                if hwnd:
                    user32.DestroyWindow(hwnd)
