"""B 档一键发布：用本机 Edge/Chrome（CDP 调试端口）把视频与文案自动填进各平台上传页。

四条硬约束（和「AI 上字幕」「智能配音」同一套思路）：
1. 不碰账号密码、不导出 Cookie：登录态只落在本机一个独立的浏览器配置目录里，
   用户自己扫码登录一次就一直有效；软件只驱动网页，读不到也存不下凭证。
2. 最后一步「发布」永远由用户点：本模块只做打开上传页 → 选文件 → 填标题/正文/话题。
3. 本文件是新增文件，接口全挂在 /api/publish/auto/* 下，不改旧的一键发布代码。
4. 平台选择器全部放 resources/publish/auto_selectors.json（缺省用内置表），
   平台改版只要改配置，不用动代码；匹配不到时用「找第一个可见输入框」兜底，
   并把这一步标成"没填上"，让用户手动补，不影响其它平台。
"""
from __future__ import annotations

import json
import os
import re
import shutil
import socket
import subprocess
import threading
import time
import uuid
from collections import deque
from pathlib import Path
from typing import Any

import requests
from fastapi import APIRouter, Body, HTTPException
from websockets.sync.client import connect as ws_connect

from .config import DATA_DIR, ROOT
from .publish_service import (cover_fit, cover_upload_file, cover_variant,
                              platforms as publish_platforms)


AUTO_DIR = DATA_DIR / "publish_auto"
PROFILE_DIR = AUTO_DIR / "profiles"
GROUPS_PATH = AUTO_DIR / "groups.json"
RUNS_PATH = AUTO_DIR / "runs.json"
BROWSERS_PATH = AUTO_DIR / "browsers.json"
SELECTOR_PATH = ROOT / "resources" / "publish" / "auto_selectors.json"

BROWSER_CANDIDATES = (
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
)

UPLOAD_PAGES = {
    "bilibili": "https://member.bilibili.com/platform/upload/video/frame",
    "douyin": "https://creator.douyin.com/creator-micro/content/upload",
    "wechat_channels": "https://channels.weixin.qq.com/platform/post/create",
    "xiaohongshu": "https://creator.xiaohongshu.com/publish/publish?source=official",
    "kuaishou": "https://cp.kuaishou.com/article/publish/video",
    "baijiahao": "https://baijiahao.baidu.com/builder/rc/edit?type=videoV2",
    # 国外平台：登录页就是上传页本身，没登录会自己跳登录；写进这张表之后，
    # "打开浏览器去登录 / 检测账号 / 自动填表"三处都会自动带上它们。
    "tiktok": "https://www.tiktok.com/tiktokstudio/upload",
    # 老地址 youtube.com/upload 在没有频道的账号上会被弹回首页（右上角只剩"创建频道"），
    # 打不开填表页；studio.youtube.com 才是创作后台，登录后直接落到上传面板。
    "youtube": "https://studio.youtube.com/",
}

# 内置兜底选择器：改版时优先改 resources/publish/auto_selectors.json。
DEFAULT_SELECTORS: dict[str, Any] = {
    "bilibili": {
        "name": "B站",
        "wait": ["input[placeholder*='标题']", ".ql-editor"],
        "title": ["input[placeholder*='标题']"],
        "desc": [".ql-editor", "[contenteditable]:not([contenteditable='false'])"],
        "tag_input": ["input[placeholder*='回车']", "input[placeholder*='标签']"],
        "tag_style": "input_enter",
        # 平台能挂的话题数有上限，超了会弹"允许添加的标签已达上限"。
        "tag_max": 10,
        "cover_kind": "landscape",
        # 封面要先点"添加封面"弹出"封面制作"弹窗，弹窗里才有图片框；入口是 React 事件，
        # 合成点击点不动，必须真实鼠标点（见 _real_click_text）。点完弹窗里按"完成"。
        "cover_click": ["添加封面", "上传封面", "编辑封面", "设置封面"],
        # B站要两个比例：4:3（首页推荐封面）+ 16:9（个人空间封面），都在同一个弹窗里换。
        "cover_slots": [{"ratio": "4:3", "click": ["首页推荐封面"]},
                        {"ratio": "16:9", "click": ["个人空间封面"]}],
        "account": ["[class*='nickname']", ".user-info .name", ".nav-user .name"],
    },
    "douyin": {
        "name": "抖音",
        "wait": [".zone-container", "input[placeholder*='标题']"],
        "title": ["input[placeholder*='标题']"],
        "desc": [".zone-container", "[contenteditable]:not([contenteditable='false'])"],
        "tag_style": "inline",
        "cover_kind": "portrait",
        # 抖音的面板实测只能挂 5 个话题：第 6 个开始它不再生成话题节点（DOM 里
        # [data-mention] 就停在 5 个），并且会用自己那套内部模型把打进去的字重排成
        # "#G aadgetLover"、"#A pppleDevice" 这种错位乱码。放慢到 3 倍、逐字符输入、
        # 连 '#' 也改用 insertText 都一样；跟具体词也无关（同一批词只打 3 个时完全正常）。
        # 所以这里封死在 5，别再往上调。
        "tag_max": 5,
        # 抖音要两张：竖封面 3:4 + 横封面 4:3。它每张都弹一次自己的"设置封面"编辑器，
        # 编辑器里用"设置横封面"切到另一张，所以第二张靠这个按钮进。
        # 入口按选择器点"封面缩略图那块控件"（实测比点上面那行小字靠谱），
        # 按卡片文字找入口，不假设 DOM 中横/竖控件的顺序。
        "cover_slots": [{"ratio": "3:4", "card_label": "竖封面3:4",
                         "expect_label": "设置竖封面"},
                        # 2026-10-04 用户报：4:3 这格以前点开的还是"设置竖封面"（图塞错），
                        # 而且上传失败时收尾的「完成」不会被调用（封面没生效）。
                        # 这里给这一格单独加两件事：① 必须等到对话框标题变成"设置横封面"
                        # 才允许塞文件；② 收尾显式点「完成」并按"对话框真的关掉"判成功。
                        {"ratio": "4:3", "card_label": "横封面4:3",
                         "expect_label": "设置横封面", "apply_click": ["完成"]}],
        # 封面编辑器是点了格子以后异步才弹出来的，拿这两个页签当"编辑器真的开了"的判据，
        # 不然会提前去塞隐藏框（平台不认，页面还回"成功"）。
        "cover_editor_labels": ["设置竖封面", "设置横封面"],
        # 这个编辑器开得特别慢（实测 10~20 秒），等短了就当"没开"，封面就白传了。
        "cover_editor_wait": 25,
        # 抖音每张封面会各自弹一个"设置封面"裁剪框，得逐张点保存（B站是两格共用一个弹窗）。
        "cover_confirm_each": True,
        "cover_direct_input": False,
        # 只认"点开编辑器 + 截住选文件框"这条路：兜底那套"直接塞隐藏框"抖音根本不认，
        # 反倒会把图塞错地方（用户实测：竖封面显示的是横版图、文字被切）。
        "cover_no_fallback": True,
        "account": ["[class*='nickname']", "[class*='user-name']", "[class*='userName']"],
    },
    "wechat_channels": {
        "name": "视频号",
        # 视频号助手是"无界"微前端，控件都在 shadow DOM 里（深度查询已覆盖），
        # 它有独立的"短标题"输入框（placeholder 里带短标题，实测能自动填），标题就填这里。
        # 描述框是 shadow DOM 里的 div.input-editor，它的 contenteditable 属性值是空字符串（实测），
        # 用 div[contenteditable='true'] 匹配不到，正文就会一直填不进去。
        "wait": ["input[placeholder*='短标题']", ".input-editor", "textarea.textarea-body"],
        "title": ["input[placeholder*='短标题']"],
        # 视频号"短标题"实测上限 16 字（填 22 字平台会标红"标题超过16字限制"）。
        "title_max": 16,
        "desc": [".input-editor", "[contenteditable]:not([contenteditable='false'])", "textarea.textarea-body"],
        "tag_style": "inline",
        "cover_kind": "portrait",
        # 2026-09-28：视频号能挂 10 个话题（原来保守写 8），跟 B站/小红书 对齐。
        "tag_max": 10,
        # 视频号有个人主页 3:4 和分享卡片 4:3，各自缩略图上有「编辑」，
        # 点它才出现"上传封面 / 裁剪封面图 / 确定"（内嵌一块，不是弹窗）。
        # 这个「编辑」是**入口**，不是"切格子"的标题 —— 它必须放在 cover_click 里：
        # 实测它只在页面自己的（无界 shadow DOM）里，按 class 抓会漏，按文字点最稳；
        # 而"切格子"那一步只在弹窗开着时执行，视频号根本没有弹窗，放那儿永远点不到。
        # 悬停缩略图是保险（有的页面状态下这条浮层要悬停才浮出来）。
        "cover_click": ["编辑"],
        "cover_slots": [{"ratio": "3:4", "card_label": "个人主页卡片"},
                        {"ratio": "4:3", "card_label": "分享卡片"}],
        "cover_confirm_each": True,
        "cover_require_confirm": True,
        "cover_no_fallback": True,
        # 编辑器真打开了才认文件（不打开时它那套"上传封面/确定"是藏在 DOM 里的）。
        "cover_editor_labels": ["上传封面"],
        "cover_upload_selectors": [".single-cover-uploader-wrap .img-wrap"],
        "cover_entry_followup": ["直接编辑"],
        # 视频号助手左上角账号卡片：div.account-info > span.name（实测能读到昵称）。
        "account": [".account-info .name", "[class*='account-info'] [class*='name']", "[class*='nickname']"],
    },
    "xiaohongshu": {
        "name": "小红书",
        "wait": ["input[placeholder*='标题']", "[contenteditable]:not([contenteditable='false'])"],
        "title": ["input[placeholder*='标题']"],
        "desc": [".ql-editor", "[contenteditable]:not([contenteditable='false'])"],
        "tag_style": "inline",
        # 小红书的话题必须从它自己的下拉里"点同名那一条"才会变成真话题；直接按空格会把下拉里
        # 默认高亮的推荐词挂上去（实测打"红苹果"却挂成了"ai广告"），所以单独走 dropdown 流程。
        "topic_style": "dropdown",
        "cover_kind": "portrait",
        "tag_max": 12,
        # 封面：# 没有独立的上传按钮，要么点"设置封面"里的智能生成，要么把鼠标移到封面
        # 缩略图上才冒出来的"编辑封面" —— 点它开封面编辑器，里面才有收图片的文件框。
        "cover_hover": ".cover-plugin-preview .default",
        "cover_click": ["编辑封面"],
        "cover_slots": [{"ratio": "preview"}],
        "cover_ratio_selector": ".cover-plugin-preview > .cover > .default",
        "cover_replace_selectors": [".upload-slot .uploaded-thumbnail-clear"],
        # 小红书右上角：div.user-info（文本就是昵称）/ span.name-box。
        "account": [".user-info .name-box", ".name-box", "[class*='user-info']"],
    },
    "kuaishou": {
        "name": "快手",
        "wait": ["[contenteditable]:not([contenteditable='false'])", "textarea"],
        "title": ["input[placeholder*='标题']"],
        "desc": ["[contenteditable]:not([contenteditable='false'])", "textarea", ".description"],
        "tag_style": "inline",
        # 快手 Web 版没有话题下拉，真话题只能靠它自己的 is-tag 节点（见 _type_topic_dom）。
        "topic_style": "dom_tag",
        "cover_kind": "portrait",
        # 快手最多只让挂 4 个话题：多打会直接弹"最多只能添加4个话题"（实测），
        # 所以这里封死在 4，别再往上调。
        "tag_max": 4,
        # 快手封面的入口是**封面缩略图本身**（实测 div._default-cover / div._cover-full-editor）：
        # 它旁边的"封面设置"只是行标题，点它没有任何反应 —— 之前就是栽在这里，
        # 所以页面上明明有封面区、却一直打不开编辑器（文件夹里那张图从来没变过）。
        "cover_selector": ["[class*='_default-cover']", "[class*='_cover-full-editor']"],
        # 打开后是"封面截取 / 上传封面"两个页签，工具条上的按钮是"上传图片"，页脚是"确认"。
        "cover_click": ["上传封面", "上传图片"],
        "cover_tab": ["上传封面"],
        # 真正弹原生选文件框的是"上传图片"这个按钮，"上传封面"只是页签。
        "cover_upload_click": ["上传图片"],
        "cover_reselect": ["重选封面"],
        "cover_replace_click": ["清空上传"],
        # 上传页直接确认所选图片；进入装饰编辑器可能重新带入视频帧。
        "cover_apply_click": ["确认"],
        "cover_slots": [{"ratio": "3:4", "click": ["3:4"]}],
        "cover_confirm_each": True,
        # 页面上那个图片框在对话框里才建出来，传之前先按直通试一次是没有意义的（会假成功）。
        "cover_direct_input": False,
        "cover_no_fallback": True,
        "account": ["[class*='nickname']", "[class*='user-name']", "[class*='userName']"],
    },
    "baijiahao": {
        "name": "百家号",
        "wait": ["input[placeholder*='标题']", "[contenteditable]:not([contenteditable='false'])"],
        "title": ["input[placeholder*='标题']"],
        "desc": ["[contenteditable]:not([contenteditable='false'])", "textarea"],
        "tag_style": "inline",
        # 百家号打 # 会弹出它自己的话题下拉（行节点 class 带 topicItem，文字是"# 词 # 4.9万次阅读"），
        # 点同名那一行才是真话题，直接按空格会留成正文。
        "topic_style": "dropdown",
        "cover_kind": "landscape",
        # 2026-09-29 更正：百家号的"作品描述"只有 50 字，**话题也算在这 50 字里**。
        # 10 个话题会把 50 字占满、正文被挤成 0 字（用户报"简介填不上"），所以定 5。
        "tag_max": 5,
        # 百家号要两张：16:9 + 3:4。它每个格子各挂一个 input[accept=image/*]，
        # 所以按顺序对号入座（以前都塞进最后一个，第二个格子永远是空的）。
        "cover_slots": [{"ratio": "16:9", "input_index": 0},
                        {"ratio": "3:4", "input_index": 1}],
        "account": ["[class*='nickname']", "[class*='user-name']", "[class*='userName']"],
    },    # 微博（weibo）已下线：自动化太容易触发它的风控（账号会被临时限制），
    # 用户要求不再支持；原配置备份在 _dev_docs/backup/weibo-20260914/。
    # 下面两个平台还没拿真账号跑过（没登录的账号没法验证），先按官方上传页的结构配好选择器：
    # 能自动填就填，填不上会明确标成"需要登录 / 没找到上传入口"，不会假装成功。
    "tiktok": {
        "name": "TikTok",
        "wait": ["input[placeholder*='标题']", "[contenteditable]:not([contenteditable='false'])", "textarea"],
        "title": ["input[placeholder*='标题']", "input[placeholder*='title' i]"],
        "desc": [".public-DraftEditor-content", "[contenteditable]:not([contenteditable='false'])", "textarea"],
        "tag_style": "inline",
        "cover_kind": "portrait",
        # 封面：点封面上的"编辑封面"弹它自己的编辑器，弹窗里才有收图片的文件框；
        # 入口只认真实鼠标点击（实测 el.click() 完全没反应），点完按"保存"。
        "cover_click": ["编辑封面", "更换封面"],
        "cover_slots": [{"ratio": "3:4", "click": ["编辑封面", "更换封面"]}],
        "tag_max": 8,
        "account": ["[class*='user-info']", "[class*='nickname']", "[class*='avatar'] + [class*='name']"],
    },
    "youtube": {
        "name": "YouTube",
        # studio.youtube.com 才是带上传入口的创作后台；老地址 youtube.com/upload 在没有频道的
        # 账号上会被弹回首页（右上角只显示"创建频道"），永远等不到填写框。
        "upload": "https://studio.youtube.com/",
        "wait": ["#textbox", "#contenteditable-root", "input[placeholder*='title' i]"],
        # 弹窗里标题框和说明框的 id 都是 textbox，只按"第一个"猜有翻车的风险（实测出现过
        # 正文被塞进标题框、平台报"标题过长"）。标题优先按 aria-label 认，认不到再退回位置。
        "title": ["#textbox[aria-label*='标题']", "#textbox[aria-label*='title' i]",
                  "#textbox", "input[placeholder*='title' i]"],
        # 弹窗里标题框和正文框的 id 都是 textbox（标题在前、正文在后），所以正文固定挑最后一个；
        # 老版本页面用的是 #contenteditable-root，放前面兜底。
        "desc": ["#textbox", "#contenteditable-root"],
        "desc_pick": "last",
        # studio 页面上没有常驻的文件框：得先真实点一次"上传视频"，再把它弹出的选文件对话框截住
        # （见 _set_file_via_real_click）。点不到就退回通用路子，不会假装成功。
        "upload_click_real": True,
        "upload_click": ["上传视频", "Upload video"],
        "tag_style": "inline",
        "cover_kind": "landscape",
        # YouTube 这边成片是竖版（Shorts），竖版封面要 9:16：给 16:9 的话标题会被裁掉一大截。
        "cover_slots": [{"ratio": "9:16"}],
        # YouTube 上传弹窗里那块叫"缩略图"，入口文字和国内平台不一样。
        "cover_click": ["上传缩略图", "更换缩略图", "添加缩略图", "编辑缩略图"],
        # YouTube 的"详细信息"整块是常驻弹层，缩略图是上传即生效，没有"保存"要按。
        "cover_no_confirm": True,
        "tag_max": 15,
        # 频道名在左侧导航的 div.entity-name 里（实测）。
        "account": ["#account-name", ".entity-name", "[class*='account-name']", "[aria-label*='Account']"],
    },
}

RUNS: dict[str, dict[str, Any]] = {}
_RUN_LOCK = threading.RLock()
_BROWSERS: dict[str, dict[str, Any]] = {}
_BROWSER_LOCK = threading.RLock()
_ACCOUNT_LOCK = threading.Lock()


# ------------------------------------------------------------------ 基础工具
def _read_json(path: Path, default: Any) -> Any:
    if not path.is_file():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")


def _load_runs() -> None:
    """把上次的自动填表记录读回内存：软件重启后回来也能看到上次结果。"""
    saved = _read_json(RUNS_PATH, [])
    if not isinstance(saved, list):
        return
    for item in saved:
        if isinstance(item, dict) and item.get("id"):
            RUNS[str(item["id"])] = item
    # 上次进程被杀时没跑完的记录会一直停在"进行中…"，看着像还在填表。
    # 这个线程跟着进程一起没了，所以启动时统一收成"已中断"（2026-09-28，
    # 与四宫格"取消后按钮全灰"同一类问题：只落盘的状态没人复位）。
    for item in RUNS.values():
        if item.get("status") not in {"queued", "running"}:
            continue
        item["status"] = "interrupted"
        item["message"] = "上次软件关闭时还没填完，重新点一次即可"
        for platform in item.get("platforms") or []:
            if isinstance(platform, dict) and platform.get("status") in {"waiting", "running"}:
                platform["status"] = "interrupted"
                platform["message"] = platform.get("message") or "上次软件关闭时还没填完"


def _save_runs() -> None:
    with _RUN_LOCK:
        items = list(RUNS.values())[-20:]
    _write_json(RUNS_PATH, items)


_load_runs()


def selectors() -> dict[str, Any]:
    saved = _read_json(SELECTOR_PATH, None)
    table = {key: dict(value) for key, value in DEFAULT_SELECTORS.items()}
    if isinstance(saved, dict):
        for key, value in saved.items():
            if isinstance(value, dict):
                table.setdefault(key, {}).update(value)
    return table


def groups() -> list[dict[str, Any]]:
    raw = _read_json(GROUPS_PATH, [])
    return [item for item in raw if isinstance(item, dict) and item.get("id")] if isinstance(raw, list) else []


def _save_groups(items: list[dict[str, Any]]) -> None:
    _write_json(GROUPS_PATH, items)


def _ensure_group(group_id: str) -> dict[str, Any]:
    for item in groups():
        if str(item.get("id")) == group_id:
            return item
    raise HTTPException(status_code=404, detail="找不到这个账号组")


def _load_ports() -> dict[str, int]:
    raw = _read_json(BROWSERS_PATH, {})
    if not isinstance(raw, dict):
        return {}
    result: dict[str, int] = {}
    for key, value in raw.items():
        try:
            result[str(key)] = int(value)
        except (TypeError, ValueError):
            continue
    return result


def _save_port(group_id: str, port: int) -> None:
    items = _load_ports()
    items[group_id] = int(port)
    _write_json(BROWSERS_PATH, items)


def _drop_port(group_id: str) -> None:
    items = _load_ports()
    if group_id in items:
        items.pop(group_id, None)
        _write_json(BROWSERS_PATH, items)


def _close_by_port(port: int) -> bool:
    """没有本地进程句柄时（软件重启后复用上次浏览器），走 CDP 让它自己退出。"""
    try:
        info = requests.get(f"http://127.0.0.1:{port}/json/version", timeout=4).json()
        ws_url = str(info.get("webSocketDebuggerUrl") or "")
    except requests.RequestException:
        return False
    if not ws_url:
        return False
    try:
        ws = ws_connect(ws_url, max_size=None, open_timeout=10)
        ws.send(json.dumps({"id": 1, "method": "Browser.close"}))
        ws.close()
        return True
    except Exception:  # noqa: BLE001
        return False


def find_browser() -> Path | None:
    saved = _read_json(AUTO_DIR / "browser.json", None)
    if isinstance(saved, dict) and saved.get("path") and Path(str(saved["path"])).is_file():
        return Path(str(saved["path"]))
    for path in BROWSER_CANDIDATES:
        if path.is_file():
            return path
    return None


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _debug_alive(port: int) -> bool:
    try:
        response = requests.get(f"http://127.0.0.1:{port}/json/version", timeout=2)
        return response.status_code == 200
    except requests.RequestException:
        return False

# ------------------------------------------------------------------ CDP 会话
class Session:
    """一个标签页的 CDP 会话（同步 websocket，够用且不需要额外依赖）。"""

    def __init__(self, ws_url: str) -> None:
        self._ws = ws_connect(ws_url, max_size=None, open_timeout=25)
        self._id = 0
        self._lock = threading.Lock()
        self._events: deque[dict[str, Any]] = deque(maxlen=256)

    def call(self, method: str, params: dict[str, Any] | None = None, timeout: float = 60.0) -> dict[str, Any]:
        with self._lock:
            self._id += 1
            message_id = self._id
            self._ws.send(json.dumps({"id": message_id, "method": method, "params": params or {}}))
            deadline = time.time() + timeout
            while time.time() < deadline:
                raw = self._ws.recv(timeout=max(1.0, deadline - time.time()))
                data = json.loads(raw)
                if data.get("id") != message_id:
                    if data.get("method"):
                        self._events.append(data)
                    continue
                if "error" in data:
                    raise RuntimeError(str((data.get("error") or {}).get("message") or data["error"]))
                return data.get("result") or {}
            raise RuntimeError(f"CDP 超时：{method}")

    def eval(self, expression: str) -> Any:
        result = self.call("Runtime.evaluate", {
            "expression": expression, "returnByValue": True, "awaitPromise": True,
        })
        return (result.get("result") or {}).get("value")

    def read_event(self, method: str, timeout: float = 6.0) -> dict[str, Any]:
        """读取事件，包括在前一个命令返回前就已到达的事件。"""
        for event in list(self._events):
            if event.get("method") == method:
                self._events.remove(event)
                return event.get("params") or {}
        deadline = time.time() + timeout
        while time.time() < deadline:
            try:
                raw = self._ws.recv(timeout=max(0.3, deadline - time.time()))
            except Exception:  # noqa: BLE001
                return {}
            try:
                data = json.loads(raw)
            except (TypeError, ValueError):
                continue
            if data.get("method") == method:
                return data.get("params") or {}
            if data.get("method"):
                self._events.append(data)
        return {}

    def clear_events(self, method: str) -> None:
        self._events = deque((event for event in self._events if event.get("method") != method),
                             maxlen=256)

    def close(self) -> None:
        try:
            self._ws.close()
        except Exception:  # noqa: BLE001
            pass


def _browser_endpoint(port: int) -> str:
    response = requests.get(f"http://127.0.0.1:{port}/json/version", timeout=5)
    return str(response.json().get("webSocketDebuggerUrl") or "")


def ensure_browser(group_id: str) -> dict[str, Any]:
    with _BROWSER_LOCK:
        current = _BROWSERS.get(group_id)
        if current and _debug_alive(int(current["port"])):
            return current
        # 软件重启后内存记录会丢，但上次开的浏览器可能还活着：按落盘端口复用，
        # 否则同一个配置目录会互相抢锁，新浏览器刚启动就退出。
        saved_port = _load_ports().get(group_id)
        if saved_port and _debug_alive(saved_port):
            record = {"group_id": group_id, "port": saved_port, "process": None, "pid": 0}
            _BROWSERS[group_id] = record
            return record
        exe = find_browser()
        if exe is None:
            raise HTTPException(status_code=500, detail="没有找到 Edge 或 Chrome，请先安装系统浏览器")
        profile = PROFILE_DIR / group_id
        profile.mkdir(parents=True, exist_ok=True)
        port = _free_port()
        command = [
            str(exe), f"--remote-debugging-port={port}", f"--user-data-dir={profile}",
            "--no-first-run", "--no-default-browser-check", "--disable-popup-blocking",
            "--window-size=1440,900", "about:blank",
        ]
        creation = 0
        if os.name == "nt":
            creation = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        process = subprocess.Popen(command, creationflags=creation, close_fds=True)
        deadline = time.time() + 45
        while time.time() < deadline:
            if _debug_alive(port):
                break
            if process.poll() is not None:
                raise HTTPException(
                    status_code=500,
                    detail="浏览器启动后立刻退出了：先把上次那个调试浏览器窗口关掉再试一次（也可能是杀毒软件拦截）")
            time.sleep(0.6)
        else:
            raise HTTPException(status_code=500, detail="浏览器调试端口没有就绪，请重试一次")
        record = {"group_id": group_id, "port": port, "process": process, "pid": process.pid}
        _BROWSERS[group_id] = record
        _save_port(group_id, port)
        return record


def close_browser(group_id: str) -> bool:
    with _BROWSER_LOCK:
        record = _BROWSERS.pop(group_id, None)
    _drop_port(group_id)
    if not record:
        return False
    process = record.get("process")
    try:
        if process is not None and process.poll() is None:
            process.terminate()
            return True
    except OSError:
        pass
    return _close_by_port(int(record["port"]))


def _new_tab(port: int) -> str:
    """开一个空白标签页并返回它的 ws 地址（比 /json/new?url 稳，URL 不会被转义）。"""
    last = ""
    for method in ("put", "get"):
        try:
            response = getattr(requests, method)(f"http://127.0.0.1:{port}/json/new", timeout=15)
            if response.status_code < 400:
                return str(response.json().get("webSocketDebuggerUrl") or "")
            last = f"{response.status_code}"
        except requests.RequestException as exc:
            last = str(exc)
    raise RuntimeError(f"打不开新标签页（{last}）")


def _js_array(items: Any) -> str:
    return json.dumps([str(item) for item in items], ensure_ascii=False)


def _close_tab(port: int, ws_url: str) -> None:
    """关掉一个临时标签页（查账号用，避免在用户浏览器里堆一堆页面）。"""
    target_id = str(ws_url).rstrip("/").rsplit("/", 1)[-1]
    if not target_id:
        return
    try:
        requests.get(f"http://127.0.0.1:{port}/json/close/{target_id}", timeout=5)
    except requests.RequestException:
        pass


def _navigate(session: Session, url: str) -> None:
    session.call("Page.enable")
    session.call("Runtime.enable")
    session.call("Page.navigate", {"url": url})
    deadline = time.time() + 45
    while time.time() < deadline:
        try:
            if str(session.eval("document.readyState")) == "complete":
                time.sleep(1.5)
                return
        except Exception:  # noqa: BLE001  导航中执行上下文会被销毁，忽略重试
            pass
        time.sleep(1)
    raise RuntimeError("页面加载超时")


def _current_url(session: Session) -> str:
    try:
        return str(session.eval("location.href") or "")
    except Exception:  # noqa: BLE001
        return ""


def _youtube_needs_channel(session: Session) -> bool:
    """这个 Google 账号还没建 YouTube 频道时，studio 会被弹回首页（URL 里带 channel_creation_token）。

    没频道的账号在平台上就发不了视频，不是选择器没配对，所以这里单独判一次，
    让提示从"没找到上传入口"变成一句能照着做的话。
    """
    deadline = time.time() + 6
    while time.time() < deadline:
        url = _current_url(session).lower()
        if "channel_creation_token" in url:
            return True
        if "studio.youtube.com" in url:
            return False
        time.sleep(1)
    return True


# 有的平台（视频号助手是"无界"微前端、部分平台用 Web Component）把上传控件放在
# shadow DOM 里，普通 document.querySelector 完全看不到。下面这套深度查询会递归
# 钻进每一层 shadow root 找元素，找不到再退回普通查询。
_DEEP_HELPERS = (
    # 视频号助手是"无界"微前端：整块界面在一个 shadow root 里，document.querySelectorAll
    # 只能看到外层那个宿主节点。所以凡是"按文字找元素"都必须用这套深度查询，否则在视频号
    # 上永远找不到东西（实测它的封面「编辑」按钮就是这么被漏掉的）。
    "window.__szrFindIn = window.__szrFindIn || function(root, selectors) {"
    " const out = []; const seen = new Set();"
    " const walk = (node) => {"
    "   for (const sel of selectors) {"
    "     let list = []; try { list = node.querySelectorAll(sel); } catch (e) { list = []; }"
    "     for (const el of list) { if (!seen.has(el)) { seen.add(el); out.push(el); } }"
    "   }"
    "   let all = []; try { all = node.querySelectorAll('*'); } catch (e) { all = []; }"
    "   for (const el of all) { if (el.shadowRoot) walk(el.shadowRoot); }"
    " };"
    " walk(root); return out; };"
    "window.__szrFind = window.__szrFind || function(selectors) {"
    " return window.__szrFindIn(document, selectors); };"
    "window.__szrVisible = window.__szrVisible || function(el) {"
    " if (!el) return false; const r = el.getBoundingClientRect();"
    " return r.width > 0 && r.height > 0; };"
)


def _press_enter(session: Session) -> None:
    """真的按一次回车。

    keyDown 必须带 text，不带的话富文本编辑器（视频号描述、B站简介、小红书正文）不会换段，
    多段文案会挤成一行；带上 text 才是浏览器里真人按键的行为。
    """
    session.call("Input.dispatchKeyEvent", {
        "type": "keyDown", "key": "Enter", "code": "Enter",
        "windowsVirtualKeyCode": 13, "nativeVirtualKeyCode": 13,
        "text": "\r", "unmodifiedText": "\r",
    })
    session.call("Input.dispatchKeyEvent", {
        "type": "keyUp", "key": "Enter", "code": "Enter",
        "windowsVirtualKeyCode": 13, "nativeVirtualKeyCode": 13,
    })


def _tap_named_key(session: Session, key: str, code: str, vk: int, modifiers: int = 0) -> None:
    """按一次真实功能键（Backspace / Ctrl+A 这类）。"""
    base = {"key": key, "code": code, "windowsVirtualKeyCode": vk,
            "nativeVirtualKeyCode": vk, "modifiers": modifiers}
    session.call("Input.dispatchKeyEvent", {"type": "keyDown", **base})
    session.call("Input.dispatchKeyEvent", {"type": "keyUp", **base})


def _pick_snippet(selectors_list: Any, pick: str = "first") -> str:
    """挑元素的小片段：默认第一个可见匹配；pick="last" 取最后一个。

    为什么要这个：YouTube 上传弹窗里标题框和正文框的 id 都是 textbox（标题在前、正文在后），
    只按"第一个"找会把正文写进标题框，所以正文那一步要按"最后一个"来挑。
    """
    index = "list.length - 1" if str(pick) == "last" else "0"
    return (" const list = window.__szrFind(" + _js_array(selectors_list)
            + ").filter(item => window.__szrVisible(item));"
            " const el = list[" + index + "];")


def _rich_text_length(session: Session, selectors_list: Any, pick: str = "first") -> int:
    """读编辑器里还剩多少字（用来确认清空是不是真的生效）。"""
    expression = (
        "(() => {" + _DEEP_HELPERS
        + _pick_snippet(selectors_list, pick)
        + " if (!el) return 0;"
        " return String(el.innerText || el.textContent || '').trim().length; })()"
    )
    try:
        return int(session.eval(expression) or 0)
    except Exception:  # noqa: BLE001
        return 0


def _focus_end(session: Session, selectors_list: Any, pick: str = "first") -> bool:
    """重新定位到目标控件，并把光标放到内容末尾。

    为什么每段正文之前都要来一次：多段文本是一段一段打进去的，实测 YouTube 的上传弹窗
    会在中途把焦点挪走，后面的段落就落到别的输入框里去了 —— 表现就是"标题框里塞满正文、
    正文框只剩第一段"，平台再报"标题过长"。重新定位 + 光标归尾就不会跑偏。
    """
    expression = (
        "(() => {" + _DEEP_HELPERS
        + _pick_snippet(selectors_list, pick)
        + " if (!el) return false; el.focus();"
        " const tag = el.tagName;"
        " if (tag === 'INPUT' || tag === 'TEXTAREA') {"
        "   const end = String(el.value || '').length;"
        "   try { el.setSelectionRange(end, end); } catch (e) {}"
        "   return true; }"
        " const sel = window.getSelection && window.getSelection();"
        " if (sel) { const range = document.createRange();"
        "   range.selectNodeContents(el); range.collapse(false);"
        "   sel.removeAllRanges(); sel.addRange(range); }"
        " return true; })()"
    )
    try:
        return bool(session.eval(expression))
    except Exception:  # noqa: BLE001
        return False


def _mouse_click_into(session: Session, selectors_list: Any, pick: str = "first") -> bool:
    """用真实鼠标点一下控件左上角里面一点的位置。

    为什么不能只 el.focus()：Draft.js（TikTok 描述框）只认"用户真的点进来"之后浏览器给它的
    选区，单纯 focus() 之后按 Ctrl+A 只删得掉一个字（实测 195 → 194），后面的清空、重填就
    全乱了。点一下左上角往里一点的位置是为了落在文字行上，不会碰到控件边框上的小图标。
    """
    expression = (
        "(() => {" + _DEEP_HELPERS
        + _pick_snippet(selectors_list, pick)
        + " if (!el) return null; const r = el.getBoundingClientRect();"
        " return {x: r.left + Math.min(60, Math.max(10, r.width * 0.08)),"
        "   y: r.top + Math.min(16, Math.max(8, r.height * 0.06))}; })()"
    )
    try:
        spot = session.eval(expression)
    except Exception:  # noqa: BLE001
        return False
    if not isinstance(spot, dict):
        return False
    x = float(spot.get("x") or 0)
    y = float(spot.get("y") or 0)
    if x <= 0 or y <= 0:
        return False
    try:
        for kind in ("mouseMoved", "mousePressed", "mouseReleased"):
            session.call("Input.dispatchMouseEvent",
                         {"type": kind, "x": x, "y": y, "button": "left", "clickCount": 1})
            time.sleep(0.1)
    except Exception:  # noqa: BLE001
        return False
    return True


def _clear_rich_field(session: Session, selectors_list: Any, pick: str = "first",
                      real_click: bool = False) -> bool:
    """真人按键清空富文本：先点中编辑区 → Ctrl+A 全选 → Backspace。

    有的编辑器（实测抖音的 editor-kit）用 execCommand('selectAll' / 'delete') 清不掉：
    它的内部模型会把旧内容又渲染回来，同一个页面再填一次正文就会叠在一起。补一遍真实按键；
    先 focus 再按键，避免 Ctrl+A 选到整个页面。

    real_click=True 时改成真实鼠标点进去（Draft.js 只认这种选区，见 _mouse_click_into）。
    """
    if real_click:
        if not _mouse_click_into(session, selectors_list, pick):
            return False
        time.sleep(0.3)
    elif not _focus_tag_input(session, selectors_list, pick):
        return False
    _tap_named_key(session, "a", "KeyA", 65, modifiers=2)
    time.sleep(0.15)
    _tap_named_key(session, "Backspace", "Backspace", 8)
    time.sleep(0.2)
    return True


def _clean_tags(raw: Any, limit: int = 6) -> list[str]:
    """话题去重 + 限流。

    平台能挂的话题数有上限，塞太多会弹"允许添加的标签已达上限"，所以这里按平台上限截断，
    同时去掉重复项和超长词。
    """
    items = raw if isinstance(raw, (list, tuple)) else []
    result: list[str] = []
    seen: set[str] = set()
    for item in items:
        tag = str(item).strip().lstrip("#").strip()
        if not tag or len(tag) > 20:
            continue
        key = tag.lower()
        if key in seen:
            continue
        seen.add(key)
        result.append(tag)
        if len(result) >= max(1, int(limit or 6)):
            break
    return result


def _strip_trailing_tags(text: str) -> str:
    """去掉正文结尾那串 #话题：填表时会按平台再补一遍，留着就会被平台当成正文。

    大模型经常把话题抄在正文末尾，而且最后一个标签后面还留一个孤立的 #（实测抖音就是
    这样把整串话题当成正文显示），所以从后往前一个标签一个标签地剪，孤立 # 也算。
    """
    raw = str(text or "").strip()
    value = raw
    for _ in range(40):
        trimmed = re.sub(r"[\s\u3000]+$", "", value)
        if not re.search(r"#[^\s#]*$", trimmed):
            break
        trimmed = re.sub(r"#[^\s#]*$", "", trimmed)
        # 标签和正文之间往往还留着空格 / 逗号，剪掉；正文自己的句号、问号留着。
        trimmed = re.sub(r"[\s\u3000]+$", "", trimmed)
        trimmed = re.sub(r"[，、,;；:：#]+$", "", trimmed)
        if trimmed == value:
            break
        value = trimmed
    # 整段都被当成话题剪没了就退回原文，别把正文弄空。
    return value if len(value) >= 4 else raw

def _deep_eval(session: Session, expression: str) -> Any:
    """在带深度查询辅助函数的上下文里执行一段 JS 表达式。"""
    return session.eval("(() => {" + _DEEP_HELPERS + " return (" + expression + "); })()")


def _page_needs_login(session: Session) -> bool:
    """URL 没暴露 login 时，再看页面上有没有"登录"按钮（快手未登录就是这样）。"""
    if any(hint in _current_url(session).lower() for hint in LOGIN_HINTS):
        return True
    expression = (
        "(() => {" + _DEEP_HELPERS
        + " const nodes = window.__szrFind([\"button\", \"a\", \"[role=button]\"]);"
        " return nodes.some(el => window.__szrVisible(el)"
        "   && /^(登录|立即登录|扫码登录|去登录)$/.test(String(el.innerText || '').trim())); })()"
    )
    try:
        return bool(session.eval(expression))
    except Exception:  # noqa: BLE001
        return False


def _wait_for(session: Session, selectors_list: Any, seconds: float) -> bool:
    expression = (
        "(() => {" + _DEEP_HELPERS
        + " const sels = " + _js_array(selectors_list) + ";"
        " return window.__szrFind(sels).some(el => window.__szrVisible(el)); })()"
    )
    deadline = time.time() + seconds
    while time.time() < deadline:
        try:
            if session.eval(expression):
                return True
        except Exception:  # noqa: BLE001
            pass
        time.sleep(2.5)
    return False


def _has_file_entry(session: Session, selectors_list: Any) -> bool:
    """页面上有没有已经渲染出来的上传入口（用来判断"页面载完了吗"）。"""
    expression = (
        "(() => {" + _DEEP_HELPERS
        + " const sels = " + _js_array(selectors_list) + ";"
        " return window.__szrFind(sels).some(el => window.__szrVisible(el)); })()"
    )
    try:
        return bool(session.eval(expression))
    except Exception:  # noqa: BLE001
        return False


def _login_required(session: Session, config: dict[str, Any] | None = None, seconds: float = 9.0) -> bool:
    """等页面真正渲染出来再判断登录态。

    快手/微博这些平台未登录时是"登录墙 + 立即登录"，页面还在加载时就下判断会误判成
    "已登录"，后面就报成"没找到上传入口"。所以两个信号谁先出现听谁的，
    超时都等不到才按已登录算（保持和以前一样，不新增误报）。
    """
    file_selectors = list((config or {}).get("file") or ["input[type=file]"])
    deadline = time.time() + seconds
    while True:
        if any(hint in _current_url(session).lower() for hint in LOGIN_HINTS):
            return True
        if _page_needs_login(session):
            return True
        if _has_file_entry(session, file_selectors):
            return False
        if time.time() >= deadline:
            return False
        time.sleep(1.0)


def _mark_file_input(session: Session, selectors_list: Any, want: str = "video") -> bool:
    """给"视频"上传框打标记。

    accept 里明确写了别的类型（微博页面上第一个框是 image/*）就不算视频框：以前会退而求其次
    挑第一个框，于是视频被塞进图片上传框，页面一点反应都没有。
    """
    expression = (
        "(() => {" + _DEEP_HELPERS
        + " const want = " + json.dumps(want, ensure_ascii=False) + ";"
        + " const sels = " + _js_array(selectors_list) + ";"
        " const isFile = (el) => el && el.tagName === 'INPUT' && el.type === 'file';"
        " const usable = (el) => {"
        "   const accept = String(el.accept || '').toLowerCase();"
        "   if (!accept) return true;"
        "   if (accept.includes(want)) return true;"
        "   if (/\\.(mp4|mov|mkv|avi|flv|f4v|webm|mpeg|wmv|m4v)/.test(accept)) return true;"
        "   const imageOnly = accept.includes('image') || /\\.(jpe?g|png|gif|bmp|webp|heic)/.test(accept);"
        "   return !imageOnly; };"
        " const scoped = window.__szrFind(sels).filter(isFile);"
        " const pool = (scoped.length ? scoped : window.__szrFind([\"input[type='file']\"])).filter(usable);"
        " if (!pool.length) return false;"
        " const pick = pool.find(el => String(el.accept || '').toLowerCase().includes(want)) || pool[0];"
        " pick.setAttribute('data-szr-file', '1'); return true; })()"
    )
    try:
        return bool(session.eval(expression))
    except Exception:  # noqa: BLE001
        return False


def _pierced_backend_node(session: Session, attr: str) -> int:
    """在穿透 shadow DOM 的整棵文档树里，按属性找元素的 backendNodeId。"""
    try:
        tree = session.call("DOM.getDocument", {"depth": -1, "pierce": True}, timeout=40.0)
    except Exception:  # noqa: BLE001
        return 0
    queue: list[dict[str, Any]] = [tree.get("root") or {}]
    while queue:
        node = queue.pop(0)
        attributes = node.get("attributes") or []
        for index in range(0, len(attributes) - 1, 2):
            if attributes[index] == attr and attributes[index + 1] == "1":
                return int(node.get("backendNodeId") or 0)
        queue.extend(node.get("children") or [])
        queue.extend(node.get("shadowRoots") or [])
        for extra in (node.get("contentDocument"), node.get("templateContent")):
            if extra:
                queue.append(extra)
    return 0


def _set_file(session: Session, path: str, attr: str = "data-szr-file") -> bool:
    """给文件选择框塞文件。shadow DOM 里的元素用 DOM.querySelector 找不到，
    所以优先直接用元素对象的 objectId，退回穿透文档树的 backendNodeId。"""
    evaluated = session.call("Runtime.evaluate", {
        "expression": "(() => {" + _DEEP_HELPERS
        + " return window.__szrFind([\"input[" + attr + "='1']\"])[0] || null; })()",
        "returnByValue": False,
    })
    object_id = str((evaluated.get("result") or {}).get("objectId") or "")
    if object_id:
        try:
            session.call("DOM.setFileInputFiles", {"files": [path], "objectId": object_id})
            return True
        except Exception:  # noqa: BLE001  换个方式再试
            pass
    backend_id = _pierced_backend_node(session, attr)
    if backend_id:
        try:
            session.call("DOM.setFileInputFiles", {"files": [path], "backendNodeId": backend_id})
            return True
        except Exception:  # noqa: BLE001
            pass
    if object_id:
        try:
            node_id = int(session.call("DOM.requestNode", {"objectId": object_id}).get("nodeId") or 0)
            if node_id:
                session.call("DOM.setFileInputFiles", {"files": [path], "nodeId": node_id})
                return True
        except Exception:  # noqa: BLE001
            pass
    return False


def _set_file_via_chooser(session: Session, path: str, labels: list[str]) -> bool:
    """点一次"上传视频"，把系统选文件对话框截住，直接把文件交给那次弹出的上传框。

    有的平台（微博）页面上常驻的是图片上传框，视频框是点按钮那一刻临时建的，而且立刻就
    被移出 DOM，所以只能靠 CDP 的 fileChooserOpened 事件拿到它。用完马上关掉拦截，
    免得后面传封面时把真的选文件对话框也吞掉。
    """
    try:
        session.clear_events("Page.fileChooserOpened")
        session.call("Page.setInterceptFileChooserDialog", {"enabled": True})
    except Exception:  # noqa: BLE001
        return False
    try:
        if not _click_text(session, labels):
            return False
        params = session.read_event("Page.fileChooserOpened", 8.0)
        backend_id = int(params.get("backendNodeId") or 0)
        if not backend_id:
            return False
        session.call("DOM.setFileInputFiles", {"files": [path], "backendNodeId": backend_id})
        return True
    except Exception:  # noqa: BLE001
        return False
    finally:
        try:
            session.call("Page.setInterceptFileChooserDialog", {"enabled": False})
        except Exception:  # noqa: BLE001
            pass


def _set_file_via_real_click(session: Session, path: str, labels: list[str]) -> bool:
    """YouTube 专用：用真实鼠标点"上传视频"，再截住它弹出的选文件对话框。

    studio 的按钮是 Web Component（ytcp-button 里套 shadow DOM 的 button），
    用 el.click() 触发不了它自己的处理逻辑，所以这里按坐标发真实鼠标事件，
    让浏览器自己去做命中测试；截不住选文件对话框就当这一步没成功，由调用方换别的路。
    """
    expression = (
        "(() => {" + _DEEP_HELPERS
        + " const labels = " + _js_array(labels) + ";"
        " const nodes = window.__szrFind([\"button\", \"[role=button]\", \"ytcp-button\", \"tp-yt-paper-item\", \"a\", \"div\", \"span\"]);"
        " const hits = [];"
        " for (const el of nodes) {"
        "   const r = el.getBoundingClientRect();"
        "   if (r.width < 24 || r.height < 16) continue;"
        "   if (!window.__szrVisible(el)) continue;"
        "   const text = String(el.innerText || '').trim();"
        "   if (!text || text.length > 16) continue;"
        "   if (!labels.some(label => text === label || text.includes(label))) continue;"
        "   hits.push({ x: r.left + r.width / 2, y: r.top + r.height / 2, area: r.width * r.height });"
        " }"
        " if (!hits.length) return null;"
        " hits.sort((a, b) => a.area - b.area);"
        " return hits[0]; })()"
    )
    try:
        session.clear_events("Page.fileChooserOpened")
        session.call("Page.setInterceptFileChooserDialog", {"enabled": True})
    except Exception:  # noqa: BLE001
        return False
    try:
        spot = session.eval(expression)
        if not isinstance(spot, dict):
            return False
        x = float(spot.get("x") or 0)
        y = float(spot.get("y") or 0)
        if x <= 0 or y <= 0:
            return False
        for kind in ("mouseMoved", "mousePressed", "mouseReleased"):
            session.call("Input.dispatchMouseEvent",
                         {"type": kind, "x": x, "y": y, "button": "left", "clickCount": 1})
            time.sleep(0.15)
        params = session.read_event("Page.fileChooserOpened", 10.0)
        backend_id = int(params.get("backendNodeId") or 0)
        if not backend_id:
            return False
        session.call("DOM.setFileInputFiles", {"files": [path], "backendNodeId": backend_id})
        return True
    except Exception:  # noqa: BLE001
        return False
    finally:
        try:
            session.call("Page.setInterceptFileChooserDialog", {"enabled": False})
        except Exception:  # noqa: BLE001
            pass


# 上传区一般是"拖拽视频到此"那一块。微博那种页面常驻的 input 其实是图片框：把视频塞进
# input.files 会被页面立刻清空（实测 files 长度马上变回 0），只有把文件真的"拖"进去才会开始上传。
_DROP_TARGET = (
    "(() => {"
    " const vis = (el) => { const r = el.getBoundingClientRect(); return r.width > 80 && r.height > 60; };"
    " const hints = ['拖拽视频', '拖入视频', '将视频拖', '拖拽到此', '拖到这里', '点击上传', '上传视频', '选择视频'];"
    " const nodes = [...document.querySelectorAll('div,section,label,button,a')];"
    # 先把它滚进可视区：元素在视口外时，CDP 的落点会落到浏览器窗口上，
    # Chrome 会把文件当链接打开成新标签页（用户实测：多出一个 final_subtitled.mp4 标签）。
    " const clamp = (v, max) => Math.max(20, Math.min(max - 20, v));"
    " for (const hint of hints) {"
    "   for (const el of nodes) {"
    "     if (!vis(el)) continue;"
    "     if (!String(el.innerText || '').includes(hint)) continue;"
    "     try { el.scrollIntoView({ block: 'center', inline: 'center' }); } catch (e) {}"
    "     const r = el.getBoundingClientRect();"
    "     if (r.width < 80 || r.height < 60) continue;"
    "     return { x: Math.round(clamp(r.left + r.width / 2, window.innerWidth)),"
    "              y: Math.round(clamp(r.top + r.height / 2, window.innerHeight)), hint };"
    "   }"
    " }"
    " return null; })()"
)

_UPLOAD_STARTED = (
    "(() => {"
    " const files = [...document.querySelectorAll('input[type=file]')].some(el => el.files && el.files.length);"
    " const vids = [...document.querySelectorAll('video')].some(v => String(v.currentSrc || v.src || '').length > 0);"
    " const size = /\\d+(\\.\\d+)?\\s*(MB|GB|KB)\\s*\\//i.test(String(document.body.innerText || ''));"
    " return files || vids || size; })()"
)


def _upload_started(session: Session, seconds: float = 8.0) -> bool:
    """页面是不是真的收下了这个视频：文件还在 input 里、出现预览、或显示上传体积。"""
    deadline = time.time() + seconds
    while time.time() < deadline:
        try:
            if session.eval(_UPLOAD_STARTED):
                return True
        except Exception:  # noqa: BLE001
            pass
        time.sleep(0.8)
    return False


def _drop_file(session: Session, path: str) -> bool:
    """把本地文件"拖"进上传区（CDP 的 dragEnter / dragOver / drop + files）。

    走的页面自己的 drop 处理，和"往 input 里塞文件"是两条路；微博只有这条路能成。
    """
    try:
        spot = session.eval(_DROP_TARGET)
    except Exception:  # noqa: BLE001
        return False
    if not isinstance(spot, dict):
        return False
    data = {"items": [{"mimeType": "text/plain", "data": ""}], "files": [path], "dragOperationsMask": 1}
    try:
        for kind in ("dragEnter", "dragOver", "drop"):
            session.call("Input.dispatchDragEvent", {
                "type": kind, "x": int(spot.get("x") or 0), "y": int(spot.get("y") or 0), "data": data,
            })
            time.sleep(0.6)
    except Exception:  # noqa: BLE001
        return False
    return _upload_started(session, 10.0)


def _attach_video(session: Session, config: dict[str, Any], path: str, timeout: float = 60.0) -> str:
    """把视频文件交给上传页，成功返回 ok。

    上传框是页面渲染出来的（视频号要好几秒），一进页面就找会误报"没找到上传入口"，
    所以这里轮询等它出现；等不到再退回"点上传按钮 + 截选文件对话框"和"直接拖进去"两条路。
    """
    selectors_list = config.get("file") or ["input[type=file]"]
    labels = list(config.get("upload_click") or []) or ["上传视频", "选择文件", "点击上传", "本地上传", "选取文件"]
    # 微博这类页面：常驻的那个 input 只是图片框，把文件塞进去页面一点反应都没有
    # （实测塞完 input.files 立刻被清空），只有"把文件拖到上传区"才会真的开始上传。
    if config.get("drop_first") and _drop_file(session, path):
        return "ok"
    # YouTube：先等页面把"上传视频"按钮渲染出来，再真实点一次 + 截住选文件对话框。
    if config.get("upload_click_real"):
        labels = list(config.get("upload_click") or []) or ["上传视频", "Upload video"]
        deadline = time.time() + 30
        while time.time() < deadline:
            if _set_file_via_real_click(session, path, labels):
                return "ok"
            time.sleep(1.5)
    if config.get("upload_click_first") and _set_file_via_chooser(session, path, labels):
        return "ok"
    start = time.time()
    tried_click = False
    while time.time() - start < timeout:
        if _mark_file_input(session, selectors_list) and _set_file(session, path):
            return "ok"
        if not tried_click and time.time() - start > 8:
            tried_click = True
            if _set_file_via_chooser(session, path, labels):
                return "ok"
        time.sleep(1.5)
    # 兜底：最后再拖一次（有的平台只有拖拽这条路认本地文件）。
    if _drop_file(session, path):
        return "ok"
    return "notfound"


def _mark_image_input(session: Session, index: int | None = None) -> bool:
    """给封面用的图片选择框打标记（视频选择框打的是另一个标记，互不影响）。

    页面上常常有好几个隐藏的图片框：实测抖音是"每个格子临时建一个"，真正生效的是最后
    新建的那个（挑第一个塞进去，页面会把文件清掉）。所以优先挑：弹窗里的 > 最后出现的 > 第一个。
    index 给了就固定挑第 index 个（百家号这种"两个格子各一个 input"的平台要按顺序对上）。
    """
    expression = (
        "(() => {" + _DEEP_HELPERS
        + " const pool = window.__szrFind([\"input[type='file']\"]).filter(el => {"
        "   const accept = String(el.accept || '').toLowerCase();"
        "   return accept.includes('image') || accept.includes('.jpg') || accept.includes('.png') || accept.includes('.jpeg'); });"
        " if (!pool.length) return false;"
        + (f" const pick = pool[Math.min({int(index)}, pool.length - 1)];"
           if index is not None else
           " const inModal = pool.filter(el => el.closest(" + json.dumps(_MODAL_SELECTOR) + "));"
           " const pick = inModal.length ? inModal[inModal.length - 1] : pool[pool.length - 1];")
        +
        " pool.forEach(el => el.removeAttribute('data-szr-cover'));"
        " pick.setAttribute('data-szr-cover', '1'); return true; })()"
    )
    try:
        return bool(session.eval(expression))
    except Exception:  # noqa: BLE001
        return False


def _read_account_name(session: Session, selectors_list: Any) -> str:
    """尽量从页面右上角读出当前登录账号的昵称（只读页面文字，不碰任何凭证）。"""
    expression = (
        "(() => {" + _DEEP_HELPERS
        + " const sels = " + _js_array(selectors_list or []) + ";"
        " const pick = (el) => el && window.__szrVisible(el) && String(el.innerText || el.textContent || '').trim();"
        " const byConfig = window.__szrFind(sels).find(pick);"
        " const generic = window.__szrFind([\"[class*='nickname']\", \"[class*='nick-name']\", \"[class*='user-name']\","
        "   \"[class*='userName']\", \"[class*='account-name']\", \"[class*='finder-nick']\"]).find(pick);"
        " const el = byConfig || generic;"
        " if (!el) return '';"
        " const text = String(el.innerText || el.textContent || '').trim();"
        " return text.length > 24 ? '' : text; })()"
    )
    deadline = time.time() + 5
    while time.time() < deadline:
        try:
            value = str(session.eval(expression) or "").strip()
        except Exception:  # noqa: BLE001
            value = ""
        if value:
            return value
        time.sleep(1.0)
    return ""


def _fill_field(session: Session, selectors_list: Any, text: str, pick: str = "first",
                _retry: bool = True) -> str:
    """填标题 / 正文。普通输入框直接写 value；富文本编辑器逐段真实按键输入。

    以前是把整段文本交给 execCommand('insertText')，在 Quill 编辑器（B站简介、
    小红书正文）里换行会被解析成乱码，或者只留下第一段，所以改成：
    先清空 → 每段 Input.insertText → 段与段之间按一次 Enter。

    清空必须走编辑器认的路：既不能 el.textContent = ''，也不能对 Draft.js 用
    execCommand('selectAll' / 'delete')。实测 TikTok 的描述框就是 Draft.js，这两种做法
    都会把它自己的渲染节点砸掉 —— 之后输入的文字只进 Draft 状态（右下角计数器照涨到
    144/4000），编辑器却一片空白，也就是用户报的"填了却不显示"。改成真实鼠标点进去 +
    Ctrl+A + Backspace 之后，清空和重填都是 DOM 与状态同步的（实测 0/4000 → 18/4000）。
    """
    probe = (
        "(() => {" + _DEEP_HELPERS
        + _pick_snippet(selectors_list, pick) + " const value = "
        + json.dumps(text, ensure_ascii=False) + ";"
        " if (!el) return 'missing'; el.focus();"
        " if (el.tagName === 'INPUT' || el.tagName === 'TEXTAREA') {"
        "   const proto = el.tagName === 'TEXTAREA' ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype;"
        "   const setter = Object.getOwnPropertyDescriptor(proto, 'value').set;"
        "   setter.call(el, value);"
        "   el.dispatchEvent(new Event('input', { bubbles: true }));"
        "   el.dispatchEvent(new Event('change', { bubbles: true }));"
        "   return 'ok'; }"
        # Draft.js（TikTok 的描述框）不能碰 execCommand：实测 selectAll+delete 会把它自己的
        # 渲染节点砸掉，之后文字只进 Draft 状态（右下角计数器照涨），编辑器却一片空白。
        # 这种编辑器交给真人按键清空。
        " if (el.closest('.DraftEditor-root') || /DraftEditor/.test(String(el.className))) return 'draft';"
        " document.execCommand('selectAll'); document.execCommand('delete');"
        " el.dispatchEvent(new InputEvent('input', { bubbles: true }));"
        " return 'rich'; })()"
    )
    try:
        kind = str(session.eval(probe) or 'missing')
    except Exception:  # noqa: BLE001
        return 'error'
    if kind not in {"rich", "draft"}:
        return kind
    if kind == "draft":
        if not _clear_rich_field(session, selectors_list, pick, real_click=True):
            return "error"
    elif _rich_text_length(session, selectors_list, pick):
        # execCommand 清不干净的编辑器（实测抖音）还留着旧字，就再上真人按键清一遍，
        # 否则同一个页面填第二次正文会跟旧内容叠在一起。
        _clear_rich_field(session, selectors_list, pick)
    lines = str(text).split("\n")
    try:
        for index, line in enumerate(lines):
            if line:
                # 每段之前重新定位 + 光标归尾：不然被别的控件抢走焦点，后半段会填到别的框里。
                _focus_end(session, selectors_list, pick)
                session.call("Input.insertText", {"text": line})
                time.sleep(0.15)
            if index < len(lines) - 1:
                _press_enter(session)
                time.sleep(0.15)
    except Exception:  # noqa: BLE001
        return 'error'
    # 回读校验：文字得真的在目标框里。实测有的平台会在填写过程中把焦点挪走，
    # 后半段跑到别的输入框（标题框里堆满正文），这种情况清掉重填一次。
    if _retry and not _field_has_text(session, selectors_list, pick, str(text)):
        return _fill_field(session, selectors_list, text, pick, _retry=False)
    return 'ok'


def _field_has_text(session: Session, selectors_list: Any, pick: str, want: str) -> bool:
    """目标框里是不是真的有我们填的那段字（按长度粗略判定，容忍平台自己的排版 / 话题转换）。"""
    expression = (
        "(() => {" + _DEEP_HELPERS
        + _pick_snippet(selectors_list, pick)
        + " if (!el) return 0;"
        " const text = String(el.value !== undefined && el.tagName !== 'DIV'"
        "   ? el.value : (el.innerText || el.textContent || ''));"
        " return text.replace(/\\s+/g, '').length; })()"
    )
    try:
        got = int(session.eval(expression) or 0)
    except Exception:  # noqa: BLE001
        return True
    expect = len(str(want).replace("\n", "").replace(" ", "").strip())
    if expect <= 4:
        return got > 0
    return got >= expect * 0.6


def _focus_tag_input(session: Session, selectors_list: Any, pick: str = "first") -> bool:
    expression = (
        "(() => {" + _DEEP_HELPERS
        + _pick_snippet(selectors_list, pick)
        + " if (!el) return false; el.focus(); return true; })()"
    )
    try:
        return bool(session.eval(expression))
    except Exception:  # noqa: BLE001
        return False


def _click_text(session: Session, labels: list[str]) -> bool:
    """按可见文字点一个按钮（只点封面上传这类明确按钮，找不到就当没这一步）。"""
    expression = (
        "(() => {" + _DEEP_HELPERS
        + " const labels = " + _js_array(labels) + ";"
        " const nodes = window.__szrFind([\"button\", \"[role=button]\", \"a\", \"div\", \"span\"]);"
        " for (const el of nodes) {"
        "   if (!window.__szrVisible(el)) continue;"
        "   const button = el.closest('button,[role=button]');"
        "   if (button && (button.disabled || button.getAttribute('aria-disabled') === 'true')) continue;"
        "   const text = String(el.innerText || '').trim();"
        "   if (!text || text.length > 12) continue;"
        "   if (labels.some(label => text === label || text.includes(label))) { el.click(); return true; }"
        " }"
        " return false; })()"
    )
    try:
        return bool(session.eval(expression))
    except Exception:  # noqa: BLE001
        return False


_MODAL_SELECTOR = ("[role=dialog],[class*=modal],[class*=Modal],[class*=dialog],"
                  "[class*=Dialog],[class*=drawer],[class*=Drawer]")

# 没单独配 cover_click 的平台用这一组（顺序=尝试顺序）
_COVER_ENTRY_LABELS = ("添加封面", "上传封面", "编辑封面", "更换封面", "设置封面", "选择封面")

# 页面自己说上传失败了就照实报出来。实测百家号对清晰度不够的视频会直接失败
# （"上传失败，不支持上传<360p清晰度视频"），以前还是会填完表单并报"已填好"。
_UPLOAD_FAIL_HINTS = ("上传失败", "不支持上传", "视频上传失败", "上传出错", "转码失败")
# 微博这类平台报错是接口原文（实测"init 失败 AxiosError ... 403 error: abnormal account"），
# 也一并认出来，别让它悄悄变成"封面没填上"。
_UPLOAD_FAIL_HINTS = _UPLOAD_FAIL_HINTS + ("init 失败", "AxiosError", "abnormal account", "失败原因")


def _platform_limits(platform_id: str) -> dict[str, Any]:
    """拿平台的字数上限。和「AI 写文案」用的是同一张表，改一处两边都跟着变。"""
    try:
        for item in publish_platforms():
            if str(item.get("id")) == str(platform_id):
                return item
    except Exception:  # noqa: BLE001
        pass
    return {}


def _upload_failure_note(session: Session) -> str:
    """页面上有没有"上传失败"这类提示（有就返回它对用户说的那句话）。"""
    expression = (
        "(() => {" + _DEEP_HELPERS
        + " const hints = " + _js_array(_UPLOAD_FAIL_HINTS) + ";"
        " const nodes = window.__szrFind(['div', 'span', 'p', 'section']);"
        " for (const el of nodes) {"
        "   if (!window.__szrVisible(el)) continue;"
        "   const text = String(el.innerText || '').trim();"
        "   if (!text || text.length > 120) continue;"
        "   if (hints.some(h => text.includes(h))) return text.slice(0, 90); }"
        " return ''; })()"
    )
    try:
        return str(session.eval(expression) or "")
    except Exception:  # noqa: BLE001
        return ""


def _wait_for_fields_or_error(session: Session, config: dict[str, Any],
                              seconds: float) -> tuple[bool, str]:
    """等填写框出现；期间页面自己报了上传失败就立刻返回，别干等下去。

    实测微博上传被平台拒（"无权上传 / abnormal account"）时，页面永远不会出现填写框，
    以前要在这里等满 240 秒，用户那边看就是"卡住不动"。
    """
    selectors_list = config.get("wait") or [
        "input[placeholder*='标题']",
        "[contenteditable]:not([contenteditable='false'])",
        "textarea",
    ]
    deadline = time.time() + seconds
    while time.time() < deadline:
        if _wait_for(session, selectors_list, 1.5):
            return True, ""
        note = _upload_failure_note(session)
        if note:
            return False, note
        time.sleep(1.0)
    return False, ""


def _real_click_text(session: Session, labels: list[str], scope: str = "") -> bool:
    """按可见文字，用**真实鼠标**点一次。

    为什么不能用 el.click()：抖音 / TikTok / B站 / 小红书的封面入口都是 React 上的事件，
    合成点击点不动 —— 实测 TikTok 的"编辑封面"用 el.click() 毫无反应，真实鼠标一点就
    弹出封面弹窗；B站的"添加封面"、小红书的"编辑封面"同理。
    scope 用来把查找范围限制在弹窗里（点"保存 / 完成"时必须这样，页面上别处也有同名按钮）。
    只认"整段文字完全等于标签"的元素，避免点到小红书那种"设置封面"小标题。
    """
    expression = (
        "(() => {" + _DEEP_HELPERS
        + " const labels = " + _js_array(labels) + ";"
        " const sel = 'button, [role=button], div, span, label, a';"
        # 弹窗类容器页面上往往不止一个（还有淡出中的、空壳的），所以把范围里的容器全扫一遍。
        # 必须用 __szrFindIn（深度查询）：视频号整块界面在 shadow root 里，
        # document.querySelectorAll / 元素自身的 querySelectorAll 都跨不过那道边界。
        " const roots = " + (f"window.__szrFind([{json.dumps(scope)}])" if scope else "[document]") + ";"
        " const nodes = [];"
        " for (const root of roots) {"
        "   nodes.push(...window.__szrFindIn(root, [sel])); }"
        " const exact = []; const loose = [];"
        " for (const el of nodes) {"
        "   if (!window.__szrVisible(el)) continue;"
        "   const button = el.closest('button,[role=button]');"
        "   if (button && (button.disabled || button.getAttribute('aria-disabled') === 'true')) continue;"
        "   const text = String(el.innerText || '').trim();"
        "   const r = el.getBoundingClientRect();"
        "   if (r.width < 20 || r.height < 12) continue;"
        "   if (text && text.length <= 10 && labels.some(label => text === label)) {"
        "     exact.push({ el: el, area: r.width * r.height }); continue; }"
        # 兜底：格子的标题常写成"个人空间封面（16:9）"这种，精确匹配点不到；限制长度避免点到整块区域。
        "   if (text && text.length <= 20 && labels.some(label => text.includes(label))) {"
        "     loose.push({ el: el, area: r.width * r.height }); } }"
        " const hits = exact.length ? exact : loose;"
        " if (!hits.length) return null;"
        " hits.sort((a, b) => a.area - b.area);"
        # 弹窗里的"保存 / 完成"常常在可视区下面（实测 B站的完成按钮 y 落在窗口外，
        # elementFromPoint 直接返回 null，真实鼠标点在空处），先滚进视野再量坐标。
        " const el = hits[0].el; try { el.scrollIntoView({ block: 'center', inline: 'center' }); } catch (e) {}"
        " const r = el.getBoundingClientRect();"
        " return { x: r.left + r.width / 2, y: r.top + r.height / 2 }; })()"
    )
    try:
        spot = session.eval(expression)
    except Exception:  # noqa: BLE001
        return False
    if not isinstance(spot, dict):
        return False
    x = float(spot.get("x") or 0)
    y = float(spot.get("y") or 0)
    if x <= 0 or y <= 0:
        return False
    try:
        for kind in ("mouseMoved", "mousePressed", "mouseReleased"):
            session.call("Input.dispatchMouseEvent",
                         {"type": kind, "x": x, "y": y, "button": "left", "clickCount": 1})
            time.sleep(0.12)
    except Exception:  # noqa: BLE001
        return False
    time.sleep(0.6)
    return True


def _real_click_selector(session: Session, selector: str, index: int = 0) -> bool:
    """按 CSS 选择器用真实鼠标点一次（比按文字找更准：平台的封面入口往往没有唯一文字，
    实测视频号的封面是 `div.edit-btn` 这种只有 class 能区分的按钮）。

    index 用来点"第几个匹配"：抖音有两个封面控件（竖 / 横），点第一个会把横图塞进竖格。
    """
    try:
        spot = session.eval(
            "(() => {" + _DEEP_HELPERS
            + " const list = window.__szrFind([" + json.dumps(selector) + "])"
            ".filter(el => window.__szrVisible(el));"
            f" const el = list[{int(index)}];"
            " if (!el) return null;"
            " try { el.scrollIntoView({ block: 'center', inline: 'center' }); } catch (e) {}"
            " const r = el.getBoundingClientRect();"
            " if (r.width < 8 || r.height < 8) return null;"
            " return { x: r.left + r.width / 2, y: r.top + r.height / 2 }; })()")
    except Exception:  # noqa: BLE001
        return False
    if not isinstance(spot, dict):
        return False
    x = float(spot.get("x") or 0)
    y = float(spot.get("y") or 0)
    if x <= 0 or y <= 0:
        return False
    try:
        for kind in ("mouseMoved", "mousePressed", "mouseReleased"):
            session.call("Input.dispatchMouseEvent",
                         {"type": kind, "x": x, "y": y, "button": "left", "clickCount": 1})
            time.sleep(0.12)
    except Exception:  # noqa: BLE001
        return False
    time.sleep(0.8)
    return True


def _click_cover_card(session: Session, label: str, other_labels: list[str]) -> bool:
    """从卡片标题向上找本卡片的编辑按钮/缩略图，不依赖横竖排列顺序。"""
    try:
        spot = session.eval(
            "(() => {" + _DEEP_HELPERS
            + " const norm = s => String(s || '').replace(/[\\s：]/g, c => c === '：' ? ':' : '');"
            " const label = norm(" + json.dumps(label) + ");"
            " const others = " + _js_array(other_labels) + ";"
            " const nodes = window.__szrFind(['div,span,label,p']);"
            " const labels = nodes.filter(el => window.__szrVisible(el) && norm(el.innerText).includes(label)"
            "   && norm(el.innerText).length <= label.length + 5);"
            " const hits = new Set();"
            " for (const title of labels) {"
            "   let card = title;"
            "   for (let n = 0; card && n < 5; n++, card = card.parentElement) {"
            "     const text = norm(card.innerText);"
            "     if (others.some(s => text.includes(norm(s)))) break;"
            "     const edits = window.__szrFindIn(card, ['button,div,span,a']).filter(el =>"
            "       window.__szrVisible(el) && norm(el.innerText) === '编辑');"
            "     edits.sort((a,b) => a.getBoundingClientRect().width * a.getBoundingClientRect().height"
            "       - b.getBoundingClientRect().width * b.getBoundingClientRect().height);"
            "     const images = window.__szrFindIn(card, ['img']).filter(el => {"
            "       const r = el.getBoundingClientRect(); return r.width >= 60 && r.height >= 60; });"
            "     const controls = window.__szrFindIn(card, [\"[class*='coverControl-']\"])"
            ".filter(el => window.__szrVisible(el));"
            "     const target = edits[0] || (controls.length === 1 ? controls[0] : null)"
            "       || (images.length === 1 ? images[0] : null);"
            "     if (target) { hits.add(target); break; }"
            "   }"
            " }"
            " if (hits.size !== 1) return null;"
            " const el = [...hits][0]; el.scrollIntoView({block:'center',inline:'center'});"
            " const r = el.getBoundingClientRect();"
            " return {x:r.left+r.width/2,y:r.top+r.height/2}; })()")
        if not isinstance(spot, dict):
            return False
        for kind in ("mouseMoved", "mousePressed", "mouseReleased"):
            session.call("Input.dispatchMouseEvent", {
                "type": kind, "x": float(spot["x"]), "y": float(spot["y"]),
                "button": "left", "clickCount": 1})
            time.sleep(0.12)
        return True
    except Exception:  # noqa: BLE001
        return False


def _preview_cover_ratio(session: Session, config: dict[str, Any]) -> str:
    """按平台当前封面预览框选比例；识别不了就提示手动处理，不能猜竖版。"""
    selector = str(config.get("cover_ratio_selector") or "")
    if not selector:
        return ""
    try:
        measured = session.eval(
            "(() => {" + _DEEP_HELPERS
            + " const nodes = window.__szrFind([" + json.dumps(selector) + "])"
            ".filter(el => window.__szrVisible(el));"
            " if (nodes.length !== 1) return null;"
            " const r = nodes[0].getBoundingClientRect(); return r.width/r.height; })()")
        if not isinstance(measured, (int, float)) or measured <= 0:
            return ""
        ratios = {"4:3": 4/3, "3:4": 3/4, "16:9": 16/9, "9:16": 9/16, "1:1": 1.0}
        nearest = min(ratios, key=lambda key: abs(ratios[key] - measured))
        return nearest if abs(ratios[nearest] - measured) / ratios[nearest] < 0.05 else ""
    except Exception:  # noqa: BLE001
        return ""


def _hover_label(session: Session, label_text: str) -> bool:
    """把鼠标移到某个标签（"封面预览"这类）旁边的那张图上。

    视频号的封面缩略图 class 在不同页面状态下不一样（实测 img.cover-img-vertical 有时抓不到），
    但"封面预览"这个 label 一直在，缩略图就在它那一行里 —— 按 label 找图比按 class 稳。
    """
    try:
        spot = session.eval(
            "(() => {" + _DEEP_HELPERS
            + " const labels = " + _js_array([label_text]) + ";"
              " const anchor = window.__szrFind(['div', 'span']).find(el =>"
              "   window.__szrVisible(el) && labels.includes(String(el.innerText || '').trim()));"
              " if (!anchor) return null;"
              " const row = anchor.closest('div')?.parentElement || anchor.parentElement;"
              " const target = (row && (row.querySelector('img') || row)) || anchor;"
              " const r = target.getBoundingClientRect();"
              " if (r.width < 20 || r.height < 20) return null;"
              " return { x: r.left + r.width / 2, y: r.top + r.height / 2 }; })()")
    except Exception:  # noqa: BLE001
        return False
    if not isinstance(spot, dict):
        return False
    try:
        session.call("Input.dispatchMouseEvent",
                     {"type": "mouseMoved", "x": float(spot["x"]), "y": float(spot["y"])})
    except Exception:  # noqa: BLE001
        return False
    time.sleep(0.8)
    return True


def _hover_css(session: Session, selector: str) -> bool:
    """把鼠标移到某个元素上。小红书要悬停封面缩略图才会冒出"编辑封面"按钮。"""
    try:
        spot = session.eval(
            "(() => { const el = document.querySelector(" + json.dumps(selector) + ");"
            " if (!el) return null; const r = el.getBoundingClientRect();"
            " if (r.width < 10 || r.height < 10) return null;"
            " return { x: r.left + r.width / 2, y: r.top + r.height / 2 }; })()")
    except Exception:  # noqa: BLE001
        return False
    if not isinstance(spot, dict):
        return False
    try:
        session.call("Input.dispatchMouseEvent",
                     {"type": "mouseMoved", "x": float(spot["x"]), "y": float(spot["y"])})
    except Exception:  # noqa: BLE001
        return False
    time.sleep(0.8)
    return True


def _labels_visible(session: Session, labels: list[str]) -> bool:
    """页面上有没有"看得见"的这些文字（用来判断某个编辑器是不是真的打开了）。

    视频号的封面编辑器不打开时，它里面那套"上传封面 / 确定"其实也在 DOM 里，只是不可见；
    光看 DOM 里有没有会误判成"已经打开"，结果文件塞进隐藏框、平台什么都不认。
    """
    expression = (
        "(() => {" + _DEEP_HELPERS
        + " const labels = " + _js_array(labels) + ";"
          " const nodes = window.__szrFind(['button', '[role=button]', 'div', 'span', 'label']);"
          # 宽松一点：编辑器里那块常常是"上传封面"外面还套一层，文字不完全相等；
          # 但也不能匹配到整段大容器（限长 24），否则页面一加载就"看起来打开了"。
          " return nodes.some(el => { if (!window.__szrVisible(el)) return false;"
          "   const text = String(el.innerText || '').trim();"
          "   if (!text || text.length > 24) return false;"
          "   return labels.some(label => text === label || text.includes(label)); }); })()"
    )
    try:
        return bool(session.eval(expression))
    except Exception:  # noqa: BLE001
        return False


def _real_click_in_uploader(session: Session, labels: list[str]) -> bool:
    """在"封面文件框所在的那块容器"里点按钮。

    视频号的封面编辑器不是弹窗，是内嵌的一块（上传封面 / 裁剪封面图 / 取消 / 确定 都在同一个容器里），
    只在弹窗里找"确定"是找不到的：得从刚塞过文件的 input 往上找几层，再在里面点。
    """
    expression = (
        "(() => {" + _DEEP_HELPERS
        + " const input = window.__szrFind([\"input[data-szr-cover='1']\"])[0];"
        " if (!input) return null;"
        " let box = input;"
        " for (let i = 0; i < 6 && box.parentElement; i++) box = box.parentElement;"
        " const labels = " + _js_array(labels) + ";"
        " const hits = [];"
        " for (const el of box.querySelectorAll('button, [role=button], div, span, a')) {"
        "   if (!window.__szrVisible(el)) continue;"
        "   const text = String(el.innerText || '').trim();"
        "   if (!labels.some(label => text === label)) continue;"
        "   const r = el.getBoundingClientRect();"
        "   if (r.width < 20 || r.height < 12) continue;"
        "   hits.push({ el: el, area: r.width * r.height }); }"
        " if (!hits.length) return null;"
        " hits.sort((a, b) => a.area - b.area);"
        " const el = hits[0].el; try { el.scrollIntoView({ block: 'center' }); } catch (e) {}"
        " const r = el.getBoundingClientRect();"
        " return { x: r.left + r.width / 2, y: r.top + r.height / 2 }; })()"
    )
    try:
        spot = session.eval(expression)
    except Exception:  # noqa: BLE001
        return False
    if not isinstance(spot, dict):
        return False
    x = float(spot.get("x") or 0)
    y = float(spot.get("y") or 0)
    if x <= 0 or y <= 0:
        return False
    try:
        for kind in ("mouseMoved", "mousePressed", "mouseReleased"):
            session.call("Input.dispatchMouseEvent",
                         {"type": kind, "x": x, "y": y, "button": "left", "clickCount": 1})
            time.sleep(0.12)
    except Exception:  # noqa: BLE001
        return False
    time.sleep(1.0)
    return True


def _cover_modal_open(session: Session) -> bool:
    """"封面弹窗有没有真的开着"。

    不能只看有没有元素命中弹窗选择器：这些页面常驻着空壳容器，弹窗关闭时也会留一个
    正在淡出的节点（匹配到了但里面啥都没有，实测会把"已经收好了"误判成"还开着"）。
    所以要求：够大 + 里面有文字。

    必须走深度查询：视频号的封面编辑器（div.weui-desktop-dialog）整个长在"无界"的
    shadow root 里，用 document.querySelectorAll 根本看不到 —— 实测它明明开着却一直
    被判成"没开"，于是收尾那步不去点「确认」，封面就永远只是传进了框、没生效。
    """
    expression = (
        "(() => {" + _DEEP_HELPERS
        + " const modals = window.__szrFind([" + json.dumps(_MODAL_SELECTOR) + "]);"
          " return modals.some(el => { const r = el.getBoundingClientRect();"
          "   return r.width > 120 && r.height > 120"
          "     && String(el.innerText || '').trim().length > 0; }); })()"
    )
    try:
        return bool(session.eval(expression))
    except Exception:  # noqa: BLE001
        return False


def _finish_cover(session: Session, config: dict[str, Any] | None = None,
                  slot: dict[str, Any] | None = None) -> bool:
    """文件塞进去之后收尾：抖音 / TikTok / B站 / 小红书 会弹自己的封面裁剪框，
    必须在弹窗里点掉"保存 / 完成"才算真的用上（只塞文件的话弹窗一直挂着，封面没生效）。
    视频号 / 快手 / 微博 / YouTube 这类没有弹窗，塞进去就直接生效，直接算成功。

    配置了 cover_apply_click 的平台只执行其上传面板的确认步骤。
    """
    # 2026-10-04：允许**单个格子**覆盖确认按钮（抖音 4:3 只有它需要显式点「完成」）。
    apply_clicks = [str(item) for item in (
        (slot or {}).get("apply_click") or (config or {}).get("cover_apply_click") or []
    )]
    if apply_clicks:
        for label in apply_clicks:
            deadline = time.time() + 45.0
            clicked = False
            while time.time() < deadline:
                if _real_click_text(session, [label], scope=_MODAL_SELECTOR):
                    clicked = True
                    break
                time.sleep(1.0)
            if not clicked:
                return False
            time.sleep(2.5)
        deadline = time.time() + 90.0
        while time.time() < deadline and _cover_modal_open(session):
            time.sleep(1.0)
        return not _cover_modal_open(session)
    # 有的平台本身就是"上传即生效"，它那个上传面板一直是开着的（YouTube Studio 的
    # "详细信息"整块就是常驻弹层）—— 按"弹窗没关就是失败"判会一直等到超时，
    # 于是封面明明传上去了、结果却报失败。
    if (config or {}).get("cover_no_confirm"):
        time.sleep(2.0)
        return True
    if not _cover_modal_open(session):
        time.sleep(1.5)  # 抖音是先收下文件、裁剪框稍后才弹出来
        if not _cover_modal_open(session):
            # 没有弹窗也不代表完事：视频号/小红书这类内嵌编辑器，"确定/完成"就在上传框那块容器里。
            clicked = _real_click_in_uploader(session, ["确定", "完成", "保存", "确认"])
            if (config or {}).get("cover_require_confirm"):
                if not clicked:
                    return False
                labels = list((config or {}).get("cover_editor_labels") or [])
                deadline = time.time() + 8.0
                while labels and _labels_visible(session, labels) and time.time() < deadline:
                    time.sleep(0.5)
                return not labels or not _labels_visible(session, labels)
            return True
    deadline = time.time() + 90.0
    while time.time() < deadline:
        if not _cover_modal_open(session):
            return True
        # 视频号的封面编辑器按的是「确认」（不是「确定」），漏了它封面就只是"传进了框"没生效。
        for label in ("保存", "完成", "确定", "确认"):
            if _real_click_text(session, [label], scope=_MODAL_SELECTOR):
                break
        check_until = min(deadline, time.time() + 5.0)
        while time.time() < check_until and _cover_modal_open(session):
            time.sleep(1.0)
    return not _cover_modal_open(session)


def _cover_path(config: dict[str, Any], payload: dict[str, Any]) -> str:
    """按平台习惯挑封面：横版平台用 16:9，竖版平台用 9:16；缺一张就退另一张。"""
    kind = str(config.get("cover_kind") or "portrait")
    other = "landscape" if kind == "portrait" else "portrait"
    for key in (f"cover_{kind}", f"cover_{other}"):
        value = str(payload.get(key) or "").strip()
        if value and Path(value).is_file():
            return value
    return ""


def _cover_sources(payload: dict[str, Any]) -> tuple[str, str]:
    """用户的封面原图：(横版系, 竖版系)；只有一张时两张都用它。

    优先用他按比例单独准备的那几张（新版界面上四种尺寸各存一张），
    再退回老的横版 / 竖版两张。
    """
    landscape = (_exact_cover(payload, "16:9") or _exact_cover(payload, "4:3")
                 or str(payload.get("cover_landscape") or "").strip())
    portrait = (_exact_cover(payload, "9:16") or _exact_cover(payload, "3:4")
                or str(payload.get("cover_portrait") or "").strip())
    landscape = landscape if landscape and Path(landscape).is_file() else ""
    portrait = portrait if portrait and Path(portrait).is_file() else ""
    return landscape or portrait, portrait or landscape


def _exact_cover(payload: dict[str, Any], ratio: str) -> str:
    """用户在这个比例上单独准备的那张封面（有就用它，标题不会被裁）。"""
    covers = payload.get("covers")
    if isinstance(covers, dict):
        value = str(covers.get(ratio) or "").strip()
        if value and Path(value).is_file():
            return value
    legacy = {"16:9": "cover_landscape", "9:16": "cover_portrait"}.get(str(ratio))
    if legacy:
        value = str(payload.get(legacy) or "").strip()
        if value and Path(value).is_file():
            return value
    return ""


def _payload_cover_files(payload: dict[str, Any]) -> list[str]:
    """payload 里所有封面文件（不看 key 名字，先都捞出来）。"""
    found: list[str] = []
    covers = payload.get("covers")
    if isinstance(covers, dict):
        found.extend(str(value) for value in covers.values() if str(value or "").strip())
    for key in ("cover_landscape", "cover_portrait"):
        value = str(payload.get(key) or "").strip()
        if value:
            found.append(value)
    return [item for item in found if Path(item).is_file()]


def _cover_orientation(path: str) -> str:
    """这张封面是竖的还是横的 —— 按**真实像素**判断，不信文件名里的 3x4 / 4x3。"""
    try:
        from PIL import Image  # noqa: PLC0415

        with Image.open(path) as image:
            return "portrait" if image.height > image.width else "landscape"
    except Exception:  # noqa: BLE001
        return ""


def _ratio_distance(path: str, want: str) -> float:
    """这张图的宽高比离目标比例差多远（越小越像）。

    2026-09-29 加：封面兜底以前是"取第一个同方向的"，4:3 的格子会拿到 16:9 那张 ——
    用户报的"某一个比例上传成另一个比例"就是这个。现在按这个距离挑最接近的一张。
    读不出尺寸就排到最后（返回一个大数），不影响其它候选。
    """
    try:
        from PIL import Image  # noqa: PLC0415

        with Image.open(path) as image:
            actual = image.width / max(1, image.height)
    except Exception:  # noqa: BLE001
        return 99.0
    try:
        left, right = (float(part) for part in str(want).split(":"))
        target = left / max(0.001, right)
    except (TypeError, ValueError):
        return 99.0
    return abs(actual - target)


def _slot_cover_file(config: dict[str, Any], payload: dict[str, Any],
                     sources: tuple[str, str], ratio: str) -> str:
    """挑这个格子该用的图：横版系比例（16:9 / 4:3）用横版原图，竖版系（3:4 / 9:16）用竖版原图，
    再按平台要的比例居中裁一版（快手这种没要求的就原样用）。
    """
    landscape, portrait = sources
    want = str(ratio or "source").strip()
    exact = _exact_cover(payload, want) if want not in ("", "source") else ""
    if exact:
        return exact  # 用户专门按这个比例准备的图，直接用（不会裁掉画面里的标题）
    # 关键一条（用户实测踩过）：竖版格子绝不能喂横版图 —— 不管 payload 里 key 怎么写的，
    # 按**真实像素方向**把同方向的封面捞出来用；一个竖版封面都没有就别填这个格子
    # （抖音会用它自己的视频帧当封面），也别拿横版图硬塞进去被裁成半截。
    if want in ("3:4", "9:16", "16:9", "4:3"):
        want_kind = "portrait" if want in ("3:4", "9:16") else "landscape"
        # 2026-09-29：以前是"取第一个同方向的封面"，于是 4:3 的格子常常拿到 16:9 那张
        # （用户报"某一个比例上传成另一个比例"）。改成按**宽高比最接近**的挑；
        # 方向不同的一律不要（竖版格子绝不喂横版图）。
        candidates = [item for item in _payload_cover_files(payload)
                      if _cover_orientation(item) == want_kind]
        if not candidates:
            return ""
        return min(candidates, key=lambda item: _ratio_distance(item, want))
    kind = str(config.get("cover_kind") or "portrait")
    if want in ("", "source"):
        base = portrait if kind == "portrait" else landscape
        return base or landscape or portrait
    if want == "1:1":
        return landscape or portrait  # 后续 cover_fit 补边，不能先裁掉文字。
    base = (portrait or landscape) if want in ("3:4", "9:16") else (landscape or portrait)
    if not base:
        return ""
    try:
        made = cover_variant(base, want)
    except Exception:  # noqa: BLE001  裁图失败就用原图，别把这一步搞成硬失败
        made = ""
    return made or base


def _fill_cover_slot(session: Session, path: str, config: dict[str, Any], slot: dict[str, Any]) -> bool:
    """把一张封面塞进"当前这个格子"。多比例平台按格子挨个调用，最后统一收尾点保存。

    顺序很重要：先点平台的封面入口把弹窗打开（B站"添加封面"、TikTok"编辑封面"、
    小红书悬停后出现的"编辑封面"），再点这个格子的标题切到对应格子（B站"个人空间封面"、
    抖音"横封面"），最后才塞文件。
    """
    openers = [str(item) for item in (config.get("cover_click") or _COVER_ENTRY_LABELS)]
    slot_labels = [str(item) for item in (slot.get("click") or [])]
    # 编辑器打开后要先切它自己的页签（快手是"封面截取 / 上传封面"两页，默认停在封面截取，
    # 那一页没有收图的口子），切完才有"上传图片"和它自己的文件框。
    editor_tabs = [str(item) for item in (config.get("cover_tab") or [])]
    # 封面入口没有文字（快手就是"点封面缩略图本身"）时按选择器点：平台级 cover_selector
    # 给所有格子用，格子自己也带 selectors 的话并进来。
    selectors = [str(item) for item in (config.get("cover_selector") or [])]
    selectors += [str(item) for item in (slot.get("selectors") or [])]
    # 同一组选择器要点第几个（抖音：0=竖封面控件、1=横封面控件）
    selector_index = int(slot.get("selector_index") or 0)
    # 页面给每个格子各配一个图片框时（百家号），按槽位顺序对上号，别都塞进最后一个。
    raw_index = slot.get("input_index")
    input_index = int(raw_index) if raw_index is not None else None
    # 有的平台（视频号）必须先把它自己的封面编辑器点开才认文件：编辑器没开就别塞隐藏框。
    editor_labels = [str(item) for item in (slot.get("editor_labels")
                                           or config.get("cover_editor_labels") or [])]
    hover = str(slot.get("hover") or config.get("cover_hover") or "")
    hover_label = str(slot.get("hover_label") or config.get("cover_hover_label") or "")
    # 编辑器出现要等多久：抖音实测点完格子要十几秒才把编辑器渲染出来（视频大/平台忙时更久）。
    editor_wait = float(config.get("cover_editor_wait") or 8.0)
    # 0) 页面上本来就有图片框（抖音 / 视频号 / 快手 / 百家号 / 微博 / YouTube 的单张封面）
    #    抖音那种"每个格子临时建文件框"的页面不吃这一套（随手塞进去会被它清掉、还假装成功），
    #    所以给它留一个开关，直接走"点开封面编辑器"的正路。
    # 只有明确验证过"页面上的图片框平台真的认"的平台才走这条捷径：实测视频号 / 快手 /
    # 百家号 / 抖音 都不认 —— 文件塞进它们的隐藏框里接口返回成功，平台那头其实什么都没收到
    # （用户看到的就是"封面一个都没传上去"）。所以默认关掉。
    if config.get("cover_direct_input", False) and _cover_try_upload(session, path, 2.0):
        return True
    upload_labels = [str(item) for item in (config.get("cover_upload_click") or _COVER_UPLOAD_LABELS)]
    card_label = str(slot.get("card_label") or "")
    if card_label:
        # 独立入口只点一次；禁止再落入通用入口和比例文字的重复点击路径。
        others = [str(item["card_label"]) for item in config.get("cover_slots", [])
                  if item.get("card_label") and item["card_label"] != card_label]
        if not _click_cover_card(session, card_label, others):
            return False
        deadline = time.time() + editor_wait
        while editor_labels and not _labels_visible(session, editor_labels) and time.time() < deadline:
            # 视频号第二张卡片会先询问是否复用素材；直接编辑才能独立上传。
            followup = config.get("cover_entry_followup") or []
            if followup:
                _real_click_text(session, followup)
            time.sleep(0.5)
        if editor_labels and not _labels_visible(session, editor_labels):
            return False
        # 2026-10-04：这一格必须真的切到"它自己的"编辑器才允许塞图。
        # 抖音实测：4:3 那格如果卡片没点中，对话框还停在"设置竖封面"，
        # 于是 4:3 的图被塞进竖封面格子（用户报的"4:3 上传错了"）。
        expect_label = str(slot.get("expect_label") or "")
        if expect_label:
            wait_until = time.time() + editor_wait
            while time.time() < wait_until and not _labels_visible(session, [expect_label]):
                time.sleep(0.5)
            if not _labels_visible(session, [expect_label]):
                print(f"[封面] {config.get('name') or ''} 槽位 {slot.get('ratio')} "
                      f"没能切到「{expect_label}」（对话框还是另一格），这一格跳过不塞图", flush=True)
                return False
        return _cover_upload_via_chooser(session, path, upload_labels,
                                        selectors=config.get("cover_upload_selectors"))
    # 有的平台没有弹窗：点「上传封面」就是直接弹系统选文件框（微博就是）。
    # 那种平台必须在"点开入口"这一步就先把选文件框截住，否则会弹出真系统窗、页面卡住。
    if config.get("cover_upload_first") and _cover_upload_via_chooser(session, path, upload_labels):
        return True
    for attempt in range(3):
        # 1) 有的入口要先把鼠标移上去才浮出来（视频号的封面"编辑"就是），所以 hover 排在最前面。
        if hover_label:
            _hover_label(session, hover_label)
        if hover:
            _hover_css(session, hover)
        # 1b) 平台用 class 才能区分入口时，按选择器点（视频号封面就是 div.edit-btn 这种）
        for selector in selectors:
            if _real_click_selector(session, selector, selector_index):
                print(f"[封面入口] 点第 {selector_index + 1} 个「{selector}」", flush=True)
                time.sleep(2.0 if attempt == 0 else 1.2)
                break
        # 2) 弹窗还没开就先把它点出来（B站"添加封面"、TikTok"编辑封面"、小红书悬停后的"编辑封面"）
        if not _cover_modal_open(session):
            for label in openers:
                if _real_click_text(session, [label]):
                    time.sleep(2.0 if attempt == 0 else 1.2)
                    break
        # 需要"编辑器真的打开"的平台：点完之后等它渲染出来（实测视频号的编辑器是异步出现的；
        # 等太早会以为没开，于是又点一次，反倒把刚打开的编辑器关掉）。
        if editor_labels:
            deadline = time.time() + editor_wait
            while time.time() < deadline and not _labels_visible(session, editor_labels):
                time.sleep(0.5)
        # 2b) 切编辑器自己的页签（有配才切）。
        reselect = config.get("cover_reselect") or []
        if reselect and _cover_modal_open(session):
            if _real_click_text(session, reselect, scope=_MODAL_SELECTOR):
                time.sleep(1.2)
        if editor_tabs and _cover_modal_open(session):
            for label in editor_tabs:
                _real_click_text(session, [label])
                time.sleep(1.2)
        replace_labels = config.get("cover_replace_click") or []
        if replace_labels and _cover_modal_open(session):
            if _real_click_text(session, replace_labels, scope=_MODAL_SELECTOR):
                time.sleep(0.6)
        if _cover_modal_open(session):
            for selector in config.get("cover_replace_selectors") or []:
                if _real_click_selector(session, selector):
                    time.sleep(0.6)
        # 3) 多比例平台：**必须先切到这个格子再传图**。
        #    实测 B站：先点"上传封面"会把图传进当时激活的那个格子（第一张传完后又传回 4:3 里），
        #    第二格 16:9 永远是空的 —— 用户看到的就是"少上传了一个封面"。
        #    配了 editor_labels 的平台（抖音）连"格子标题"本身都是编辑器入口，所以还没有
        #    弹窗时也要点它。
        if slot_labels and (_cover_modal_open(session) or editor_labels or selectors):
            _real_click_text(session, slot_labels)
            time.sleep(1.5)
        # 3b) 再等一次编辑器：抖音的封面编辑器是**异步慢开**的（实测点完格子 2~4 秒才出来），
        #     等不到它就去传图 = 文件落进隐藏框、平台不认，页面照样返回"成功"。
        if editor_labels:
            deadline = time.time() + editor_wait
            while time.time() < deadline and not _labels_visible(session, editor_labels):
                time.sleep(0.5)
        # 4) 传图：先点"上传封面 / 上传图片"把它弹出的原生选文件框截住，
        #    没有原生框就塞弹窗里渲染出来的图片框。
        #    点哪个字必须先试对：快手页面上「上传封面」是页签（点了不弹框），真正弹框的是
        #    「上传图片」；顺序反了会白白超时，再退到"塞隐藏框"那条假成功的路
        #    （平台报"封面应用成功"、封面还是视频原帧）。
        if _cover_upload_via_chooser(session, path, upload_labels,
                                    selectors=config.get("cover_upload_selectors")):
            return True
        # 有的平台页面上同时有"封面"和"内容配图"两个文件框（微博就是），
        # 兜底那条"直接塞隐藏框"会塞错地方（图进了焦点图、封面还是原帧），
        # 这种平台宁可直接报失败让用户手动传，也不塞错。
        if config.get("cover_no_fallback"):
            continue
        if editor_labels and not _labels_visible(session, editor_labels):
            # 编辑器还没打开：这里的"成功"是假的（文件进了隐藏框，平台不认），继续下一轮去点开它
            pass
        elif _cover_try_upload(session, path, 6.0 if attempt == 0 else 4.0, input_index):
            return True
        time.sleep(1.0)
    return False


def _fit_desc_and_tags(body: str, tags: list[str], desc_max: int) -> tuple[str, list[str]]:
    """把"正文 + 话题"塞进平台的字数上限里 —— 优先保正文。

    为什么需要：百家号的"作品描述"一共只收 50 字，**而且平台把话题也算在这 50 字里**
    （超了直接标红，用户看到过 91/50）。以前的做法是"正文无条件给话题让位"，
    于是 8~10 个话题（按 `#话题` 拼接约 40~55 字）一占，正文就被裁到 0~10 字 ——
    2026-09-29 用户报的"百家号简介根本填不上、只剩一行字"就是它。

    现在：正文先保底 ``min(15, desc_max // 3)`` 字，话题放不下就从**末尾一个个砍**。
    返回 (新的正文, 新的话题列表)。
    """
    if not desc_max or not tags:
        return body, tags
    min_body = min(15, max(0, desc_max // 3))
    tags = list(tags)
    while tags:
        tag_text = " ".join(f"#{tag}" for tag in tags)
        if len(body) + len(tag_text) <= desc_max:
            break
        if len(body) > min_body:
            body = body[:max(min_body, desc_max - len(tag_text))].rstrip()
            if len(body) + len(tag_text) <= desc_max:
                break
        tags.pop()
    return body, tags


def _fill_covers(session: Session, config: dict[str, Any], payload: dict[str, Any],
                 notes: list[str] | None = None) -> bool:
    """按平台要的比例，一张一张把封面填进去，最后统一在弹窗里点"保存 / 完成"。

    各平台要的比例不一样（B站 4:3+16:9、抖音 3:4+4:3、视频号/小红书/TikTok 3:4、
    百家号 16:9+3:4、快手不限制），软件从用户选的那张封面按比例居中裁好再传，
    用户不用自己准备一堆尺寸。
    """
    sources = _cover_sources(payload)
    if not any(sources):
        return True  # 用户没选封面：跳过这一步
    slots = [item for item in (config.get("cover_slots") or []) if isinstance(item, dict)]
    if not slots:
        slots = [{"ratio": "source"}]
    done = 0
    attempted = len(slots)
    platform_name = str(config.get("name") or "")
    # 抖音每张封面都会单独弹一次它自己的裁剪框（B站是两格共用一个弹窗），
    # 所以这类平台每填一张就要单独点一次"保存"。
    per_slot = bool(config.get("cover_confirm_each"))
    for slot in slots:
        want_ratio = str(slot.get("ratio") or "source")
        if want_ratio == "preview":
            want_ratio = _preview_cover_ratio(session, config)
            if not want_ratio:
                if notes is not None:
                    notes.append(f"{platform_name}：无法识别当前封面比例，请手动选择封面")
                continue
            slot = {**slot, "ratio": want_ratio}
        path = _slot_cover_file(config, payload, sources, want_ratio)
        if not path:
            if notes is not None and want_ratio not in ("", "source"):
                note = (f"{platform_name}：缺 {want_ratio} 封面，这一格没填上"
                        f"（在封面区补一张 {want_ratio} 的图再发）")
                if note not in notes:
                    notes.append(note)
            continue
        # 这个比例没有专属封面时，只能拿另一版按比例裁 —— 裁出来的画面可能把标题切掉
        # （用户实测踩过：抖音竖封面收到裁过的横版图、文字不全）。这里如实记一句，
        # 免得用户以为自动填的都完美。
        if notes is not None and want_ratio not in ("", "source") and not _exact_cover(payload, want_ratio):
            notes_note = f"{want_ratio} 封面使用另一版补边适配，发布前请检查预览"
            if notes_note not in notes:
                notes.append(notes_note)
        # 保险：不管这份文件本来是什么比例，都按"这个格子要的比例"再确认一遍
        # （实测踩到过：竖版格子收到横版图，抖音切出来文字不全）。已经是对应比例时
        # cover_variant 会原样返回，不会动用户的图。
        want_ratio = str(slot.get("ratio") or "source")
        if want_ratio not in ("", "source"):
            # 用"补边"而不是"裁剪"：裁会把画面里的标题切掉（抖音竖封面就是这样被切字的），
            # 补边则整张图都在，只是比例对上了。比例本来就对时原样返回。
            path = cover_fit(path, want_ratio) or path
        # 用户选的封面可能是 webp / bmp（或后缀写错的文件），有的平台（抖音）只认真 jpg/png，
        # 直接传会被它拒掉（"不支持的图片格式"），所以统一先转成真 JPEG。
        path = cover_upload_file(path) or path
        # 记录"哪个格子用了哪张图"：之前出现过"两个尺寸像是同一张"的疑问，
        # 有这行日志就能直接对上（三个平台要的比例不一样，别猜）。
        print(f"[封面] {config.get('name') or ''} 槽位 {slot.get('ratio')} ← {Path(path).name}", flush=True)
        filled = _fill_cover_slot(session, path, config, slot)
        print(f"[封面] {config.get('name') or ''} 槽位 {want_ratio} "
              f"{'投递成功' if filled else '投递失败（这一格没填上）'}", flush=True)
        if filled:
            done += 1
            if per_slot:
                # 2026-10-04：抖音/快手这类"每格各自弹一次保存"的平台，投递成功 ≠ 平台真的用了。
                # 收尾这步失败时要在结果里说清楚，否则用户看到的是"已填好"、平台那边却没换封面。
                confirmed = _finish_cover(session, config, slot)
                if not confirmed:
                    done -= 1
                if notes is not None and not confirmed:
                    note = f"{platform_name}：{want_ratio} 封面投递了但没点上平台的保存/完成，发布前确认一下封面"
                    if note not in notes:
                        notes.append(note)
                print(f"[封面] {config.get('name') or ''} 槽位 {want_ratio} "
                      f"{'平台已确认' if confirmed else '平台保存没点上'}", flush=True)
                if not confirmed:
                    break  # 编辑器未退出时不能点击下一张卡片的背景入口。
        elif notes is not None:
            note = f"{platform_name}：{want_ratio} 封面没填上（平台页面可能改版，发布前手动补一下）"
            if note not in notes:
                notes.append(note)
        if not filled and slot.get("card_label"):
            break  # 无法确认独立编辑器状态，停止本平台，避免把下一张送进当前槽。
    if not done:
        return False
    if notes is not None and attempted and done < attempted:
        note = f"{platform_name}：封面只填上 {done}/{attempted} 格，其余格子发布前手动补一下"
        if note not in notes:
            notes.append(note)
    confirmed = True if per_slot else _finish_cover(session, config)
    return confirmed and done == attempted


def _cover_upload_via_chooser(session: Session, path: str, labels: list[str],
                              seconds: float = 10.0,
                              selectors: list[str] | None = None) -> bool:
    """点一下上传入口，把它弹出来的**原生选文件对话框**截住，直接把文件交给那次弹出的框。

    为什么值得单独走这条路：很多平台的上传框是"点了才建"的（视频号 / 快手 / 抖音 / 百家号
    实测都是），页面上那些隐藏 input 塞进去它根本不认 —— 以前就是栽在这里：文件塞进去了、
    接口也返回成功，平台那头其实什么都没收到。真人怎么点，我们就怎么走。
    """
    try:
        session.clear_events("Page.fileChooserOpened")
        session.call("Page.setInterceptFileChooserDialog", {"enabled": True})
    except Exception:  # noqa: BLE001
        return False
    try:
        scope = _MODAL_SELECTOR if _cover_modal_open(session) else ""
        clicked = (any(_real_click_selector(session, selector) for selector in selectors)
                   if selectors else _real_click_text(session, labels, scope=scope))
        if not clicked:
            return False
        params = session.read_event("Page.fileChooserOpened", seconds)
        backend_id = int(params.get("backendNodeId") or 0)
        if not backend_id:
            print(f"[封面上传] 点了「{labels[0]}」但没等到系统选文件框", flush=True)
            return False
        session.call("DOM.setFileInputFiles", {"files": [path], "backendNodeId": backend_id})
        time.sleep(0.6)
        print(f"[封面上传] 通过选文件框交给页面：{Path(path).name}", flush=True)
        # 记下"刚拿到文件的那个框"：内嵌编辑器（视频号）的「确定」就在这块容器里，
        # 收尾时要从这个框往上找容器才点得到。
        try:
            session.eval(
                "(() => {" + _DEEP_HELPERS
                + " const pool = window.__szrFind([\"input[type=file]\"]);"
                  " pool.forEach(el => el.removeAttribute('data-szr-cover'));"
                  " return pool.length; })()")
            node = session.call("DOM.resolveNode", {"backendNodeId": backend_id})
            object_id = (node.get("object") or {}).get("objectId")
            if object_id:
                try:
                    session.call("Runtime.callFunctionOn", {
                        "objectId": object_id,
                        "functionDeclaration": "function(){this.setAttribute('data-szr-cover','1');}",
                    })
                finally:
                    session.call("Runtime.releaseObject", {"objectId": object_id})
        except Exception:  # noqa: BLE001
            pass
        return True
    except Exception:  # noqa: BLE001
        return False
    finally:
        try:
            session.call("Page.setInterceptFileChooserDialog", {"enabled": False})
        except Exception:  # noqa: BLE001
            pass


_COVER_UPLOAD_LABELS = ("上传封面", "上传图片", "重新上传", "更换封面", "选择封面", "点击上传")


def _cover_try_upload(session: Session, path: str, seconds: float,
                      index: int | None = None) -> bool:
    """在"封面弹窗已经打开"的前提下，反复尝试把封面文件塞进图片框。

    有的弹窗要再点一下它自己的"上传封面"才会把文件框渲染出来（实测 TikTok / B站），
    所以轮询过程中补一次这一步。
    """
    deadline = time.time() + seconds
    nudged = False
    while time.time() < deadline:
        if _mark_image_input(session, index) and _set_file(session, path, attr="data-szr-cover"):
            return True
        if not nudged:
            _real_click_text(session, ["上传封面"], scope=_MODAL_SELECTOR)
            nudged = True
        time.sleep(1.0)
    return False


def _fill_cover(session: Session, path: str, config: dict[str, Any] | None = None) -> bool:
    """把封面塞进平台的图片框，并在弹窗里点掉"保存 / 完成"。

    两种页面结构都覆盖：
    - 页面上本来就有图片输入框（抖音 / 视频号 / 快手 / 百家号 / 微博 / YouTube）：直接塞；
    - 要先点开封面入口、弹窗里的图片框才被渲染出来（B站的"添加封面"、TikTok 的"编辑封面"、
      小红书要先悬停封面缩略图才出现的"编辑封面"）：这些入口得用真实鼠标点，
      el.click() 点不动（见 _real_click_text）。
    入口标签按平台配置（cover_click / cover_hover），没配就用通用那组。
    """
    config = config or {}
    # 同上：平台只认真 jpg/png，先把封面统一成真 JPEG 再传。
    path = cover_upload_file(path) or path
    entries = [str(item) for item in (config.get("cover_click") or _COVER_ENTRY_LABELS)]
    hover = str(config.get("cover_hover") or "")
    # 0) 页面上本来就有图片框（抖音 / 视频号 / 快手 / 百家号 / 微博 / YouTube）
    if _cover_try_upload(session, path, 2.0):
        return _finish_cover(session, config)
    # 1) 封面弹窗可能已经开着（平台上一步自己弹的，或上一轮留下的）
    if _cover_modal_open(session) and _cover_try_upload(session, path, 5.0):
        return _finish_cover(session, config)
    # 2) 点封面入口，再等弹窗把图片框渲染出来
    for attempt in range(3):
        if hover:
            _hover_selector(session, hover)
        opened = False
        for label in entries:
            if _real_click_text(session, [label]):
                opened = True
                break
        if opened and _cover_try_upload(session, path, 8.0 if attempt == 0 else 5.0):
            return _finish_cover(session, config)
        time.sleep(1.0)
    return False


def _type_tag(session: Session, tag: str) -> None:
    session.call("Input.insertText", {"text": tag})
    time.sleep(0.4)
    _press_enter(session)
    time.sleep(0.5)


# 话题 / @ 这类触发字符必须"真人敲"：# 用 insertText 塞进去，视频号、抖音这些平台的编辑器
# 只把它当普通文字（实测视频号整串话题都变成正文，标签一点没生效），所以 # 和收尾的空格都走按键事件。
_KEY_SPECS: dict[str, tuple[str, int]] = {"#": ("Digit3", 51), " ": ("Space", 32)}


def _tap_key(session: Session, char: str) -> None:
    """按一下真实按键（keyDown + keyUp），触发平台编辑器的话题 / 提及识别。"""
    code, vk = _KEY_SPECS[char]
    base = {"key": char, "code": code, "windowsVirtualKeyCode": vk, "nativeVirtualKeyCode": vk,
            "text": char, "unmodifiedText": char}
    session.call("Input.dispatchKeyEvent", {"type": "keyDown", **base})
    session.call("Input.dispatchKeyEvent", {"type": "keyUp", **base})


def _type_topic(session: Session, tag: str) -> None:
    """打一个话题标签：真人敲 # → 词 → 空格收尾，平台才会把它变成话题（不是正文）。"""
    _tap_key(session, "#")
    time.sleep(0.25)
    session.call("Input.insertText", {"text": tag})
    time.sleep(0.3)
    _tap_key(session, " ")
    time.sleep(0.45)

LOGIN_HINTS = ("login", "passport", "signin", "sso")


def _click_topic_option(session: Session, tag: str) -> bool:
    """在下拉列表里点中跟词同名的那一条（第一行正好是 #词）。

    两种页面结构都覆盖：
    - 小红书这类：class 里单独有 item，第一行正好是 "#词"；
    - 百家号这类：行节点 class 里带 topicItem，文字是 "# 词 # 4.9万次阅读"（还可能写"新建话题"）。
    避开左侧导航那种 d-menu-item；找不到同名项就返回 False，由调用方按 Esc 收下拉。
    """
    expression = (
        "(() => {" + _DEEP_HELPERS
        + " const want = " + json.dumps(str(tag), ensure_ascii=False) + ";"
        " const nodes = window.__szrFind([\"div\", \"li\"]);"
        " const hits = [];"
        " for (const el of nodes) {"
        "   if (!window.__szrVisible(el)) continue;"
        "   const cls = String(el.className || '');"
        "   const first = String(el.innerText || '').trim().split('\\n')[0].trim();"
        "   const row = /topicitem/i.test(cls);"
        "   const quill = cls.split(/\\s+/).includes('item') && first === '#' + want;"
        "   if (!row && !quill) continue;"
        "   if (row) { const m = first.match(/^#\\s*([^#]+?)\\s*#/); if (!m || m[1] !== want) continue; }"
        "   const r = el.getBoundingClientRect();"
        "   if (r.width < 20 || r.height < 10) continue;"
        "   hits.push({ x: r.left + r.width / 2, y: r.top + r.height / 2, rank: row ? 0 : 1 });"
        " }"
        " if (!hits.length) return null;"
        " hits.sort((a, b) => a.rank - b.rank);"
        " return hits[0]; })()"
    )
    try:
        spot = session.eval(expression)
    except Exception:  # noqa: BLE001
        return False
    if not isinstance(spot, dict):
        return False
    x = float(spot.get("x") or 0)
    y = float(spot.get("y") or 0)
    if x <= 0 or y <= 0:
        return False
    session.call("Input.dispatchMouseEvent", {"type": "mouseMoved", "x": x, "y": y})
    session.call("Input.dispatchMouseEvent", {"type": "mousePressed", "x": x, "y": y, "button": "left", "clickCount": 1})
    session.call("Input.dispatchMouseEvent", {"type": "mouseReleased", "x": x, "y": y, "button": "left", "clickCount": 1})
    time.sleep(0.5)
    return True


def _type_topic_dropdown(session: Session, tag: str) -> None:
    """靠下拉列表选话题的平台（小红书）：敲 # → 词 → 点同名那一项；没有同名项就按 Esc 收起来。

    按 Esc 会留下 #词 这段纯文本，虽然没挂成话题，但至少不会像按空格那样把下拉里默认高亮
    的推荐词挂到用户的作品上（实测打"红苹果"却挂成了"ai广告"）。
    """
    _tap_key(session, "#")
    time.sleep(0.6)
    session.call("Input.insertText", {"text": tag})
    # 下拉是异步渲染的（小红书实测 1.4 秒左右出来，百家号更慢，要 2 秒出头），所以轮询等它。
    deadline = time.time() + 5.0
    while time.time() < deadline:
        if _click_topic_option(session, tag):
            return
        time.sleep(0.35)
    _tap_named_key(session, "Escape", "Escape", 27)
    time.sleep(0.3)
    # 收掉下拉后补一个空格：不补的话下一个 #话题 会直接粘在这段文字后面。
    # 用 insertText 而不是敲空格键，避免万一没关掉下拉时被当成"选中推荐词"。
    session.call("Input.insertText", {"text": " "})
    time.sleep(0.3)


# 快手编辑器认这套结构（点它的"智能话题"推荐词，插进正文的就是这一串）：
# <span is-tag="true"><span class="at-tag-item" data-tag-name="词">#词</span></span>
_DOM_TAG_HTML = (
    '<span is-tag="true" style="font-size: 14px; letter-spacing: 0px;">'
    '<span class="at-tag-item" data-tag-name="{tag}">#{tag}</span>'
    '</span><span style="font-size: 14px; letter-spacing: 0px;">&nbsp;</span>'
)


def _topic_text_present(session: Session, tag: str) -> bool:
    """描述框里还留着 #词 吗（用来判断插进去的话题节点有没有被编辑器刷掉）。"""
    expression = (
        "(() => { const vis = (el) => { const r = el.getBoundingClientRect();"
        " return r.width > 0 && r.height > 0; };"
        " const el = [...document.querySelectorAll(\"[contenteditable]:not([contenteditable='false'])\")]"
        ".find(item => vis(item));"
        " if (!el) return false;"
        " return String(el.innerText || '').replace(/\\s/g, '').includes("
        + json.dumps("#" + str(tag), ensure_ascii=False) + "); })()"
    )
    try:
        return bool(session.eval(expression))
    except Exception:  # noqa: BLE001
        return False


def _type_topic_dom(session: Session, tag: str) -> None:
    """快手专用：它没有话题下拉，但编辑器认自己那套 is-tag 节点。

    实测把同样的结构插进去之后节点能扛住后续输入（React 没把它刷掉），所以先插节点，
    插完再确认文字还在；万一被吃掉就退回打纯文本 #词，保证最差也跟以前一样。
    """
    focused = False
    try:
        focused = bool(session.eval(
            "(() => { const ae = document.activeElement;"
            " return !!(ae && (ae.isContentEditable || (ae.closest && ae.closest(\"[contenteditable]:not([contenteditable='false'])\")))); })()"
        ))
    except Exception:  # noqa: BLE001
        focused = False
    if not focused:
        _type_topic(session, tag)
        return
    html = _DOM_TAG_HTML.format(tag=str(tag))
    try:
        session.eval(
            "(() => { try { document.execCommand('insertHTML', false, "
            + json.dumps(html, ensure_ascii=False) + "); return true; } catch (e) { return false; } })()"
        )
    except Exception:  # noqa: BLE001
        pass
    time.sleep(1.0)
    if _topic_text_present(session, tag):
        return
    session.call("Input.insertText", {"text": "#" + str(tag) + " "})
    time.sleep(0.3)


def _type_topic_hash(session: Session, tag: str) -> None:
    """微博这类纯文本框：话题必须打成 #词#，少了收尾的井号发出去只是普通文字。

    微博的编辑器是 textarea，页面上看不到任何话题高亮，所以这里按平台语法自己补收尾的 #。
    """
    _tap_key(session, "#")
    time.sleep(0.25)
    session.call("Input.insertText", {"text": str(tag)})
    time.sleep(0.3)
    _tap_key(session, "#")
    time.sleep(0.2)
    _tap_key(session, " ")
    time.sleep(0.4)


# 视频号"短标题"的标点白名单：平台明确提示"符号仅支持书名号、引号、冒号、加号、
# 问号、百分号、摄氏度，逗号可用空格代替"。别的符号（！。、；…）填进去就标红
# "标题包含特殊字符"，用户只能手工改 —— 所以填之前先按它的规则洗一遍。
_WECHAT_TITLE_KEEP = set("《》“”‘’「」：: +?%℃° \u3000")
_WECHAT_TITLE_SPACE = set("，,。.、；;！!—-~～·|/\\…\t\n\r")


def _wechat_title(text: str) -> str:
    out: list[str] = []
    for ch in str(text or ""):
        if ch.isalnum() or "\u4e00" <= ch <= "\u9fff" or ch in _WECHAT_TITLE_KEEP:
            out.append(ch)
        elif ch in _WECHAT_TITLE_SPACE:
            out.append(" ")  # 逗号之类当分隔符，换成空格（平台自己就这么建议）
    return re.sub(r"\s+", " ", "".join(out)).strip()


def _platform_title(platform_id: str, text: str) -> str:
    """按平台规则修一下标题（目前只有视频号的短标题对符号有硬限制）。"""
    if str(platform_id) == "wechat_channels":
        return _wechat_title(text)
    return str(text or "").strip()


def _fill_platform(run: dict[str, Any], item: dict[str, Any], port: int, payload: dict[str, Any]) -> None:
    table = selectors()
    config = table.get(str(item["id"])) or {}
    session: Session | None = None
    try:
        item.update({"status": "running", "message": "正在打开上传页"})
        upload = str(config.get("upload") or UPLOAD_PAGES.get(str(item["id"])) or "")
        if not upload:
            item.update({"status": "error", "message": "这个平台还没配上传页地址"})
            return
        session = Session(_new_tab(port))
        _navigate(session, upload)
        if any(hint in _current_url(session).lower() for hint in LOGIN_HINTS):
            item.update({"status": "login", "message": "需要先登录：在弹出的浏览器里登录后重新点一次"})
            return
        if str(item["id"]) == "youtube" and _youtube_needs_channel(session):
            item.update({"status": "error",
                         "message": "这个 Google 账号还没有 YouTube 频道，平台上就发不了视频：先点“打开浏览器去登录”，在打开的页面上按提示把频道建好，再回来重跑这一条"})
            return
        if str(item["id"]) == "youtube":
            # 频道信息中心是慢渲染的，等"上传视频"按钮出来再交给 _attach_video。
            _wait_for(session, ["ytcp-upload-video-button", "button[aria-label*='创建']",
                                "button[aria-label*='Create']"], 30)

        item["message"] = "正在选择视频文件"
        if _attach_video(session, config, str(payload["video_path"])) != "ok":
            if _login_required(session, config):
                item.update({"status": "login", "message": "需要先登录：在这个浏览器窗口里登录后重跑一次"})
                return
            item.update({"status": "error", "message": "没找到上传入口，这一条请手动选文件"})
            return

        item["message"] = "已选好文件，等上传页出现填写框"
        ready, failure = _wait_for_fields_or_error(session, config, 240)
        if not ready:
            if failure:
                # 平台自己说上传没成功（实测微博会回"无权上传 / abnormal account"），
                # 照原话报出来，别让用户以为是我们填错了。
                item.update({"status": "partial", "message": f"{failure}，这一条要换视频或换账号重发"})
            else:
                item.update({"status": "partial", "message": "文件已选好，但填写框没出现，请手动补这一条"})
            return

        notes: list[str] = []
        limits = _platform_limits(str(item["id"]))
        title = str(item.get("title") or payload.get("title") or "").strip()
        if title and config.get("title"):
            title = _platform_title(str(item["id"]), title)
            title_max = int(config.get("title_max") or limits.get("title_max") or 80)
            filled = _fill_field(session, config["title"], title[:title_max])
            # missing = 这个平台版本没有独立标题框（比如以前配的视频号），不算失败；
            # 只有明明找到框却写不进去才提示用户手动补。
            if filled not in {"ok", "missing"}:
                notes.append("标题没填上")
        body = _strip_trailing_tags(str(item.get("description") or payload.get("description") or "").strip())
        # 按平台上限再收一道：实测百家号的"作品描述"只收 50 字，超了平台直接标红。
        desc_max = int(config.get("desc_max") or limits.get("desc_max") or 0)
        if desc_max and len(body) > desc_max:
            body = body[:desc_max]
        tags = _clean_tags(item.get("tags") or payload.get("tags") or [], int(config.get("tag_max") or 6))
        inline = str(config.get("tag_style") or "inline") == "inline"
        # 平台把话题也算进"作品描述"的字数：百家号描述框一共 50 字，超了直接标红
        # （用户看到的就是 91/50）。所以先把话题要占的位置留出来，再裁正文。
        #
        # 2026-09-29 修：以前是"**正文无条件给话题让位**"，于是 8~10 个话题
        # （按 `#话题` 拼接约 40~55 字）一占，50 字里正文只剩 0~10 字 ——
        # 用户看到的就是"百家号的简介根本填不上，只剩一行字"。
        # 现在反过来：**话题放不下就先砍话题**，正文至少留 15 字（desc_max 很小的平台按 1/3 算）。
        if inline and tags and desc_max:
            body, tags = _fit_desc_and_tags(body, tags, desc_max)
        body_filled = False
        if body and config.get("desc"):
            # desc_pick="last"：YouTube 弹窗里标题框和正文框的 id 都是 textbox，正文要挑后面那个。
            if _fill_field(session, config["desc"], body, pick=str(config.get("desc_pick") or "first")) != "ok":
                notes.append("正文没填上")
            else:
                body_filled = True
        if inline and tags and config.get("desc"):
            # 话题另起一行、一个一个用真实按键打：这样平台会把它们转成话题标签，
            # 而不是像以前那样整串当成正文（视频号 / 抖音就是这么判的）。
            if body_filled:
                _press_enter(session)
                time.sleep(0.4)
            dropdown = str(config.get("topic_style") or "") == "dropdown"
            dom_tag = str(config.get("topic_style") or "") == "dom_tag"
            hash_pair = str(config.get("topic_style") or "") == "hash_pair"
            for tag in tags:
                if dropdown:
                    _type_topic_dropdown(session, tag)
                elif dom_tag:
                    _type_topic_dom(session, tag)
                elif hash_pair:
                    _type_topic_hash(session, tag)
                else:
                    _type_topic(session, tag)
        elif (not inline) and tags and config.get("tag_input"):
            if _focus_tag_input(session, config["tag_input"]):
                for tag in tags:
                    _type_tag(session, f"#{tag}")
            else:
                notes.append("话题没填上")

        # 封面按平台要的比例一张张填（B站 4:3+16:9、抖音 3:4+4:3、视频号/小红书/TikTok 3:4……），
        # 用户按比例单独准备过的图优先用，没准备的才按比例裁一版。
        if not _fill_covers(session, config, payload, notes):
            notes.append("封面要手动传一下")

        # 页面自己说"上传失败"就照实报出来。实测百家号会因为清晰度不够直接把视频打回
        # （"上传失败，不支持上传<360p清晰度视频"），以前这种情况还是会报"已填好"。
        failure = _upload_failure_note(session)
        if failure:
            item.update({"status": "partial", "message": failure})
            return

        if notes:
            item.update({"status": "partial", "message": "；".join(notes) + "，手动补一下"})
        else:
            item.update({"status": "ready", "message": "已填好，检查后发布"})
    except Exception as exc:  # noqa: BLE001
        item.update({"status": "error", "message": f"{type(exc).__name__}: {exc}"})
    finally:
        if session is not None:
            session.close()


def _run(run_id: str, payload: dict[str, Any]) -> None:
    run = RUNS.get(run_id) or {}
    try:
        browser = ensure_browser(str(run.get("group_id")))
        run.update({"status": "running", "message": "正在逐个平台自动填表（每个平台填完就换下一个）"})
        for item in run.get("platforms") or []:
            _fill_platform(run, item, int(browser["port"]), payload)
        items = run.get("platforms") or []
        ready = [item for item in items if item.get("status") in {"ready", "partial"}]
        problems = [item for item in items if item.get("status") not in {"ready"}]
        run["status"] = "ready" if ready else "error"
        if problems:
            names = "、".join(str(item.get("name")) for item in problems)
            run["message"] = f"{len(ready)}/{len(items)} 个平台已填好，{names} 要手动补一下"
        else:
            run["message"] = f"{len(items)} 个平台全部填好，逐个检查后发布"
    except Exception as exc:  # noqa: BLE001
        run.update({"status": "error", "message": f"{type(exc).__name__}: {exc}"})
    finally:
        run["finished_at"] = time.time()
        _save_runs()


def start_run(payload: dict[str, Any]) -> dict[str, Any]:
    group_id = str(payload.get("group_id") or "").strip()
    if not group_id:
        raise HTTPException(status_code=400, detail="请先选一个账号组")
    _ensure_group(group_id)
    raw = payload.get("platforms") or []
    entries: list[dict[str, Any]] = []
    for item in (raw if isinstance(raw, list) else []):
        if isinstance(item, dict):
            pid = str(item.get("id") or "").strip()
            if pid not in UPLOAD_PAGES:
                continue
            entries.append({
                "id": pid, "title": str(item.get("title") or ""),
                "description": str(item.get("description") or ""),
                "tags": [str(tag) for tag in (item.get("tags") or []) if str(tag).strip()],
            })
        else:
            pid = str(item).strip()
            if pid in UPLOAD_PAGES:
                entries.append({"id": pid})
    if not entries:
        raise HTTPException(status_code=400, detail="请至少选择一个平台")
    video = Path(str(payload.get("video_path") or ""))
    if not video.is_file():
        raise HTTPException(status_code=400, detail="找不到要发布的视频文件")
    for key in ("cover_landscape", "cover_portrait"):
        value = str(payload.get(key) or "").strip()
        if value and not Path(value).is_file():
            payload[key] = ""
    table = selectors()
    run_id = uuid.uuid4().hex[:10]
    run: dict[str, Any] = {
        "id": run_id, "group_id": group_id, "status": "queued", "message": "排队中",
        "video_path": str(video), "title": str(payload.get("title") or ""),
        "platforms": [{
            "id": entry["id"],
            "name": str((table.get(entry["id"]) or {}).get("name") or entry["id"]),
            "status": "waiting", "message": "排队中",
            "title": entry.get("title") or "", "description": entry.get("description") or "",
            "tags": entry.get("tags") or [],
        } for entry in entries],
        "created_at": time.time(), "finished_at": None,
    }
    with _RUN_LOCK:
        RUNS[run_id] = run
    _save_runs()
    body = dict(payload)
    body["video_path"] = str(video)
    threading.Thread(target=_run, args=(run_id, body), daemon=True).start()
    return run


def public_run(run: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": run.get("id"), "group_id": run.get("group_id"), "status": run.get("status"),
        "message": run.get("message"), "platforms": run.get("platforms") or [],
        "created_at": run.get("created_at"), "finished_at": run.get("finished_at"),
    }


# ------------------------------------------------------------------ HTTP 接口
router = APIRouter(prefix="/api/publish/auto", tags=["publish-auto"])


@router.get("/status")
def publish_auto_status() -> dict[str, Any]:
    exe = find_browser()
    with _BROWSER_LOCK:
        opened = {group_id: int(record["port"]) for group_id, record in _BROWSERS.items() if _debug_alive(int(record["port"]))}
    table = selectors()
    return {
        "engine": {"ready": exe is not None, "name": exe.name if exe else "", "path": str(exe) if exe else ""},
        "groups": groups(),
        "opened": opened,
        "platforms": [
            {"id": pid, "name": str((table.get(pid) or {}).get("name") or pid), "upload": UPLOAD_PAGES[pid]}
            for pid in UPLOAD_PAGES
        ],
    }


@router.get("/runs")
def publish_auto_runs() -> list[dict[str, Any]]:
    with _RUN_LOCK:
        return [public_run(run) for run in list(RUNS.values())[-20:]][::-1]


@router.get("/runs/{run_id}")
def publish_auto_run(run_id: str) -> dict[str, Any]:
    with _RUN_LOCK:
        run = RUNS.get(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="找不到这次自动填表记录")
    return public_run(run)


@router.post("/groups")
def publish_auto_group_create(payload: dict[str, Any] = Body(default={})) -> dict[str, Any]:
    name = str(payload.get("name") or "").strip() or "新账号组"
    items = groups()
    group = {"id": uuid.uuid4().hex[:10], "name": name, "created_at": time.time()}
    items.append(group)
    _save_groups(items)
    return {"group": group, "groups": items}


@router.post("/groups/{group_id}/delete")
def publish_auto_group_delete(group_id: str) -> dict[str, Any]:
    items = [item for item in groups() if str(item.get("id")) != group_id]
    _save_groups(items)
    close_browser(group_id)
    shutil.rmtree(PROFILE_DIR / group_id, ignore_errors=True)
    return {"ok": True, "groups": items}


@router.post("/groups/{group_id}/rename")
def publish_auto_group_rename(group_id: str, payload: dict[str, Any] = Body(default={})) -> dict[str, Any]:
    name = str(payload.get("name") or "").strip()[:40]
    if not name:
        raise HTTPException(status_code=400, detail="账号组名字不能为空")
    items = groups()
    if not any(str(item.get("id")) == group_id for item in items):
        raise HTTPException(status_code=404, detail="找不到这个账号组")
    for item in items:
        if str(item.get("id")) == group_id:
            item["name"] = name
    _save_groups(items)
    return {"ok": True, "groups": items}


@router.post("/groups/{group_id}/accounts")
def publish_auto_group_accounts(group_id: str) -> dict[str, Any]:
    """逐个平台开一次上传页，读一下有没有登录、登录的是哪个昵称（只读页面文字）。"""
    _ensure_group(group_id)
    if not _ACCOUNT_LOCK.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="正在检测账号，稍等一下再点")
    try:
        browser = ensure_browser(group_id)
        port = int(browser["port"])
        table = selectors()
        accounts: dict[str, Any] = {}
        for pid in UPLOAD_PAGES:
            config = table.get(pid) or {}
            entry: dict[str, Any] = {"status": "unknown", "name": "", "message": ""}
            ws_url = ""
            session: Session | None = None
            try:
                ws_url = _new_tab(port)
                session = Session(ws_url)
                _navigate(session, str(config.get("upload") or UPLOAD_PAGES[pid]))
                if _login_required(session, config):
                    entry = {"status": "login", "name": "", "message": "还没登录"}
                else:
                    name = _read_account_name(session, config.get("account") or [])
                    entry = {"status": "ready", "name": name,
                             "message": "" if name else "已登录（页面没读到昵称）"}
            except Exception as exc:  # noqa: BLE001
                entry = {"status": "error", "name": "", "message": f"{type(exc).__name__}: {exc}"}
            finally:
                if session is not None:
                    session.close()
                if ws_url:
                    _close_tab(port, ws_url)
            accounts[pid] = entry
        items = groups()
        for item in items:
            if str(item.get("id")) == group_id:
                item["accounts"] = accounts
                item["accounts_checked_at"] = time.time()
        _save_groups(items)
        return {"group_id": group_id, "accounts": accounts, "groups": items}
    finally:
        _ACCOUNT_LOCK.release()


@router.post("/open")
def publish_auto_open(payload: dict[str, Any] = Body(default={})) -> dict[str, Any]:
    group_id = str(payload.get("group_id") or "").strip()
    _ensure_group(group_id)
    browser = ensure_browser(group_id)
    # 顺手把用户勾选的平台各开一个标签页，方便一次性把登录都扫完。
    raw = payload.get("platforms") or []
    picked = [str(item).strip() for item in raw if str(item).strip()] if isinstance(raw, list) else []
    for pid in [item for item in picked if item in UPLOAD_PAGES]:
        try:
            session = Session(_new_tab(int(browser["port"])))
            _navigate(session, UPLOAD_PAGES[pid])
            session.close()
        except Exception:  # noqa: BLE001
            continue
    return {"ok": True, "port": int(browser["port"]), "pid": browser.get("pid")}


@router.post("/close")
def publish_auto_close(payload: dict[str, Any] = Body(default={})) -> dict[str, Any]:
    group_id = str(payload.get("group_id") or "").strip()
    return {"ok": close_browser(group_id)}


@router.post("/fill")
def publish_auto_fill(payload: dict[str, Any] = Body(default={})) -> dict[str, Any]:
    return public_run(start_run(payload))
