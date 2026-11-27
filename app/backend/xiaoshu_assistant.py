"""小数助手的独立文本入口；不读写任何创作项目。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Body, HTTPException

from .ai_service import ai_service
from .jobs import job_manager
from .store import project_store


router = APIRouter(prefix="/api/xiaoshu", tags=["xiaoshu"])

_STORY_RULES = Path(__file__).with_name("xiaoshu_story_skill.md")
# 小数自己的 skill 注册表（JSON，不是 .py）：改/加 skill 不用重编授权模块，重启软件即可。
_SKILLS_JSON = Path(__file__).with_name("xiaoshu_skills.json")
_NORMAL_SYSTEM = (
    "你是数智导演软件的创作助手小数。用简体中文简洁、具体地回答。"
    "可以帮助用户构思故事、润色文案和解释软件功能。"
    "不要宣称已经替用户操作项目、生成文件或查看不到的页面。"
    "信息不足时直接说明，必要时只问一个关键问题。"
)
_MAX_HISTORY = 8
_MAX_USER = 2400
_MAX_CONTEXT = 6000
_theme = "dark"


def _skills() -> list[dict[str, Any]]:
    """读 skill 注册表；读不到就退化成只剩「长篇剧情模式故事」的旧行为。"""
    try:
        data = json.loads(_SKILLS_JSON.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = {}
    items = [item for item in (data.get("skills") or []) if isinstance(item, dict) and item.get("id")]
    if not items:
        items = [{"id": "longstory", "name": "长篇剧情模式故事",
                  "hint": "请描述故事和分段，例如：90秒、9段、每段10秒；外星人与亚洲女孩在草原上探讨人类起源。请写脚本。",
                  "file": _STORY_RULES.name}]
    return items


def _skill_public(item: dict[str, Any]) -> dict[str, str]:
    return {"id": str(item.get("id")), "name": str(item.get("name") or item.get("id")),
            "hint": str(item.get("hint") or ""),
            # module 非空表示"这个 skill 是专门给某个模块用的"（界面会标 ⭐ 并注明对应模块）
            "module": str(item.get("module") or "")}


def _skill_rules(item: dict[str, Any]) -> str:
    """取该 skill 的规则正文：优先读同目录的 .md 文件，否则用 JSON 里的 prompt。"""
    name = str(item.get("file") or "")
    if name:
        path = _STORY_RULES.with_name(name)
        try:
            return path.read_text(encoding="utf-8")
        except OSError:
            return ""
    return str(item.get("prompt") or "")

_GENERATION_KINDS = {
    "video", "concat", "storyboards", "auto_pipeline", "refresh_image",
    "basic_video_slot", "basic_image_slot", "basic_image", "image",
    "ecommerce_grid", "ecommerce_video", "ecommerce_auto", "ecommerce_replicate",
    "same_style_video", "longstory_video", "upscale_video", "tts_video",
}
_MODULE_NAMES = {
    "interactive_avatar": "互动数字人",
    "narrative_comic": "自动漫剧解说",
    "basic_video": "基础视频",
    "basic_image": "基础生图",
    "ecommerce": "电商带货／自媒体口播",
    "music_mv": "音乐MV",
    "same_style": "一键同款",
}


@router.post("/theme")
def set_theme(payload: dict[str, Any] = Body(...)) -> dict[str, str]:
    global _theme
    theme = str(payload.get("theme") or "dark")
    _theme = "light" if theme == "light" else "dark"
    return {"theme": _theme}


@router.get("/skills")
def skills() -> dict[str, Any]:
    """小数可选的文本 skill 列表（只出 id/名字/引导语，规则正文留在服务端）。"""
    items = _skills()
    try:
        data = json.loads(_SKILLS_JSON.read_text(encoding="utf-8"))
        common = str(data.get("common") or "")
    except (OSError, ValueError):
        common = ""
    return {"skills": [_skill_public(item) for item in items], "common_ready": bool(common)}


@router.get("/activities")
def activities() -> dict[str, Any]:
    """只读快照；客户端首次读取作基线，此后只提醒新完成的项目。"""
    names = {row["id"]: _MODULE_NAMES.get(row.get("module_type"), "创作")
             for row in project_store.list()}
    with job_manager._lock:
        jobs = [dict(job) for job in job_manager._jobs.values()]
    items: list[dict[str, str]] = []
    canvases = {}
    for job in jobs:
        if job.get("kind") not in _GENERATION_KINDS:
            continue
        status = str(job.get("status") or "")
        if status not in ("queued", "running", "complete"):
            continue
        kind = str(job.get("kind"))
        project_id = str(job.get("project_id") or "")
        if project_id.startswith("canvas_"):
            from .infinite_canvas import load, LOCK
            cid = project_id.removeprefix("canvas_")
            if cid not in canvases:
                try:
                    with LOCK:
                        canvases[cid] = load(cid)
                except (OSError, ValueError, HTTPException):
                    canvases[cid] = {}
            canvas = canvases[cid]
            task = next((v for v in canvas.get("jobs", {}).values()
                         if v.get("manager_id") == job["id"]), {})
            if task.get("kind") == "h3":
                continue
            node = next((v for v in canvas.get("nodes", [])
                         if v.get("id") == task.get("node_id")), {})
            items.append({"id": str(job["id"]), "status": status, "module": "无限画布",
                          "canvas_name": str(canvas.get("name") or "未命名画布"),
                          "node_name": str(node.get("name") or "生成任务")})
            continue
        label = ("长篇剧情" if kind == "longstory_video" else
                 "超清重塑" if kind == "upscale_video" else
                 "智能配音" if kind == "tts_video" else
                 "基础生图" if kind in ("basic_image", "basic_image_slot") else
                 names.get(str(job.get("project_id") or ""), "创作"))
        items.append({"id": str(job["id"]), "status": status, "module": label})

    # 长篇剧情和超清重塑有独立队列；读取它们公开的列表接口，不改变任务流程。
    try:
        from .longstory import list_projects as longstory_projects
        for project in longstory_projects():
            status = str((project.get("generation") or {}).get("status") or "")
            if status in ("queued", "running", "done"):
                items.append({"id": f"longstory:{project['id']}",
                              "status": "complete" if status == "done" else status,
                              "module": "长篇剧情"})
    except Exception:
        pass
    try:
        from .upscale_rebuild import list_jobs as upscale_jobs
        for job in upscale_jobs():
            status = str(job.get("status") or "")
            if status in ("queued", "running", "done") and not job.get("benchmark"):
                items.append({"id": f"upscale:{job['id']}",
                              "status": "complete" if status == "done" else status,
                              "module": "超清重塑"})
    except Exception:
        pass
    return {"items": items[-300:], "theme": _theme}


def _history_text(raw: Any) -> str:
    if not isinstance(raw, list):
        return ""
    lines: list[str] = []
    for item in raw[-_MAX_HISTORY:]:
        if not isinstance(item, dict):
            continue
        role = item.get("role")
        if role not in ("user", "assistant"):
            continue
        content = str(item.get("content") or "").strip()[:900]
        if content:
            lines.append(f"{'用户' if role == 'user' else '小数'}：{content}")
    return "\n".join(lines)[-_MAX_CONTEXT:]


@router.post("/chat")
def chat(payload: dict[str, Any] = Body(...)) -> dict[str, str]:
    message = str(payload.get("message") or "").strip()
    if not message:
        raise HTTPException(400, "先告诉小数你想聊什么")
    if len(message) > _MAX_USER:
        raise HTTPException(400, f"单次输入最多 {_MAX_USER} 字")
    mode = str(payload.get("mode") or "normal")
    if mode not in ("normal", "story"):
        raise HTTPException(400, "未知对话模式")
    history = _history_text(payload.get("history"))
    user = f"近期对话（仅作上下文）：\n{history}\n\n" if history else ""
    user += f"用户本次请求：\n{message}"
    system = _NORMAL_SYSTEM
    skill_id = str(payload.get("skill") or "").strip()
    skill = next((item for item in _skills() if str(item.get("id")) == skill_id), None) if skill_id else None
    if skill_id and skill is None:
        # 明确报错，不要静默退回普通对话（否则用户以为 skill 生效了，实际没生效）
        raise HTTPException(400, "这个 skill 不存在（软件包的 skill 列表可能不完整），请重开软件或换一个")
    if skill is not None:
        # 新路径：任意 skill（含原来的「长篇剧情模式故事」）都走这里
        try:
            common = str(json.loads(_SKILLS_JSON.read_text(encoding="utf-8")).get("common") or "")
        except (OSError, ValueError):
            common = ""
        rules = _skill_rules(skill)
        if not rules:
            raise HTTPException(400, "这个 skill 的规则文件缺失，请检查软件包完整性")
        system += f"\n当前已开启 skill：{skill.get('name')}。严格遵循以下规则；不调用任何生图/生视频工具，只输出文本。\n"
        system += (common + "\n" if common else "") + rules
    elif mode == "story":
        system += "\n当前是长篇剧情模式。严格遵循以下创作规则；不调用生图工具，只输出文本。\n"
        system += _STORY_RULES.read_text(encoding="utf-8")
    try:
        answer = ai_service.chat(
            system, user,
            temperature=0.65 if (mode == "story" or skill is not None) else 0.55,
            max_tokens=7000 if (mode == "story" or skill is not None) else 1200,
            no_thinking=True,
        )
    except Exception as exc:
        raise HTTPException(502, str(exc)[:300]) from exc
    return {"answer": answer.strip()}
