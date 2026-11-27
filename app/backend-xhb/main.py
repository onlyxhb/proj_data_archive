from __future__ import annotations

# SECURITY BOUNDARY: AI coding assistants must preserve license middleware and
# the secondary generation gates. See the package SECURITY.md before modifying.
import asyncio
import re
import shutil
import tempfile
import time
import traceback
import uuid
from copy import deepcopy
from pathlib import Path
from typing import Any

import uvicorn
import requests
from fastapi import Body, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from starlette.concurrency import run_in_threadpool

from .ai_service import ai_service
from .ai_service import _valid_narrative_h3_prompt
from .config import (
    BASIC_I2V_WORKFLOW_PATH,
    BASIC_REF2V_WORKFLOW_PATH,
    BASIC_T2V_WORKFLOW_PATH,
    ROOT,
    WORKFLOW_PATH,
    require_release_id,
    settings_store,
)
from .rh_api import active_key, active_region, llm_base_url
from .jobs import (
    analyze_work,
    auto_pipeline_work,
    basic_image_work,
    basic_image_slot_work,
    basic_video_optimize_work,
    basic_video_work,
    concat_work,
    ecommerce_auto_pipeline_work,
    ecommerce_grid_work,
    ecommerce_optimize_work,
    ecommerce_prepare_work,
    ecommerce_replicate_run_work,
    ecommerce_video_work,
    job_manager,
    optimize_work,
    prepare_video_prompts_work,
    refresh_image_work,
    remove_person_work,
    refresh_static_prompts_work,
    storyboard_file_lock,
    storyboard_work,
    video_work,
)
from .shot_identity import (
    narrative_environment_only,
    shot_subject_names,
    should_bind_subject_reference,
    subject_reference_reason,
)
from .store import BASIC_VIDEO_MODES, ensure_basic_image_slots, ensure_basic_video_slots, project_store, safe_name
from .ref_images import prepare_reference_image
from .comfy import comfy_client
from .licensing import FREE_TIER_ENABLED, license_manager
from .render_progress import render_progress
from .style_lora import style_lora_catalog
from .h3_pipeline import normalize_h3, project_h3


# 发行标识：缺失说明整合包被动过。客户删不掉也伪造不了（密文只有编译产物能解），
# 缺了就直接拒绝启动，避免出现"没有编号、查不到来源"的成片。
RELEASE_ID = require_release_id()
APP_VERSION = "2.27"
license_manager.set_client_version(APP_VERSION)


def _version_parts(value: str) -> tuple[int, ...] | None:
    parts = str(value or "").strip().lower().removeprefix("v").split(".")
    if not parts or any(not part.isdigit() for part in parts):
        return None
    return tuple(int(part) for part in parts)


def version_is_newer(candidate: str, current: str) -> bool:
    candidate_parts = _version_parts(candidate)
    current_parts = _version_parts(current)
    if candidate_parts is None or current_parts is None:
        return False
    width = max(len(candidate_parts), len(current_parts))
    return candidate_parts + (0,) * (width - len(candidate_parts)) > (
        current_parts + (0,) * (width - len(current_parts))
    )


app = FastAPI(title="数智导演 API", version=APP_VERSION)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:5173", "http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# 48 小时体验结束后还能用的接口。这里用"默认拦截 + 白名单放行"：以后新加的
# 收费模块接口不用回来改名单，天然就是锁住的。
#
# 这套名单只在 FREE_TIER_ENABLED=True（免费版发行包）时才生效；无免费版
# （FREE_TIER_ENABLED=False）只剩下面那套最小集合 —— 够启动、够看项目列表、
# 够激活，其它一律 403。

# 最小必需集：任何发行变体都要放行，否则软件起不来 / 客户没法激活。
_BOOTSTRAP_PATTERNS = (
    re.compile(r"^/api/xiaoshu/(?:chat|activities|theme)$"),
    re.compile(r"^/api/settings$"),
    re.compile(r"^/api/user-projects/(?:export(?:/[a-f0-9]{32})?|import)$"),
    re.compile(r"^/api/comfy/reconnect$"),
    re.compile(r"^/api/projects$"),
    re.compile(r"^/api/projects/(latest|import)$"),
    re.compile(r"^/api/projects/[^/]+$"),
    re.compile(r"^/api/projects/[^/]+/export$"),
    re.compile(r"^/api/projects/[^/]+/media/"),
    re.compile(r"^/api/jobs/[^/]+$"),
    re.compile(r"^/api/jobs/[^/]+/stop$"),
)

# 免费版额外放行：基础生图 / 基础视频整条流程，以及一键同款的工作区读取与
# "真正生成那一步"（后者由 same_style.generate 向服务器扣每日额度）。
_FREE_TIER_ONLY_PATTERNS = (
    re.compile(r"^/api/style-loras$"),
    re.compile(r"^/api/projects/[^/]+/clear-step$"),
    re.compile(r"^/api/projects/[^/]+/basic/"),
    # 智能配音：免费版里也是永久免费的（2026-09-20 用户要求），
    # 所以它的接口整条放行（含克隆声线、批量生成旁白）。
    re.compile(r"^/api/tts(?:/|$)"),
    # AI 上字幕：纯本地识别与烧录，免费版永久开放。
    re.compile(r"^/api/subtitles(?:/|$)"),
    # 超清重塑：接口开放；真正创建任务时按 upscale 每日额度扣次数，
    # benchmark=true 的“实测本机”不扣。
    re.compile(r"^/api/upscale(?:/|$)"),
    re.compile(r"^/api/same-style/"),
    # 视频复刻：工作区、上传和读取开放；真正创建任务时按 video_replicate
    # 每日额度扣次数，完整版/48 小时体验不受此限制。
    re.compile(r"^/api/video-replicate(?:/|$)"),
    # 素材管理（一键发布里的"插片头 / 片尾 / 第几秒"拼接工具）：纯本地 ffmpeg 拼接，
    # 不调任何外部 API、不消耗额度，所以免费版也放行 —— 未激活的电脑也能用它拼片。
    re.compile(r"^/api/media_manager(?:/|$)"),
    # 注意结尾的 (?:/|$)：工作区一进去拉的 GET /api/projects/{id}/same-style
    # 和存草稿的 PUT 都不带尾斜杠，2026-09-12 之前只写了 "/same-style/"，导致
    # 免费版打开一键同款必报"同步失败"。
    re.compile(r"^/api/projects/[^/]+/same-style(?:/|$)"),
    # 免费版界面还会用到、但既不花钱、也不解锁任何模块的三个只读接口。
    # 2026-09-27 用户反馈：免费版控制台一直刷这三个 403 红字 ——
    #   /api/job-queue           创作台"生成队列"面板（跨模块，只读）
    #   /api/xiaoshu/skills      小数的 skill 列表（/api/xiaoshu/chat 本来就在最小集里放行）
    #   /api/longstory/projects  生成队列顺带显示长篇剧情在跑的项目（只列项目，不跑任务）
    re.compile(r"^/api/job-queue$"),
    re.compile(r"^/api/render-progress$"),
    re.compile(r"^/api/xiaoshu/skills$"),
    re.compile(r"^/api/longstory/projects$"),
)

FREE_API_PATTERNS = _BOOTSTRAP_PATTERNS + (
    _FREE_TIER_ONLY_PATTERNS if FREE_TIER_ENABLED else ()
)

# 未激活时的提示语。无免费版的包不能再说"基础功能永久免费"。
LICENSE_REQUIRED_DETAIL = (
        "该模块需要激活后才能使用。批量生图、智能配音和 AI 上字幕永久免费；"
        "超清重塑每天可以免费生成 2 次，批量多模块生视频每天 3 条，"
        "一键同款每天 2 条，视频复刻每天 1 次。"
    if FREE_TIER_ENABLED else
    "该功能需要激活码才能使用。未激活的电脑可以免费体验 48 小时全功能，体验结束后请使用激活码继续使用。"
)


def free_tier_allows(path: str) -> bool:
    return any(pattern.match(path) for pattern in FREE_API_PATTERNS)


@app.middleware("http")
async def enforce_license(request: Request, call_next: Any) -> Any:
    path = request.url.path
    if not path.startswith("/api/") or path.startswith("/api/license") or path.startswith("/api/health"):
        return await call_next(request)
    # Remote verification is deliberately infrequent and cached, but it is
    # still blocking I/O. Keep the ASGI event loop responsive during that
    # one shared check so health/media requests never freeze behind TLS.
    status = await run_in_threadpool(license_manager.status)
    if status["enforced"] and not status["valid"] and not free_tier_allows(path):
        return JSONResponse(
            status_code=403,
            content={
                "detail": LICENSE_REQUIRED_DETAIL,
                "license_required": True,
                "tier": status.get("tier") or "free",
                "reason": status.get("error") or "",
            },
        )
    return await call_next(request)


def fail(status: int, message: str) -> HTTPException:
    return HTTPException(status_code=status, detail=message)


def require_full_generation(feature: str) -> None:
    """Independent gate at expensive task creation, outside the generic middleware."""
    try:
        license_manager.require_full_access(feature)
    except PermissionError as exc:
        raise fail(403, str(exc)) from exc


@app.get("/api/license/status")
def license_status() -> dict[str, Any]:
    return license_manager.status()


@app.get("/api/license/announcement")
def license_announcement() -> dict[str, Any]:
    announcement = license_manager.announcement()
    return {
        **announcement,
        "current_version": APP_VERSION,
        "update_available": bool(
            announcement.get("enabled")
            and version_is_newer(
                str(announcement.get("latest_version") or ""),
                APP_VERSION,
            )
        ),
    }


@app.get("/api/license/quota")
def license_quota(feature: str = "same_style", refresh: bool = False) -> dict[str, Any]:
    """免费版每日额度（主页卡片的 "今日剩余 x/y 次" 角标）。只读，不扣次数。

    feature：same_style = 一键同款（每天 2 条）；basic_video = 批量多模块生视频（每天 3 条）；
    upscale = 超清重塑（每天 2 次，实测本机不扣）；video_replicate = 视频复刻（每天 1 次）。
    """
    from .licensing import FREE_DAILY_LIMITS
    if feature not in FREE_DAILY_LIMITS:
        raise fail(400, "未知的免费额度类型")
    return license_manager.free_quota(feature, refresh=refresh)


def _consume_free_quota(feature: str) -> None:
    """Free generation requires server consumption; valid trial/paid licenses are exempt."""
    try:
        if license_manager.status().get("valid"):
            return
    except Exception:  # noqa: BLE001 - 状态读不到就按免费版处理
        pass
    try:
        license_manager.consume_free_quota(feature)
    except RuntimeError as exc:
        raise fail(429, str(exc)) from None
    except Exception as exc:  # noqa: BLE001
        raise fail(429, f"免费额度需要联网校验，请检查网络后重试：{exc}") from None


@app.post("/api/license/activate")
def activate_license(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
    code = str(payload.get("code") or "").strip()
    if not code:
        raise fail(400, "请输入激活码")
    try:
        return license_manager.activate(code)
    except (RuntimeError, ValueError, requests.RequestException) as exc:
        raise fail(400, str(exc)) from exc


def media_url(project_id: str, relative: str | None) -> str | None:
    if not relative:
        return None
    # Reference uploads intentionally reuse stable filenames. Include the
    # current file timestamp so replacing bytes at the same path produces a
    # new browser URL instead of rendering a stale cached image.
    path = project_store.media_path(project_id, relative)
    version = path.stat().st_mtime_ns if path.is_file() else 0
    return f"/api/projects/{project_id}/media/{relative}?v={version}"


def invalidate_video_outputs(project: dict[str, Any], shots: list[dict[str, Any]]) -> None:
    for shot in shots:
        shot.update({
            "optimized_prompt": "", "optimized_prompt_source": "",
            "video": None, "concat_video": None, "status": "pending", "error": "",
        })
    project["final_video"] = None
    generation = project.get("generation") or {}
    generation.update({
        "state": "idle",
        "message": "主体参考已更新，等待重新生成视频",
        "completed": sum(1 for shot in project.get("shots") or [] if shot.get("video")),
        "active_shot": None,
    })


def public_project(project: dict[str, Any]) -> dict[str, Any]:
    result = dict(project)
    result["generation"] = {**project.get("generation", {}), "h3": project_h3(project.get("generation", {}))}
    result["audio_url"] = media_url(project["id"], (project.get("audio") or {}).get("path"))
    result["character_reference_url"] = media_url(project["id"], project.get("character_reference"))
    result["style_reference_url"] = media_url(project["id"], project.get("style_reference"))
    result["product_reference_url"] = media_url(project["id"], project.get("product_reference"))
    result["final_video_url"] = media_url(project["id"], project.get("final_video"))
    result["ecom_grid_sheet_url"] = media_url(project["id"], project.get("ecom_grid_sheet"))
    result["ecom_selected_image_url"] = media_url(project["id"], project.get("ecom_selected_image"))
    result["ecom_video_url"] = media_url(project["id"], project.get("ecom_video"))
    result["ecom_grid"] = [
        {**item, "url": media_url(project["id"], item.get("path"))}
        for item in project.get("ecom_grid") or [] if isinstance(item, dict)
    ]
    # 旁白漫剧的多主体：每张主体图也生成一个可访问的 URL 给界面用。
    result["extra_subjects"] = [
        {**item, "image_url": media_url(project["id"], item.get("image"))}
        for item in project.get("extra_subjects") or [] if isinstance(item, dict)
    ]
    result["ecom_segments"] = [
        {
            **segment,
            "video_url": media_url(project["id"], segment.get("video")),
        }
        for segment in project.get("ecom_segments") or [] if isinstance(segment, dict)
    ]
    ecom_rep = project.get("ecom_replicate") or {}
    result["ecom_replicate"] = {
        **ecom_rep,
        "uploads": [
            {
                **item,
                "url": media_url(project["id"], item.get("path")),
                "video_url": media_url(project["id"], item.get("video")),
            }
            for item in ecom_rep.get("uploads") or [] if isinstance(item, dict)
        ],
        "template_segments": [
            {
                **segment,
                "video_url": media_url(project["id"], segment.get("video")),
            }
            for segment in ecom_rep.get("template_segments") or [] if isinstance(segment, dict)
        ],
    }
    result["basic_reference_images"] = [
        {**item, "url": media_url(project["id"], item.get("path"))}
        for item in project.get("basic_reference_images") or [] if isinstance(item, dict)
    ]
    result["basic_reference_audios"] = [
        {**item, "url": media_url(project["id"], item.get("path"))}
        for item in project.get("basic_reference_audios") or [] if isinstance(item, dict)
    ]
    result["basic_image_references"] = [
        {**item, "url": media_url(project["id"], item.get("path"))}
        for item in project.get("basic_image_references") or [] if isinstance(item, dict)
    ]
    result["basic_image_slots"] = {
        key: {
            **slot,
            "references": [
                {**ref, "url": media_url(project["id"], ref.get("path"))}
                for ref in slot.get("references") or [] if isinstance(ref, dict)
            ],
            "results": [
                {**item, "url": media_url(project["id"], item.get("path"))}
                for item in slot.get("results") or [] if isinstance(item, dict)
            ],
        }
        for key, slot in (project.get("basic_image_slots") or {}).items()
    }
    result["basic_video_slots"] = {
        mode: {
            key: {
                **slot,
                "references": [
                    {**ref, "url": media_url(project["id"], ref.get("path"))}
                    for ref in slot.get("references") or [] if isinstance(ref, dict)
                ],
                "audios": [
                    {**ref, "url": media_url(project["id"], ref.get("path"))}
                    for ref in slot.get("audios") or [] if isinstance(ref, dict)
                ],
                "videos": [
                    {**ref, "url": media_url(project["id"], ref.get("path"))}
                    for ref in slot.get("videos") or [] if isinstance(ref, dict)
                ],
                "result_url": media_url(project["id"], slot.get("result")),
            }
            for key, slot in (mode_slots or {}).items() if isinstance(slot, dict)
        }
        for mode, mode_slots in (project.get("basic_video_slots") or {}).items()
    }
    result["basic_video_result_url"] = media_url(project["id"], project.get("basic_video_result"))
    result["basic_image_result_url"] = media_url(project["id"], project.get("basic_image_result"))
    result["shots"] = [
        {
            **shot,
            "image_url": media_url(project["id"], shot.get("image")),
            "subject_reference_url": media_url(project["id"], shot.get("subject_reference")),
            "subject_reference_effective": should_bind_subject_reference(project, shot),
            "subject_reference_reason": subject_reference_reason(project, shot),
            # 这一镜最终会挂哪几位主体（AI 归因优先，回落到名字/别名逐字匹配）——
            # 给界面显示用，用户在第三步就能核对"软件到底认成了谁"。
            "subject_names_resolved": (
                # respect_selection=True：用户在第三步手动勾选过就以他的选择为准，
                # 界面那行「本镜会挂这些主体图」必须和真正挂上去的图一致。
                # 另外：手动设成「不绑定」时这一镜**一张主体图都不挂**，要回空列表 ——
                # 否则界面上的头像还亮着、那行字还说"会挂这些主体图"，与事实不符
                # （2026-10-02 用户反馈："点了不绑定，下面的图还得手动一个个取消"）。
                [] if str(shot.get("subject_reference_mode") or "").strip().lower() == "none"
                else shot_subject_names(project, shot, respect_selection=True)
                if project.get("module_type") == "narrative_comic" else []
            ),
            "environment_only": (
                narrative_environment_only(shot)
                if project.get("module_type") == "narrative_comic" else
                False
            ),
            "video_url": media_url(project["id"], shot.get("video")),
        }
        for shot in project.get("shots") or []
    ]
    result["storyboard_groups"] = [
        {**group, "sheet_url": media_url(project["id"], group.get("sheet"))}
        for group in project.get("storyboard_groups") or []
    ]
    return result


@app.exception_handler(ValueError)
async def value_error_handler(_, exc: ValueError) -> JSONResponse:
    return JSONResponse(status_code=400, content={"detail": str(exc)})


@app.exception_handler(Exception)
async def unhandled_error_handler(request: Request, exc: Exception) -> JSONResponse:
    """兜底：没被处理的异常统一写进 data/errors.log，并回一句能看懂的话。

    用户那边只有黑窗口，关了就没有日志 —— 出 500 时至少要能回查；
    界面上那句红字以前只有干巴巴的"请求失败 (500)"，现在带上原因。
    """
    try:
        from .config import DATA_DIR
        log_path = DATA_DIR / "errors.log"
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} "
                         f"{request.method} {request.url.path} =====\n")
            handle.write(traceback.format_exc())
        if log_path.stat().st_size > 1024 * 1024:
            kept = log_path.read_text(encoding="utf-8", errors="replace")[-200_000:]
            log_path.write_text("…（较早的日志已截断）…\n" + kept, encoding="utf-8")
    except Exception:  # noqa: BLE001 - 记日志失败绝不能影响返回
        pass
    # 给用户看的只留一句人话（具体异常已经写进 data/errors.log，要排查去那儿看）——
    # 别把内部报错原文弹到界面上。
    return JSONResponse(status_code=500,
                        content={"detail": "服务端出错了，已记录到 data/errors.log；"
                                           "可以先重试一次，仍然失败请把这个文件发给作者。"})


@app.get("/api/health")
def health() -> dict[str, Any]:
    connected, comfy_message = comfy_client.health()
    settings = settings_store.load(include_secret=True)
    region = active_region(settings)
    return {
        "ok": True,
        "comfy_connected": connected,
        "comfy_message": comfy_message,
        "api_configured": bool(active_key(settings)),
        "rh_region": region,
        "rh_llm_base": llm_base_url(settings),
        "workflow_ready": _workflows_ready(),
    }


def _workflows_ready() -> bool:
    """工作流是否就绪：明文（开发目录）或密文（打包后的发行包）都算就绪。

    打包时 resources/workflows/*.json 会加密成 .json.enc 并删掉明文，
    而这里以前只判断 path.exists() —— 于是发行包里这个字段永远是 False
    （看着像"工作流没就绪"，其实生成完全正常，因为真正读取走的是 read_resource_text）。
    """
    for path in (WORKFLOW_PATH, BASIC_T2V_WORKFLOW_PATH, BASIC_I2V_WORKFLOW_PATH,
                 BASIC_REF2V_WORKFLOW_PATH):
        if path.exists() or path.with_name(path.name + ".enc").exists():
            continue
        return False
    return True


@app.post("/api/comfy/reconnect")
def reconnect_comfy() -> dict[str, Any]:
    connected, message = comfy_client.reconnect()
    settings = settings_store.load(include_secret=True)
    return {
        "ok": True,
        "comfy_connected": connected,
        "comfy_message": message,
        "api_configured": bool(active_key(settings)),
        "rh_region": active_region(settings),
        "rh_llm_base": llm_base_url(settings),
        "workflow_ready": _workflows_ready(),
    }


@app.get("/api/settings")
def get_settings() -> dict[str, Any]:
    return settings_store.load(include_secret=False)


@app.put("/api/settings")
def update_settings(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
    return settings_store.update(payload)


@app.get("/api/projects")
def list_projects() -> list[dict[str, Any]]:
    return project_store.list()


@app.post("/api/projects")
def create_project(payload: dict[str, Any] = Body(default={})) -> dict[str, Any]:
    module_type = str(payload.get("module_type") or "interactive_avatar")
    if module_type not in {
        "interactive_avatar", "narrative_comic", "basic_video", "basic_image", "ecommerce", "music_mv", "same_style",
    }:
        raise ValueError("不支持的创作模块")
    default_name = (
        "未命名同款项目" if module_type == "same_style" else
        "未命名基础视频项目" if module_type == "basic_video" else
        "未命名基础生图项目" if module_type == "basic_image" else
        "未命名电商带货项目" if module_type == "ecommerce" else
        "未命名漫剧解说项目" if module_type == "narrative_comic" else
        "未命名音乐MV项目" if module_type == "music_mv" else
        "未命名数字人项目"
    )
    return public_project(project_store.create(payload.get("name") or default_name, module_type))


@app.get("/api/projects/latest")
def latest_project() -> dict[str, Any]:
    project = project_store.last()
    if project is None:
        project = project_store.create("我的第一个数字人项目")
    return public_project(project)


@app.get("/api/projects/{project_id}")
def get_project(project_id: str) -> dict[str, Any]:
    try:
        return public_project(project_store.load(project_id))
    except FileNotFoundError as exc:
        raise fail(404, str(exc)) from exc


@app.get("/api/style-loras")
def get_style_loras(video_quality: str = "balanced") -> list[dict[str, Any]]:
    return style_lora_catalog(video_quality)


def _protect_stale_patch(
    payload: dict[str, Any], disk: dict[str, Any]
) -> tuple[dict[str, Any], bool]:
    """过期页面提交的整份保存：只允许改文字，媒体 / 进度指针一律以磁盘为准。

    2026-10-04：前端点任何按钮前都会 forceSave 整份 editableProject；如果那份页面
    状态比磁盘旧（长任务刚写完、或者同时开着两个标签），旧快照会把 storyboard_groups、
    shots[].image / video 指针一起退回旧版本 —— 用户看到的是"我导入的四宫格又变回去了"。
    这里把媒体与进度字段替换成磁盘值，文字类字段（提示词、脚本、风格、名字）照旧生效。

    返回值第二项 = "这次是不是真的拦下了东西"：只落后一个版本号、但媒体字段本来就跟
    磁盘一致（最常见的"改个分辨率也弹提示"）时返回 False，前端就静默同步、不弹提示。
    """
    protected = False
    safe = dict(payload)
    if "storyboard_groups" in safe:
        disk_groups = deepcopy(disk.get("storyboard_groups") or [])
        if safe["storyboard_groups"] != disk_groups:
            protected = True
        safe["storyboard_groups"] = disk_groups
    for key in ("final_video", "final_video_stale", "ecom_video", "ecom_final_revision"):
        if key in safe:
            disk_value = deepcopy(disk.get(key))
            if safe[key] != disk_value:
                protected = True
            safe[key] = disk_value
    incoming_generation = safe.get("generation")
    if isinstance(incoming_generation, dict):
        disk_generation = disk.get("generation") or {}
        merged_generation = dict(incoming_generation)
        for key in ("completed", "total", "active_shot", "message", "state"):
            if key in disk_generation:
                if merged_generation.get(key) != disk_generation[key]:
                    protected = True
                merged_generation[key] = deepcopy(disk_generation[key])
        safe["generation"] = merged_generation
    shots = safe.get("shots")
    if isinstance(shots, list):
        disk_shots = {
            int(item["index"]): item for item in disk.get("shots") or []
            if isinstance(item, dict) and item.get("index") is not None
        }
        media_fields = (
            "image", "image_revision", "video", "concat_video", "audio_segment", "prompt_id",
            "status", "video_stale", "attempts", "error", "person_removed",
            "subject_reference_overrides", "subject_selection",
        )
        cleaned_shots: list[dict[str, Any]] = []
        for incoming in shots:
            if not isinstance(incoming, dict) or incoming.get("index") is None:
                continue
            older = disk_shots.get(int(incoming["index"]))
            item = dict(incoming)
            if older and int(incoming.get("image_revision") or 0) < int(older.get("image_revision") or 0):
                for field in media_fields:
                    if field in older:
                        item[field] = deepcopy(older[field])
                    else:
                        item.pop(field, None)
            if item != incoming:
                protected = True
            cleaned_shots.append(item)
        safe["shots"] = cleaned_shots
    return safe, protected


@app.patch("/api/projects/{project_id}")
def patch_project(project_id: str, payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
    try:
        before = project_store.load(project_id)
        incoming_revision = int(payload.get("revision") or 0)
        stale_snapshot = bool(
            incoming_revision and incoming_revision < int(before.get("revision") or 0)
        )
        if stale_snapshot:
            payload, protected_any = _protect_stale_patch(payload, before)
        else:
            protected_any = False
        if "generation" in payload:
            previous = before.get("generation") or {}
            if not isinstance(payload["generation"], dict):
                raise ValueError("generation 必须是对象")
            updated = {**previous, **payload["generation"]}
            if "h3" in updated:
                updated["h3"] = normalize_h3(updated["h3"])
            if job_manager.has_active_video(project_id) and any(updated.get(k) != previous.get(k) for k in ("style_lora", "video_quality", "h3", "aspect")):
                raise fail(409, "请等待当前项目任务完成后再修改 LoRA 或视频质量")
            payload = {**payload, "generation": updated}
        patched = public_project(project_store.patch(project_id, payload))
        # 第三步改挂图（切换绑定 / 勾选主体）会清空英文六字段 → 立刻用缓存本地重建，
        # 中文与英文都留在屏幕上（重建 0 次 API 调用）。
        if "shots" in payload:
            _rebuild_narrative_wrappers(project_id)
            patched = public_project(project_store.load(project_id))
        if stale_snapshot and protected_any:
            # 告诉前端"这份页面数据过期了"：它会整份采用服务端版本并提示用户，
            # 免得下一次保存又拿着旧的图/视频指针（那时 revision 已经变新，旧快照保护不再生效）。
            patched["stale_merged"] = True
        return patched
    except ValueError as exc:
        raise fail(400, str(exc)) from exc
    except FileNotFoundError as exc:
        raise fail(404, str(exc)) from exc


@app.delete("/api/projects/{project_id}")
def delete_project(project_id: str) -> dict[str, Any]:
    if job_manager.has_active(project_id):
        raise fail(409, "该项目仍有任务运行，请先停止任务再删除")
    try:
        return public_project(project_store.delete(project_id))
    except FileNotFoundError as exc:
        raise fail(404, str(exc)) from exc


async def _save_upload(project_id: str, upload: UploadFile, folder: str, stem: str) -> str:
    project_dir = project_store.project_dir(project_id)
    suffix = Path(upload.filename or "").suffix.lower()
    allowed = {".png", ".jpg", ".jpeg", ".webp", ".mp3", ".wav", ".m4a", ".aac", ".flac",
               ".mp4", ".mov", ".webm", ".mkv", ".avi"}
    if suffix not in allowed:
        raise ValueError("文件格式不受支持")
    relative = Path(folder) / f"{stem}{suffix}"
    destination = project_dir / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".upload")
    with temporary.open("wb") as handle:
        while chunk := await upload.read(1024 * 1024):
            handle.write(chunk)
    # 覆盖同名文件时（同一组四宫格/同一张分镜图再传一次），Windows 偶尔会因为杀软或
    # 索引服务正在读刚写完的 .upload / 目标文件而让 os.replace 返回 WinError 5。
    # 这里只重试几次 —— **绝不先删目标文件**：万一重试仍失败，用户重试一次即可，
    # 旧文件还在（宁可这次报错，也不能把已有素材删掉）。
    for attempt in range(4):
        try:
            temporary.replace(destination)
            break
        except PermissionError:
            if attempt == 3:
                raise
            await asyncio.sleep(0.2 * (attempt + 1))
    return relative.as_posix()


@app.post("/api/projects/{project_id}/audio")
async def upload_audio(project_id: str, file: UploadFile = File(...)) -> dict[str, Any]:
    project = project_store.load(project_id)
    relative = await _save_upload(project_id, file, "audio", "narration")
    project["audio"] = {"path": relative, "filename": safe_name(file.filename or "旁白音频")}
    project["audio_duration"] = 0.0
    project["step"] = 1
    project["status"] = "draft"
    return public_project(project_store.save(project))


@app.delete("/api/projects/{project_id}/audio")
def delete_audio(project_id: str) -> dict[str, Any]:
    project = project_store.load(project_id)
    relative = (project.get("audio") or {}).get("path")
    if relative:
        project_store.media_path(project_id, str(relative)).unlink(missing_ok=True)
    project["audio"] = None
    project["audio_duration"] = 0.0
    project["step"] = 1
    project["status"] = "draft"
    return public_project(project_store.save(project))


def _replace_relay_reference(
    project: dict[str, Any], project_id: str, field: str, slot: int,
    relative: str, filename: str,
) -> None:
    current = [item for item in project.get(field) or [] if isinstance(item, dict)]
    previous = next((item for item in current if int(item.get("slot") or 0) == slot), None)
    if previous and previous.get("path") != relative:
        project_store.media_path(project_id, str(previous["path"])).unlink(missing_ok=True)
    current = [item for item in current if int(item.get("slot") or 0) != slot]
    current.append({"slot": slot, "path": relative, "filename": safe_name(filename)})
    project[field] = sorted(current, key=lambda item: int(item["slot"]))


def _compress_video_reference(
    project_id: str, relative: str, stem: str,
) -> tuple[str, dict[str, Any]]:
    """基础视频的参考图上传时就过一次常驻尺寸保护（长边 > 2048 或 > 2.4MP 才缩，只缩不放）。

    为什么要提前压：这些图是要交给本地 H3 的，生成时 `comfy_client._copy_input` 还会再压一遍
    （幂等），但提前压能省磁盘、也让界面能像长篇剧情那样显示"原图 → 压缩后（已压缩）"。
    文件名带随机后缀：绝不能和上一张同名，否则替换时"删旧文件"会把刚写好的新图删掉。

    返回 (新的相对路径, 尺寸信息)。
    """
    project_dir = project_store.project_dir(project_id)
    source = project_store.media_path(project_id, relative)
    scratch = source.with_name(f"{source.stem}.upload{source.suffix}")
    source.replace(scratch)
    target = project_dir / "basic_refs" / f"{stem}_{uuid.uuid4().hex[:6]}.png"
    try:
        size_info = prepare_reference_image(scratch, target)
    finally:
        scratch.unlink(missing_ok=True)
    return target.relative_to(project_dir).as_posix(), {
        "original": list(size_info["original"]),
        "final": list(size_info["final"]),
        "compressed": bool(size_info["compressed"]),
    }


def _invalidate_basic_result(project: dict[str, Any], project_id: str, kind: str) -> None:
    field = "basic_video_result" if kind == "video" else "basic_image_result"
    relative = project.get(field)
    if relative:
        project_store.media_path(project_id, str(relative)).unlink(missing_ok=True)
    project[field] = None
    if kind == "video":
        project["basic_optimized_prompt"] = ""
        project["basic_optimized_source"] = ""
    project["status"] = "draft"
    project.setdefault("generation", {}).update({
        "state": "idle", "message": "素材已更新，等待生成",
        "completed": 0, "total": 0, "active_shot": None,
    })


@app.post("/api/projects/{project_id}/basic/reference-image/{slot}")
async def upload_basic_reference_image(
    project_id: str, slot: int, file: UploadFile = File(...),
) -> dict[str, Any]:
    project = project_store.load(project_id)
    module_type = project.get("module_type")
    limit = 4 if module_type == "basic_video" else 9 if module_type == "basic_image" else 0
    if not limit:
        raise fail(400, "当前项目不是基础视频或基础生图")
    if slot < 1 or slot > limit:
        raise fail(400, f"参考图位置无效，当前模块最多 {limit} 张")
    relative = await _save_upload(project_id, file, "basic_refs", f"image_{slot}")
    field = "basic_reference_images" if module_type == "basic_video" else "basic_image_references"
    # 基础视频的参考图是要交给本地 H3 的：和长篇剧情一样，上传时就过一次常驻尺寸保护
    # （长边 > 2048 或 > 2.4MP 才缩，只缩不放），并把压缩前后尺寸记进项目，界面能显示"已压缩"。
    # 生成时 comfy_client._copy_input 还会再过一遍同样的保护，是幂等的，所以这里提前压只会省磁盘。
    # 基础生图的参考图走云端生图接口（不经过本地 H3），保持原图不动。
    size_info: dict[str, Any] | None = None
    if module_type == "basic_video":
        relative, size_info = _compress_video_reference(project_id, relative, f"image_{slot}")
    _replace_relay_reference(project, project_id, field, slot, relative, file.filename or f"参考图 {slot}")
    if size_info:
        for item in project.get(field) or []:
            if isinstance(item, dict) and int(item.get("slot") or 0) == slot:
                item["size"] = size_info
    _invalidate_basic_result(project, project_id, "video" if module_type == "basic_video" else "image")
    return public_project(project_store.save(project))


@app.delete("/api/projects/{project_id}/basic/reference-image/{slot}")
def delete_basic_reference_image(project_id: str, slot: int) -> dict[str, Any]:
    project = project_store.load(project_id)
    module_type = project.get("module_type")
    field = "basic_reference_images" if module_type == "basic_video" else "basic_image_references" if module_type == "basic_image" else ""
    if not field:
        raise fail(400, "当前项目不是基础视频或基础生图")
    current = [item for item in project.get(field) or [] if isinstance(item, dict)]
    for item in current:
        if int(item.get("slot") or 0) == slot:
            project_store.media_path(project_id, str(item.get("path") or "")).unlink(missing_ok=True)
    project[field] = [item for item in current if int(item.get("slot") or 0) != slot]
    _invalidate_basic_result(project, project_id, "video" if module_type == "basic_video" else "image")
    return public_project(project_store.save(project))


@app.post("/api/projects/{project_id}/basic/reference-audio/{slot}")
async def upload_basic_reference_audio(
    project_id: str, slot: int, file: UploadFile = File(...),
) -> dict[str, Any]:
    if slot not in {1, 2, 3, 4}:
        raise fail(400, "参考音频位置无效，最多 4 段")
    project = project_store.load(project_id)
    if project.get("module_type") != "basic_video":
        raise fail(400, "当前项目不是基础视频")
    relative = await _save_upload(project_id, file, "basic_refs", f"audio_{slot}")
    _replace_relay_reference(
        project, project_id, "basic_reference_audios", slot, relative,
        file.filename or f"参考音频 {slot}",
    )
    _invalidate_basic_result(project, project_id, "video")
    return public_project(project_store.save(project))


@app.delete("/api/projects/{project_id}/basic/reference-audio/{slot}")
def delete_basic_reference_audio(project_id: str, slot: int) -> dict[str, Any]:
    project = project_store.load(project_id)
    if project.get("module_type") != "basic_video":
        raise fail(400, "当前项目不是基础视频")
    current = [item for item in project.get("basic_reference_audios") or [] if isinstance(item, dict)]
    for item in current:
        if int(item.get("slot") or 0) == slot:
            project_store.media_path(project_id, str(item.get("path") or "")).unlink(missing_ok=True)
    project["basic_reference_audios"] = [
        item for item in current if int(item.get("slot") or 0) != slot
    ]
    _invalidate_basic_result(project, project_id, "video")
    return public_project(project_store.save(project))


def _invalidate_image_slot_result(project: dict[str, Any], slot: int) -> None:
    slot_data = ensure_basic_image_slots(project).get(str(slot))
    if not slot_data:
        return
    for item in slot_data.get("results") or []:
        if isinstance(item, dict) and item.get("path"):
            project_store.media_path(project["id"], str(item.get("path"))).unlink(missing_ok=True)
    slot_data["results"] = []
    slot_data["error"] = ""
    project["status"] = "draft"


def _video_slot_or_fail(project: dict[str, Any], mode: str, vslot: int) -> dict[str, Any]:
    if mode not in BASIC_VIDEO_MODES:
        raise fail(400, "基础视频模式无效")
    mode_slots = (project.get("basic_video_slots") or {}).get(mode)
    if not isinstance(mode_slots, dict):
        raise fail(400, "基础视频模式无效")
    slot_data = mode_slots.get(str(vslot))
    if not isinstance(slot_data, dict):
        raise fail(400, "基础视频模块位置无效")
    return slot_data


# 基础视频的参考图槽位上限：多参模式按 H3 条件节点的 ref_images 槽位数（9）放开，
# 其余模式（首帧 / 尾帧 / 首尾帧）本来只需要 1–2 张，维持原来的 4 个上限。
_BASIC_VIDEO_IMAGE_SLOT_LIMITS = {"multi_reference": 9}
_BASIC_VIDEO_IMAGE_SLOT_LIMIT = 4


def _basic_video_image_slot_limit(mode: str) -> int:
    return _BASIC_VIDEO_IMAGE_SLOT_LIMITS.get(mode, _BASIC_VIDEO_IMAGE_SLOT_LIMIT)


def _invalidate_video_slot(project: dict[str, Any], project_id: str, slot: dict[str, Any]) -> None:
    relative = slot.get("result")
    if relative:
        project_store.media_path(project_id, str(relative)).unlink(missing_ok=True)
    slot["result"] = None
    slot["error"] = ""
    slot["optimized_prompt"] = ""
    slot["optimized_source"] = ""
    project["status"] = "draft"


def _set_video_slot_reference(
    project: dict[str, Any], project_id: str, slot: dict[str, Any],
    field: str, ref_slot: int, relative: str, filename: str,
    size: dict[str, Any] | None = None,
) -> None:
    current = [item for item in slot.get(field) or [] if isinstance(item, dict)]
    for item in current:
        if int(item.get("slot") or 0) == ref_slot:
            project_store.media_path(project_id, str(item.get("path") or "")).unlink(missing_ok=True)
    entry: dict[str, Any] = {"slot": ref_slot, "path": relative, "filename": safe_name(filename)}
    if size:
        entry["size"] = size
    slot[field] = sorted(
        [item for item in current if int(item.get("slot") or 0) != ref_slot]
        + [entry],
        key=lambda item: int(item["slot"]),
    )


def _remove_video_slot_reference(
    project: dict[str, Any], project_id: str, slot: dict[str, Any], field: str, ref_slot: int,
) -> None:
    current = [item for item in slot.get(field) or [] if isinstance(item, dict)]
    for item in current:
        if int(item.get("slot") or 0) == ref_slot:
            project_store.media_path(project_id, str(item.get("path") or "")).unlink(missing_ok=True)
    slot[field] = [item for item in current if int(item.get("slot") or 0) != ref_slot]


@app.post("/api/projects/{project_id}/basic/image/slot/{slot}/reference-image/{ref_slot}")
async def upload_basic_image_slot_reference(
    project_id: str, slot: int, ref_slot: int, file: UploadFile = File(...),
) -> dict[str, Any]:
    if slot < 1 or slot > 9 or ref_slot < 1 or ref_slot > 9:
        raise fail(400, "基础生图模块或参考图位置无效")
    project = project_store.load(project_id)
    if project.get("module_type") != "basic_image":
        raise fail(400, "当前项目不是基础生图")
    relative = await _save_upload(project_id, file, "basic_refs", f"slot{slot}_ref{ref_slot}")
    slots = ensure_basic_image_slots(project)
    slot_data = slots[str(slot)]
    current = [item for item in slot_data.get("references") or [] if isinstance(item, dict)]
    for item in current:
        if int(item.get("slot") or 0) == ref_slot:
            project_store.media_path(project_id, str(item.get("path") or "")).unlink(missing_ok=True)
    slot_data["references"] = sorted(
        [item for item in current if int(item.get("slot") or 0) != ref_slot]
        + [{"slot": ref_slot, "path": relative, "filename": safe_name(file.filename or f"参考图 {ref_slot}")}],
        key=lambda item: int(item["slot"]),
    )
    _invalidate_image_slot_result(project, slot)
    return public_project(project_store.save(project))


@app.delete("/api/projects/{project_id}/basic/image/slot/{slot}/reference-image/{ref_slot}")
def delete_basic_image_slot_reference(project_id: str, slot: int, ref_slot: int) -> dict[str, Any]:
    if slot < 1 or slot > 9 or ref_slot < 1 or ref_slot > 9:
        raise fail(400, "基础生图模块或参考图位置无效")
    project = project_store.load(project_id)
    if project.get("module_type") != "basic_image":
        raise fail(400, "当前项目不是基础生图")
    slots = ensure_basic_image_slots(project)
    slot_data = slots[str(slot)]
    current = [item for item in slot_data.get("references") or [] if isinstance(item, dict)]
    for item in current:
        if int(item.get("slot") or 0) == ref_slot:
            project_store.media_path(project_id, str(item.get("path") or "")).unlink(missing_ok=True)
    slot_data["references"] = [item for item in current if int(item.get("slot") or 0) != ref_slot]
    _invalidate_image_slot_result(project, slot)
    return public_project(project_store.save(project))


@app.post("/api/projects/{project_id}/basic/image/slot/{slot}/generate")
def generate_basic_image_slot(project_id: str, slot: int, payload: dict[str, Any] = Body(default={})) -> dict[str, Any]:
    if slot < 1 or slot > 9:
        raise fail(400, "基础生图模块位置无效")
    project = project_store.load(project_id)
    if project.get("module_type") != "basic_image":
        raise fail(400, "当前项目不是基础生图")
    count = int(payload.get("count") or 1)
    if count < 1 or count > 8:
        raise fail(400, "单次生成张数必须在 1–8 之间")
    slots = ensure_basic_image_slots(project)
    slots[str(slot)]["count"] = max(1, min(8, count))
    slots[str(slot)]["error"] = ""
    project_store.save(project)
    return submit(project_id, "basic_image_slot", basic_image_slot_work(project_id, slot), f"basic_image:{slot}")


@app.delete("/api/projects/{project_id}/basic/image/slot/{slot}/result/{result_index}")
def delete_basic_image_slot_result(project_id: str, slot: int, result_index: int) -> dict[str, Any]:
    """Delete one generated image from a basic-image slot, keeping the rest."""
    if slot < 1 or slot > 9:
        raise fail(400, "基础生图模块位置无效")
    project = project_store.load(project_id)
    if project.get("module_type") != "basic_image":
        raise fail(400, "当前项目不是基础生图")
    if result_index < 0:
        raise fail(400, "生成结果位置无效")
    slots = ensure_basic_image_slots(project)
    slot_data = slots.get(str(slot))
    if not slot_data:
        raise fail(400, "基础生图模块不存在")
    results = [item for item in slot_data.get("results") or [] if isinstance(item, dict)]
    if result_index >= len(results):
        raise fail(400, "生成结果位置无效")
    item = results[result_index]
    if item.get("path"):
        project_store.media_path(project_id, str(item.get("path"))).unlink(missing_ok=True)
    slot_data["results"] = results[:result_index] + results[result_index + 1:]
    return public_project(project_store.save(project))


@app.post("/api/projects/{project_id}/basic/video/{mode}/slot/{vslot}/reference-image/{ref_slot}")
async def upload_basic_video_slot_reference(
    project_id: str, mode: str, vslot: int, ref_slot: int, file: UploadFile = File(...),
) -> dict[str, Any]:
    if vslot < 1 or vslot > 3 or ref_slot < 1 or ref_slot > _basic_video_image_slot_limit(mode):
        raise fail(400, "基础视频模块或参考图位置无效")
    project = project_store.load(project_id)
    if project.get("module_type") != "basic_video":
        raise fail(400, "当前项目不是基础视频")
    slot_data = _video_slot_or_fail(project, mode, vslot)
    relative = await _save_upload(project_id, file, "basic_refs", f"{mode}_{vslot}_ref{ref_slot}")
    # 参考图进本地 H3 之前必须过尺寸保护：上传时就压好并记下前后尺寸（界面显示"已压缩"）
    relative, size_info = _compress_video_reference(project_id, relative, f"{mode}_{vslot}_ref{ref_slot}")
    _set_video_slot_reference(project, project_id, slot_data, "references", ref_slot, relative,
                              file.filename or f"参考图 {ref_slot}", size_info)
    _invalidate_video_slot(project, project_id, slot_data)
    return public_project(project_store.save(project))


@app.delete("/api/projects/{project_id}/basic/video/{mode}/slot/{vslot}/reference-image/{ref_slot}")
def delete_basic_video_slot_reference(project_id: str, mode: str, vslot: int, ref_slot: int) -> dict[str, Any]:
    if vslot < 1 or vslot > 3 or ref_slot < 1 or ref_slot > _basic_video_image_slot_limit(mode):
        raise fail(400, "基础视频模块或参考图位置无效")
    project = project_store.load(project_id)
    if project.get("module_type") != "basic_video":
        raise fail(400, "当前项目不是基础视频")
    slot_data = _video_slot_or_fail(project, mode, vslot)
    _remove_video_slot_reference(project, project_id, slot_data, "references", ref_slot)
    _invalidate_video_slot(project, project_id, slot_data)
    return public_project(project_store.save(project))


@app.post("/api/projects/{project_id}/basic/video/{mode}/slot/{vslot}/reference-audio/{ref_slot}")
async def upload_basic_video_slot_audio(
    project_id: str, mode: str, vslot: int, ref_slot: int, file: UploadFile = File(...),
) -> dict[str, Any]:
    if vslot < 1 or vslot > 3 or ref_slot < 1 or ref_slot > 4:
        raise fail(400, "基础视频模块或参考音频位置无效")
    project = project_store.load(project_id)
    if project.get("module_type") != "basic_video":
        raise fail(400, "当前项目不是基础视频")
    slot_data = _video_slot_or_fail(project, mode, vslot)
    relative = await _save_upload(project_id, file, "basic_refs", f"{mode}_{vslot}_audio{ref_slot}")
    _set_video_slot_reference(project, project_id, slot_data, "audios", ref_slot, relative, file.filename or f"参考音频 {ref_slot}")
    _invalidate_video_slot(project, project_id, slot_data)
    return public_project(project_store.save(project))


@app.delete("/api/projects/{project_id}/basic/video/{mode}/slot/{vslot}/reference-audio/{ref_slot}")
def delete_basic_video_slot_audio(project_id: str, mode: str, vslot: int, ref_slot: int) -> dict[str, Any]:
    if vslot < 1 or vslot > 3 or ref_slot < 1 or ref_slot > 4:
        raise fail(400, "基础视频模块或参考音频位置无效")
    project = project_store.load(project_id)
    if project.get("module_type") != "basic_video":
        raise fail(400, "当前项目不是基础视频")
    slot_data = _video_slot_or_fail(project, mode, vslot)
    _remove_video_slot_reference(project, project_id, slot_data, "audios", ref_slot)
    _invalidate_video_slot(project, project_id, slot_data)
    return public_project(project_store.save(project))


@app.post("/api/projects/{project_id}/basic/video/{mode}/slot/{vslot}/reference-video/{ref_slot}")
async def upload_basic_video_slot_video(
    project_id: str, mode: str, vslot: int, ref_slot: int, file: UploadFile = File(...),
) -> dict[str, Any]:
    if vslot < 1 or vslot > 3 or ref_slot < 1 or ref_slot > 3:
        raise fail(400, "基础视频模块或参考视频位置无效")
    project = project_store.load(project_id)
    if project.get("module_type") != "basic_video":
        raise fail(400, "当前项目不是基础视频")
    slot_data = _video_slot_or_fail(project, mode, vslot)
    relative = await _save_upload(project_id, file, "basic_refs", f"{mode}_{vslot}_video{ref_slot}")
    _set_video_slot_reference(project, project_id, slot_data, "videos", ref_slot, relative, file.filename or f"参考视频 {ref_slot}")
    _invalidate_video_slot(project, project_id, slot_data)
    return public_project(project_store.save(project))


@app.delete("/api/projects/{project_id}/basic/video/{mode}/slot/{vslot}/reference-video/{ref_slot}")
def delete_basic_video_slot_video(project_id: str, mode: str, vslot: int, ref_slot: int) -> dict[str, Any]:
    if vslot < 1 or vslot > 3 or ref_slot < 1 or ref_slot > 3:
        raise fail(400, "基础视频模块或参考视频位置无效")
    project = project_store.load(project_id)
    if project.get("module_type") != "basic_video":
        raise fail(400, "当前项目不是基础视频")
    slot_data = _video_slot_or_fail(project, mode, vslot)
    _remove_video_slot_reference(project, project_id, slot_data, "videos", ref_slot)
    _invalidate_video_slot(project, project_id, slot_data)
    return public_project(project_store.save(project))


def _invalidate_ecommerce_outputs(project: dict[str, Any]) -> None:
    """Drop the generated grid/segments/video after a route/reference change."""
    project.update({
        "ecom_grid": [], "ecom_grid_sheet": None,
        "ecom_selected_index": None, "ecom_selected_image": None,
        "ecom_segments": [], "ecom_video": None, "ecom_final_revision": 0,
        "step": 1, "status": "draft",
    })
    project.setdefault("generation", {}).update({
        "state": "idle", "message": "素材已更新，请重新生成四宫格",
        "completed": 0, "total": 0, "active_shot": None,
    })


# ---------------------------------------------------------------- 旁白漫剧：多主体
# 2026-10-01 用户需求：主叙事主体之外还能加任意多个"主体"（人物 / 物品 / 场景都行），
# 每个都能命名；名字会出现在文案里，第二步出图、第三步出视频都按名字把对应主体图喂给模型。
# 这一组接口只服务 narrative_comic；别的模块的字段和流程一律不动。

def _require_narrative(project: dict[str, Any]) -> None:
    if project.get("module_type") != "narrative_comic":
        raise fail(400, "多主体只用于自动漫剧解说")


def _rebuild_narrative_wrappers(project_id: str) -> None:
    """绑定/勾选主体变化后：六字段外壳要跟着新挂图重建，但**不该把英文整段刷成空白**。

    2026-10-01 用户反馈："切换绑定主体时旁边的中英文提示词会被强行刷掉，不太好"。
    事实是：中文一直保留；被清空的是英文六字段（因为里面的 <Picture N> 挂图映射变了，
    必须重建）。这里在清空之后**立刻用缓存本地重建**：只要中文没改过、并且已经翻好的
    英文动作段还在（video_prompt_h3 + source 匹配），重建**0 次 API 调用**，用户看不到
    任何文字消失。没有可用缓存时就保持空白，等用户自己点「优化提示词格式」。
    """
    project = project_store.load(project_id)
    if project.get("module_type") != "narrative_comic":
        return
    project_dir = project_store.project_dir(project_id)
    changed = False
    for shot in project.get("shots") or []:
        if str(shot.get("optimized_prompt") or "").strip():
            continue
        text = str(shot.get("video_prompt") or "").strip()
        action = str(shot.get("video_prompt_h3") or "").strip()
        source = str(shot.get("video_prompt_h3_source") or "").strip()
        if not text or not action or source != text:
            continue
        try:
            rebuilt = ai_service._narrative_h3_prompt(
                project, shot, should_bind_subject_reference(project, shot), project_dir,
            )
        except Exception:
            continue
        if not rebuilt or not _valid_narrative_h3_prompt(rebuilt):
            continue
        shot["optimized_prompt"] = rebuilt
        shot["optimized_prompt_source"] = text
        changed = True
    if changed:
        project_store.save(project)


def _mark_subject_change(project: dict[str, Any]) -> None:
    """多主体新增/删除后：只把已有视频标成"待重做"，不直接删掉用户的成片。

    2026-10-01：用户对"做好的视频突然不见了"非常敏感（第三步丢过整批），所以这里
    跟"换主体参考图"那条重的失效逻辑区别开：已经生成的视频原样留着，只标脏，
    用户自己决定要不要重跑；重新生成对应四宫格时，那条路本来就会清掉这几镜的视频。
    """
    for shot in project.get("shots") or []:
        if shot.get("video"):
            shot["video_stale"] = True
    project.setdefault("generation", {}).update({
        "state": "idle",
        "message": "多主体已更新：点过名的镜头需要重新生成视频",
        "active_shot": None,
    })


@app.post("/api/projects/{project_id}/subjects")
async def add_subject(project_id: str, file: UploadFile = File(...), name: str = "") -> dict[str, Any]:
    project = project_store.load(project_id)
    _require_narrative(project)
    subject_id = uuid.uuid4().hex[:8]
    relative = await _save_upload(project_id, file, "assets", f"subject_{subject_id}")
    subjects = list(project.get("extra_subjects") or [])
    subjects.append({"id": subject_id, "name": (name or "").strip()[:40], "image": relative})
    project["extra_subjects"] = subjects
    _mark_subject_change(project)
    return public_project(project_store.save(project))


@app.patch("/api/projects/{project_id}/subjects/{subject_id}")
def rename_subject(project_id: str, subject_id: str, payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
    project = project_store.load(project_id)
    _require_narrative(project)
    name = str(payload.get("name") or "").strip()[:40]
    aliases = str(payload.get("aliases") or "").strip()[:120]

    def mutator(current: dict[str, Any]) -> None:
        for item in current.get("extra_subjects") or []:
            if isinstance(item, dict) and str(item.get("id")) == subject_id:
                item["name"] = name
                item["aliases"] = aliases

    return public_project(project_store.update(project_id, mutator))


@app.delete("/api/projects/{project_id}/subjects/{subject_id}")
def remove_subject(project_id: str, subject_id: str) -> dict[str, Any]:
    project = project_store.load(project_id)
    _require_narrative(project)

    def mutator(current: dict[str, Any]) -> None:
        current["extra_subjects"] = [
            item for item in (current.get("extra_subjects") or [])
            if not (isinstance(item, dict) and str(item.get("id")) == subject_id)
        ]
        _mark_subject_change(current)

    return public_project(project_store.update(project_id, mutator))


@app.post("/api/projects/{project_id}/reference/{kind}")
async def upload_reference(project_id: str, kind: str, file: UploadFile = File(...)) -> dict[str, Any]:
    if kind not in {"character", "style"}:
        raise fail(400, "参考图类型无效")
    project = project_store.load(project_id)
    relative = await _save_upload(project_id, file, "assets", f"{kind}_reference")
    project[f"{kind}_reference"] = relative
    if project.get("module_type") == "ecommerce":
        _invalidate_ecommerce_outputs(project)
    if kind == "character":
        invalidate_video_outputs(project, project.get("shots") or [])
    if kind == "style":
        style_path = project_store.project_dir(project_id) / relative
        project["style_reference_summary"] = ai_service.objective_style_reference(style_path)
    return public_project(project_store.save(project))


@app.post("/api/projects/{project_id}/ecommerce/product")
async def upload_ecommerce_product(project_id: str, file: UploadFile = File(...)) -> dict[str, Any]:
    project = project_store.load(project_id)
    if project.get("module_type") != "ecommerce":
        raise fail(400, "当前项目不是电商带货")
    relative = await _save_upload(project_id, file, "assets", "product_reference")
    project["product_reference"] = relative
    _invalidate_ecommerce_outputs(project)
    return public_project(project_store.save(project))


@app.delete("/api/projects/{project_id}/ecommerce/product")
def delete_ecommerce_product(project_id: str) -> dict[str, Any]:
    project = project_store.load(project_id)
    if project.get("module_type") != "ecommerce":
        raise fail(400, "当前项目不是电商带货")
    relative = project.get("product_reference")
    if relative:
        project_store.media_path(project_id, str(relative)).unlink(missing_ok=True)
    project["product_reference"] = None
    _invalidate_ecommerce_outputs(project)
    return public_project(project_store.save(project))


@app.post("/api/projects/{project_id}/ecommerce/reset-grid")
def reset_ecommerce_grid(project_id: str) -> dict[str, Any]:
    project = project_store.load(project_id)
    if project.get("module_type") != "ecommerce":
        raise fail(400, "当前项目不是电商带货")
    ecom_dir = project_store.project_dir(project_id) / "ecom"
    if ecom_dir.exists():
        for child in ecom_dir.iterdir():
            if child.is_dir():
                shutil.rmtree(child)
            else:
                child.unlink(missing_ok=True)
    project.update({
        "ecom_grid": [], "ecom_grid_sheet": None,
        "ecom_selected_index": None, "ecom_selected_image": None,
        "ecom_segments": [], "ecom_video": None, "ecom_final_revision": 0,
        "step": 1, "status": "draft",
    })
    project.setdefault("generation", {}).update({
        "state": "idle", "message": "已重置四宫格，可重新生成",
        "completed": 0, "total": 0, "active_shot": None,
    })
    return public_project(project_store.save(project))


@app.post("/api/projects/{project_id}/ecommerce/select")
def select_ecommerce_image(project_id: str, payload: dict[str, Any] = Body(default={})) -> dict[str, Any]:
    project = project_store.load(project_id)
    if project.get("module_type") != "ecommerce":
        raise fail(400, "当前项目不是电商带货")
    raw = payload.get("index")
    try:
        index = int(raw)
    except (TypeError, ValueError):
        raise fail(400, "请选择 1–4 其中的一格")
    cell = next(
        (item for item in project.get("ecom_grid") or [] if int(item.get("index") or 0) == index),
        None,
    )
    if not cell:
        raise fail(404, "选中的四宫格不存在")
    project["ecom_selected_index"] = index
    project["ecom_selected_image"] = cell["path"]
    project["step"] = 3
    project["status"] = "selected"
    project["ecom_video"] = None
    project["ecom_segments"] = []
    project.setdefault("generation", {}).update({
        "state": "idle", "message": f"已选择第 {index} 格，进入第三步生成{('产品视频' if not project.get('character_reference') else '带货视频')}",
        "completed": 0, "total": 0, "active_shot": None,
    })
    return public_project(project_store.save(project))


@app.post("/api/projects/{project_id}/ecommerce/grid")
def generate_ecommerce_grid(project_id: str, payload: dict[str, Any] = Body(default={})) -> dict[str, Any]:
    index = payload.get("grid_index")
    if index is not None and (type(index) is not int or index not in range(1, 5)):
        raise fail(400, "请选择 1–4 其中的一格")
    if job_manager.has_active(project_id):
        raise fail(409, "请等待当前项目的任务完成后再生成主图")
    return submit(project_id, "ecommerce_grid", ecommerce_grid_work(project_id, index))


@app.post("/api/projects/{project_id}/ecommerce/grid/{index}/image-upload")
async def upload_ecommerce_grid_image(project_id: str, index: int, file: UploadFile = File(...)) -> dict[str, Any]:
    project = project_store.load(project_id)
    if project.get("module_type") != "ecommerce":
        raise fail(400, "当前项目不是电商带货")
    if index not in range(1, 5):
        raise fail(400, "请选择 1–4 其中的一格")
    if job_manager.has_active(project_id):
        raise fail(409, "请等待当前项目的任务完成后再上传主图")
    if Path(file.filename or "").suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
        raise fail(400, "仅支持图片（JPEG / PNG / WEBP）")
    try:
        with Image.open(file.file) as image:
            image.verify()
        await file.seek(0)
    except Exception as exc:
        raise fail(400, "图片无法读取，请选择有效图片") from exc
    # Keep prior cell files and generated clips intact; only replace this slot's pointer.
    relative = await _save_upload(project_id, file, "ecom/uploads", f"grid_{index}_{uuid.uuid4().hex[:12]}")

    def mutate(current: dict[str, Any]) -> None:
        cells = {int(cell["index"]): cell for cell in current.get("ecom_grid") or []}
        cells[index] = {"index": index, "path": relative}
        current["ecom_grid"] = [cells[key] for key in sorted(cells)]
        if current.get("ecom_selected_index") == index:
            current.update({"ecom_selected_image": relative, "ecom_segments": [],
                            "ecom_video": None, "ecom_final_revision": 0, "status": "selected"})
        current["step"] = 2

    return public_project(project_store.update(project_id, mutate))


@app.post("/api/projects/{project_id}/ecommerce/prepare")
def prepare_ecommerce(project_id: str) -> dict[str, Any]:
    return submit(project_id, "ecommerce_prepare", ecommerce_prepare_work(project_id))


@app.post("/api/projects/{project_id}/ecommerce/generate")
def generate_ecommerce_video(project_id: str, payload: dict[str, Any] = Body(default={})) -> dict[str, Any]:
    require_full_generation("ecommerce_video")
    raw_indices = payload.get("segment_indices") or []
    segment_indices = [int(value) for value in raw_indices] if isinstance(raw_indices, list) else None
    return submit(
        project_id,
        "ecommerce_video",
        ecommerce_video_work(project_id, segment_indices, bool(payload.get("concat_after", True))),
    )


@app.post("/api/projects/{project_id}/ecommerce/optimize")
def optimize_ecommerce_prompt(project_id: str, payload: dict[str, Any] = Body(default={})) -> dict[str, Any]:
    raw_indices = payload.get("segment_indices") or []
    segment_indices = [int(value) for value in raw_indices] if isinstance(raw_indices, list) else None
    return submit(
        project_id,
        "ecommerce_optimize",
        ecommerce_optimize_work(project_id, segment_indices),
    )


@app.post("/api/projects/{project_id}/ecommerce/replicate/upload")
async def upload_ecommerce_replicate(project_id: str, files: list[UploadFile] = File(...)) -> dict[str, Any]:
    project = project_store.load(project_id)
    if project.get("module_type") != "ecommerce":
        raise fail(400, "当前项目不是电商带货")
    rep = project.setdefault("ecom_replicate", {})
    rep.setdefault("uploads", [])
    uploads = rep["uploads"]
    if not files:
        raise fail(400, "请选择要上传的复刻主图")
    if len(uploads) + len(files) > 20:
        raise fail(400, "最多上传 20 张复刻主图")
    allowed = (".jpg", ".jpeg", ".png", ".webp")
    project_dir = project_store.project_dir(project_id)
    for file in files:
        filename = (file.filename or "").lower()
        if not any(filename.endswith(ext) for ext in allowed):
            raise fail(400, "仅支持图片（JPEG / PNG / WEBP）")
        next_index = max([int(item.get("index") or 0) for item in uploads], default=0) + 1
        subdir = project_dir / "ecom" / "replicate" / f"{next_index:03d}"
        subdir.mkdir(parents=True, exist_ok=True)
        dest = subdir / "main.jpg"
        with dest.open("wb") as handle:
            shutil.copyfileobj(file.file, handle)
        uploads.append({
            "index": next_index,
            "path": f"ecom/replicate/{next_index:03d}/main.jpg",
            "video": None, "status": "idle", "error": "", "revision": 0,
        })
    project["ecom_replicate"] = rep
    project_store.save(project)
    return public_project(project)


@app.delete("/api/projects/{project_id}/ecommerce/replicate/upload/{index}")
def delete_ecommerce_replicate_upload(project_id: str, index: int) -> dict[str, Any]:
    project = project_store.load(project_id)
    if project.get("module_type") != "ecommerce":
        raise fail(400, "当前项目不是电商带货")
    rep = project.get("ecom_replicate") or {}
    uploads = rep.get("uploads") or []
    if not any(int(item.get("index") or 0) == index for item in uploads):
        raise fail(404, "未找到该复刻主图")
    rep["uploads"] = [item for item in uploads if int(item.get("index") or 0) != index]
    project["ecom_replicate"] = rep
    subdir = project_store.project_dir(project_id) / "ecom" / "replicate" / f"{index:03d}"
    if subdir.exists():
        shutil.rmtree(subdir)
    project_store.save(project)
    return public_project(project)


@app.post("/api/projects/{project_id}/ecommerce/replicate/sync-template")
def sync_ecommerce_replicate_template(project_id: str) -> dict[str, Any]:
    project = project_store.load(project_id)
    if project.get("module_type") != "ecommerce":
        raise fail(400, "当前项目不是电商带货")
    segments = project.get("ecom_segments") or []
    if not segments:
        raise fail(400, "当前还没有可用的带货分段，请先完成第三步生成分段与提示词")
    rep = project.setdefault("ecom_replicate", {})
    rep["template_segments"] = deepcopy(segments)
    project["ecom_replicate"] = rep
    project_store.save(project)
    return public_project(project)


@app.post("/api/projects/{project_id}/ecommerce/replicate/replace/{index}")
async def replace_ecommerce_replicate(project_id: str, index: int, file: UploadFile = File(...)) -> dict[str, Any]:
    project = project_store.load(project_id)
    if project.get("module_type") != "ecommerce":
        raise fail(400, "当前项目不是电商带货")
    rep = project.get("ecom_replicate") or {}
    uploads = rep.get("uploads") or []
    target = next((item for item in uploads if int(item.get("index") or 0) == index), None)
    if not target:
        raise fail(404, "未找到该复刻主图")
    filename = (file.filename or "").lower()
    if not any(filename.endswith(ext) for ext in (".jpg", ".jpeg", ".png", ".webp")):
        raise fail(400, "仅支持图片（JPEG / PNG / WEBP）")
    subdir = project_store.project_dir(project_id) / "ecom" / "replicate" / f"{index:03d}"
    subdir.mkdir(parents=True, exist_ok=True)
    dest = subdir / "main.jpg"
    with dest.open("wb") as handle:
        shutil.copyfileobj(file.file, handle)
    for child in subdir.iterdir():
        if child.name != "main.jpg":
            if child.is_dir():
                shutil.rmtree(child)
            else:
                child.unlink()
    target["video"] = None
    target["status"] = "idle"
    target["error"] = ""
    target["revision"] = 0
    rep["uploads"] = uploads
    project["ecom_replicate"] = rep
    project_store.save(project)
    return public_project(project)


@app.post("/api/projects/{project_id}/ecommerce/replicate/clear")
def clear_ecommerce_replicate_results(project_id: str) -> dict[str, Any]:
    project = project_store.load(project_id)
    if project.get("module_type") != "ecommerce":
        raise fail(400, "当前项目不是电商带货")
    rep = project.get("ecom_replicate") or {}
    uploads = rep.get("uploads") or []
    project_dir = project_store.project_dir(project_id)
    for item in uploads:
        subdir = project_dir / "ecom" / "replicate" / f"{int(item.get('index') or 0):03d}"
        if subdir.exists():
            for child in subdir.iterdir():
                if child.name != "main.jpg":
                    if child.is_dir():
                        shutil.rmtree(child)
                    else:
                        child.unlink()
        item["video"] = None
        item["status"] = "idle"
        item["error"] = ""
        item["revision"] = 0
    rep["uploads"] = uploads
    project["ecom_replicate"] = rep
    project_store.save(project)
    return public_project(project)


@app.post("/api/projects/{project_id}/ecommerce/replicate/run")
def run_ecommerce_replicate(project_id: str) -> dict[str, Any]:
    require_full_generation("ecommerce_replicate")
    return submit(project_id, "ecommerce_replicate", ecommerce_replicate_run_work(project_id))


@app.delete("/api/projects/{project_id}/reference/{kind}")
def delete_reference(project_id: str, kind: str) -> dict[str, Any]:
    if kind not in {"character", "style"}:
        raise fail(400, "参考图类型无效")
    project = project_store.load(project_id)
    relative = project.get(f"{kind}_reference")
    if relative:
        path = project_store.media_path(project_id, relative)
        path.unlink(missing_ok=True)
    project[f"{kind}_reference"] = None
    if project.get("module_type") == "ecommerce":
        _invalidate_ecommerce_outputs(project)
    if kind == "character":
        invalidate_video_outputs(project, project.get("shots") or [])
    if kind == "style":
        project["style_reference_summary"] = ""
    return public_project(project_store.save(project))


@app.post("/api/projects/{project_id}/shots/{shot_index}/subject-reference")
async def upload_shot_subject_reference(
    project_id: str,
    shot_index: int,
    file: UploadFile = File(...),
) -> dict[str, Any]:
    """Bind a clear identity image to one H3 shot in addition to its storyboard frame."""
    project = project_store.load(project_id)
    shot = next((item for item in project.get("shots") or [] if int(item["index"]) == shot_index), None)
    if not shot:
        raise fail(404, "镜头不存在")
    relative = await _save_upload(
        project_id, file, f"shots/shot_{shot_index:03d}", "subject_reference"
    )
    shot["subject_reference"] = relative
    shot["subject_reference_mode"] = "bind"
    invalidate_video_outputs(project, [shot])
    return public_project(project_store.save(project))


@app.delete("/api/projects/{project_id}/shots/{shot_index}/subject-reference")
def delete_shot_subject_reference(project_id: str, shot_index: int) -> dict[str, Any]:
    project = project_store.load(project_id)
    shot = next((item for item in project.get("shots") or [] if int(item["index"]) == shot_index), None)
    if not shot:
        raise fail(404, "镜头不存在")
    relative = shot.get("subject_reference")
    if relative:
        project_store.media_path(project_id, relative).unlink(missing_ok=True)
    shot["subject_reference"] = None
    shot["subject_reference_mode"] = "auto"
    invalidate_video_outputs(project, [shot])
    return public_project(project_store.save(project))


@app.post("/api/projects/{project_id}/shots/{shot_index}/subject-reference-mode")
def set_shot_subject_reference_mode(project_id: str, shot_index: int, payload: dict[str, Any] = Body(default={})) -> dict[str, Any]:
    """Manually override one shot's identity-reference policy (auto/bind/none).

    The auto policy only hides the global character reference on clearly
    environment-only / empty / no-obvious-subject narrative shots. This endpoint
    lets the user force the choice per shot; switching the mode immediately
    invalidates that shot's stored English prompt and video so it is regenerated
    under the new reference stack.
    """
    project = project_store.load(project_id)
    shot = next((item for item in project.get("shots") or [] if int(item["index"]) == shot_index), None)
    if not shot:
        raise fail(404, "镜头不存在")
    raw = str(payload.get("mode") or "auto").strip().lower()
    if raw not in {"auto", "bind", "none"}:
        raise fail(400, "身份模式只支持 auto / bind / none")
    shot["subject_reference_mode"] = raw
    invalidate_video_outputs(project, [shot])
    project["status"] = "draft"
    project_store.save(project)
    # 英文六字段刚被清空（挂图变了必须重建）→ 立刻用缓存本地重建，别让用户看到文字消失。
    _rebuild_narrative_wrappers(project_id)
    return public_project(project_store.load(project_id))


@app.post("/api/projects/{project_id}/shots/{shot_index}/subject-override")
async def upload_shot_subject_override(
    project_id: str, shot_index: int, name: str = "", file: UploadFile = File(...),
) -> dict[str, Any]:
    """旁白漫剧：把"这一镜的某一位主体"单独换一张图（第三步头像上的「替换」）。

    只影响**这一镜的视频挂图**（不进第二步四宫格出图）；换完只把这一镜的旧视频标脏，
    并用缓存的英文动作段本地重建六字段（0 次 API 调用）。
    """
    project = project_store.load(project_id)
    _require_narrative(project)
    shot = next((item for item in project.get("shots") or [] if int(item["index"]) == shot_index), None)
    if not shot:
        raise fail(404, "镜头不存在")
    subject_name = (name or "").strip()[:40]
    if not subject_name:
        raise fail(400, "请指定要替换哪一位主体")
    relative = await _save_upload(
        project_id, file, "assets", f"subject_override_{shot_index}_{uuid.uuid4().hex[:8]}",
    )
    overrides = dict(shot.get("subject_reference_overrides") or {})
    overrides[subject_name] = relative
    shot["subject_reference_overrides"] = overrides
    invalidate_video_outputs(project, [shot])
    project["status"] = "draft"
    project_store.save(project)
    _rebuild_narrative_wrappers(project_id)
    return public_project(project_store.load(project_id))


@app.delete("/api/projects/{project_id}/shots/{shot_index}/subject-override")
def remove_shot_subject_override(project_id: str, shot_index: int, name: str = "") -> dict[str, Any]:
    """恢复用第一步那张主体图（删掉这一镜的单独替换）。"""
    project = project_store.load(project_id)
    _require_narrative(project)
    shot = next((item for item in project.get("shots") or [] if int(item["index"]) == shot_index), None)
    if not shot:
        raise fail(404, "镜头不存在")
    overrides = dict(shot.get("subject_reference_overrides") or {})
    overrides.pop((name or "").strip()[:40], None)
    if overrides:
        shot["subject_reference_overrides"] = overrides
    else:
        shot.pop("subject_reference_overrides", None)
    invalidate_video_outputs(project, [shot])
    project["status"] = "draft"
    project_store.save(project)
    _rebuild_narrative_wrappers(project_id)
    return public_project(project_store.load(project_id))


@app.post("/api/projects/{project_id}/shots/{shot_index}/image-upload")
async def upload_shot_image(project_id: str, shot_index: int, file: UploadFile = File(...)) -> dict[str, Any]:
    project = project_store.load(project_id)
    shot = next((item for item in project["shots"] if item["index"] == shot_index), None)
    if not shot:
        raise fail(404, "镜头不存在")
    relative = await _save_upload(project_id, file, f"shots/shot_{shot_index:03d}", "storyboard")
    group = next(
        (item for item in project.get("storyboard_groups") or [] if shot_index in item.get("shot_indices", [])),
        None,
    )
    if group and group.get("sheet"):
        position = list(group.get("shot_indices") or []).index(shot_index)
        with storyboard_file_lock:
            ai_service.replace_sheet_cell(
                project_store.project_dir(project_id) / str(group["sheet"]),
                project_store.project_dir(project_id) / relative,
                position,
            )
    shot.update({
        "image": relative,
        "video_prompt": "",
        "video_prompt_user_edited": False,
        "optimized_prompt": "",
        "optimized_prompt_source": "",
        "video_prompt_h3": "",
        "video_prompt_h3_source": "",
        "video": None,
        "concat_video": None,
        "audio_segment": None,
        "status": "pending",
        "error": "",
        "image_revision": int(shot.get("image_revision", 0)) + 1,
    })
    if group:
        group["image_revision"] = int(group.get("image_revision", 0)) + 1
    project["final_video"] = None
    return public_project(project_store.save(project))


@app.post("/api/projects/{project_id}/storyboards/{group_index}/upload")
async def upload_storyboard_group(
    project_id: str,
    group_index: int,
    file: UploadFile = File(...),
) -> dict[str, Any]:
    """Import an RH-downloaded 2x2 sheet and reconnect it to its shot cells."""
    project = project_store.load(project_id)
    group = next(
        (item for item in project.get("storyboard_groups") or [] if int(item["index"]) == group_index),
        None,
    )
    if not group:
        raise fail(404, "四宫格分组不存在")
    uploaded = await _save_upload(
        project_id, file, "storyboards", f"import_group_{group_index:03d}"
    )
    project_dir = project_store.project_dir(project_id)
    source = project_dir / uploaded
    sheet_rel = f"storyboards/group_{group_index:03d}.jpg"
    sheet_path = project_dir / sheet_rel
    group_shots = [
        next(item for item in project["shots"] if int(item["index"]) == int(shot_index))
        for shot_index in group.get("shot_indices") or []
    ]
    outputs = [
        project_dir / "shots" / f'shot_{int(shot["index"]):03d}' / "storyboard.jpg"
        for shot in group_shots
    ]
    try:
        with storyboard_file_lock, Image.open(source) as image:
            sheet_path.parent.mkdir(parents=True, exist_ok=True)
            image.convert("RGB").save(sheet_path, "JPEG", quality=95)
            ai_service.neutralize_unused_panels(sheet_path, len(group_shots))
            ai_service.split_sheet(sheet_path, outputs)
    except (OSError, ValueError) as exc:
        raise fail(400, f"无法读取四宫格图片：{exc}") from exc

    for shot, output in zip(group_shots, outputs):
        shot.update({
            "image": output.relative_to(project_dir).as_posix(),
            "image_revision": int(shot.get("image_revision", 0)) + 1,
            "video_prompt": "",
            "video_prompt_user_edited": False,
            "optimized_prompt": "",
            "optimized_prompt_source": "",
            "video_prompt_h3": "",
            "video_prompt_h3_source": "",
            "video": None,
            "concat_video": None,
            "audio_segment": None,
            "status": "pending",
            "error": "",
        })
    group.update({
        "sheet": sheet_rel,
        "status": "complete",
        "error": "",
        "image_revision": int(group.get("image_revision", 0)) + 1,
        # 2026-10-04：标记"这组是用户手动导入的本地四宫格"。一键全自动 /「生成全部四宫格」
        # 默认跳过带这个标记的组，免得后台任务把用户手工换好的图覆盖掉。
        "sheet_source": "import",
        "imported_at": time.time(),
    })
    # 换了分镜后**不再把 step 退回第 2 步**（2026-09-27 用户要求）：
    # 一退回，第 3 步就被侧边栏判定为不可用，用户只能回第 2 步点「确认分镜，进入漫剧制作」，
    # 而那条任务会给**所有**镜头重写提示词，把已完成的视频全标成"待重做"——
    # 用户看到的就是"视频全没了"。保持第 3 步可点：这一组镜头的提示词已清空，
    # 回第 3 步选中它们点「重生所选镜头提示词」即可，其它镜头完全不受影响。
    project.update({
        "status": "storyboard_replaced",
        "final_video": None,
        "final_video_stale": True,
    })
    return public_project(project_store.save(project))


@app.post("/api/projects/{project_id}/clear-step")
def clear_project_step(project_id: str, payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
    return public_project(project_store.clear_step(project_id, int(payload.get("step") or 1)))


def submit(project_id: str, kind: str, work: Any, tag: str | None = None) -> dict[str, Any]:
    try:
        return job_manager.submit(project_id, kind, work, tag)
    except RuntimeError as exc:
        raise fail(409, str(exc)) from exc


@app.post("/api/projects/{project_id}/analyze")
def analyze(project_id: str) -> dict[str, Any]:
    return submit(project_id, "analyze", analyze_work(project_id))


@app.post("/api/projects/{project_id}/auto-run")
def auto_run(project_id: str, payload: dict[str, Any] = Body(default={})) -> dict[str, Any]:
    """一键全自动：从第一步一键跑到拼好的成片，可选顺带把字幕也识别并烧录好。

    电商带货走的是自己那条线（四宫格 → 自动选一格 → 第三步成片），刻意不跑
    第四步批量复刻。
    """
    require_full_generation("auto_run")
    project = project_store.load(project_id)
    module = str(project.get("module_type") or "")
    # 字幕开关是项目自己的设置（第一步里独立勾选、随项目保存）；payload 里的
    # subtitle 只是界面上"此刻这一下"的显式值，没带就按项目设置走。
    subtitle = bool(payload.get("subtitle", project.get("auto_subtitle", True)))
    if module == "ecommerce":
        raw_index = payload.get("grid_index")
        grid_index = int(raw_index) if str(raw_index if raw_index is not None else "").strip().isdigit() else None
        return submit(
            project_id, "ecommerce_auto",
            ecommerce_auto_pipeline_work(project_id, subtitle=subtitle, grid_index=grid_index),
        )
    if module not in {"interactive_avatar", "narrative_comic", "music_mv"}:
        raise fail(400, "一键全自动仅支持互动数字人、漫剧、音乐MV与电商带货项目")
    return submit(project_id, "auto_pipeline", auto_pipeline_work(project_id, subtitle=subtitle))


@app.post("/api/projects/{project_id}/storyboards")
def generate_storyboards(project_id: str, payload: dict[str, Any] = Body(default={})) -> dict[str, Any]:
    group_index = payload.get("group_index")
    force = bool(payload.get("force", False))
    tag = f"storyboards:{group_index}" if group_index else "storyboards:all"
    # 「生成全部四宫格」默认跳过用户导入的组；要连它们一起重生，前端会带 force=true
    # （单组「重新生成本组」永远只覆盖那一组，前端会先二次确认）。
    skip_imported = bool(group_index is None and not force)
    return submit(
        project_id, "storyboards",
        storyboard_work(project_id, int(group_index) if group_index else None,
                        skip_imported=skip_imported),
        tag,
    )


@app.post("/api/projects/{project_id}/refresh-static-prompts")
def refresh_static_prompts(project_id: str, payload: dict[str, Any] = Body(default={})) -> dict[str, Any]:
    raw_indices = payload.get("shot_indices") or []
    shot_indices = [int(value) for value in raw_indices] if isinstance(raw_indices, list) else []
    project = project_store.load(project_id)
    if project.get("module_type") == "narrative_comic":
        tag = "narrative_rewrite:all"
        selected = set(shot_indices)
        if selected:
            matching = [
                group for group in project.get("storyboard_groups") or []
                if selected.issubset({int(value) for value in group.get("shot_indices") or []})
            ]
            if len(matching) == 1:
                tag = f'narrative_rewrite:{int(matching[0]["index"])}'
        return submit(
            project_id, "narrative_rewrite",
            refresh_static_prompts_work(project_id, shot_indices), tag,
        )
    return submit(project_id, "refresh_static_prompts", refresh_static_prompts_work(project_id, shot_indices))


@app.post("/api/projects/{project_id}/shots/{shot_index}/refresh-image")
def refresh_image(project_id: str, shot_index: int) -> dict[str, Any]:
    return submit(project_id, "refresh_image", refresh_image_work(project_id, shot_index))


@app.post("/api/projects/{project_id}/shots/{shot_index}/remove-person")
def remove_person(project_id: str, shot_index: int) -> dict[str, Any]:
    """旁白漫剧专用：把这一格重画成纯场景（去掉主角），并解除本镜的主角绑定。

    和「重做这一格」一样走 refresh_image 这个 kind —— 它本来就是"可并发、不占显卡门"
    的那一类，所以连着点几个镜头会一起跑，互不排队。
    """
    return submit(project_id, "refresh_image", remove_person_work(project_id, shot_index))


@app.post("/api/projects/{project_id}/optimize")
def optimize(project_id: str, payload: dict[str, Any] = Body(default={})) -> dict[str, Any]:
    shot_index = payload.get("shot_index")
    raw_indices = payload.get("shot_indices") or []
    shot_indices = [int(value) for value in raw_indices] if isinstance(raw_indices, list) else []
    return submit(
        project_id,
        "optimize",
        optimize_work(
            project_id,
            int(shot_index) if shot_index is not None else None,
            shot_indices=shot_indices,
        ),
    )


@app.post("/api/projects/{project_id}/prepare-video-prompts")
def prepare_video_prompts(project_id: str, payload: dict[str, Any] = Body(default={})) -> dict[str, Any]:
    raw_indices = payload.get("shot_indices") or []
    shot_indices = [int(value) for value in raw_indices] if isinstance(raw_indices, list) else []
    return submit(
        project_id,
        "prepare_video_prompts",
        prepare_video_prompts_work(
            project_id,
            bool(payload.get("force", False)),
            shot_indices,
            bool(payload.get("include_official", True)),
        ),
    )


@app.post("/api/projects/{project_id}/generate")
def generate_videos(project_id: str, payload: dict[str, Any] = Body(default={})) -> dict[str, Any]:
    require_full_generation("video_generation")
    shot_index = payload.get("shot_index")
    raw_indices = payload.get("shot_indices") or []
    shot_indices = [int(value) for value in raw_indices] if isinstance(raw_indices, list) else []
    return submit(
        project_id,
        "video",
        video_work(
            project_id,
            int(shot_index) if shot_index else None,
            shot_indices,
            bool(payload.get("concat_after", True)),
        ),
    )


@app.post("/api/projects/{project_id}/basic/video/{mode}/slot/{vslot}/optimize")
def optimize_basic_video(project_id: str, mode: str, vslot: int) -> dict[str, Any]:
    if vslot < 1 or vslot > 3:
        raise fail(400, "基础视频模块位置无效")
    project = project_store.load(project_id)
    if project.get("module_type") != "basic_video":
        raise fail(400, "当前项目不是基础视频")
    _video_slot_or_fail(project, mode, vslot)
    tag = f"basic_video:{mode}:{vslot}"
    return submit(project_id, "basic_video_optimize", basic_video_optimize_work(project_id, mode, vslot), tag)


@app.post("/api/projects/{project_id}/basic/video/{mode}/slot/{vslot}/generate")
def generate_basic_video(project_id: str, mode: str, vslot: int) -> dict[str, Any]:
    if vslot < 1 or vslot > 3:
        raise fail(400, "基础视频模块位置无效")
    project = project_store.load(project_id)
    if project.get("module_type") != "basic_video":
        raise fail(400, "当前项目不是基础视频")
    _video_slot_or_fail(project, mode, vslot)
    # 免费版：批量多模块生视频每天 3 条（额度和一键同款一样由授权服务器扣减）。
    # 必须放在 submit 之前 —— 任务排队了再报错，用户会以为"点了没反应"。
    _consume_free_quota("basic_video")
    tag = f"basic_video:{mode}:{vslot}"
    return submit(project_id, "basic_video_slot", basic_video_work(project_id, mode, vslot), tag)


@app.post("/api/projects/{project_id}/basic/image/generate")
def generate_basic_image(project_id: str) -> dict[str, Any]:
    return submit(project_id, "basic_image", basic_image_work(project_id))


@app.post("/api/projects/{project_id}/concat")
def concat(project_id: str) -> dict[str, Any]:
    return submit(project_id, "concat", concat_work(project_id))


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> dict[str, Any]:
    try:
        return job_manager.get(job_id)
    except KeyError as exc:
        raise fail(404, "任务不存在") from exc


@app.get("/api/job-queue")
def job_queue() -> list[dict[str, Any]]:
    """全软件正在排队 / 运行的任务。

    独立工作区（长篇剧情 / 超清重塑）是整页接管的，看不到主框架那个"生成队列"，
    所以它们用这个接口把同一份队列展示出来 —— 队列只有一条，不是各模块各一份。
    """
    jobs = job_manager.active()
    for job in jobs:
        if not job.get("name") and job.get("project_id"):
            try:
                job["name"] = str(project_store.load(job["project_id"]).get("name") or "")
            except (KeyError, ValueError, FileNotFoundError):
                pass
    return jobs


@app.get("/api/render-progress")
def get_render_progress() -> dict[str, Any]:
    return render_progress.snapshot()


@app.on_event("startup")
def _start_render_progress() -> None:
    render_progress.start()


@app.on_event("startup")
def _license_security_startup() -> None:
    """Send a non-blocking release watermark; failure never affects the app."""
    license_manager.report_security_startup(APP_VERSION)


@app.post("/api/jobs/{job_id}/stop")
def stop_job(job_id: str) -> dict[str, Any]:
    try:
        return job_manager.stop(job_id)
    except KeyError as exc:
        # 占位任务（长篇剧情 / 超清重塑在各自页面里跑，只是往队列里放一条"占显卡"标记）
        # 停不了。直接抛原始 KeyError 会把这串内部 id 甩给用户（界面上出现过
        # 'upscale_video:upscale' 这种红字），换成一句人话。
        token = str(exc).strip("'")
        if token.startswith("upscale_video:"):
            raise fail(400, "超清重塑的任务要回到「超清重塑」页面里停止（这里的取消对它无效）") from exc
        if token.startswith("longstory_video:"):
            raise fail(400, "长篇剧情的任务要回到「长篇剧情」页面里停止") from exc
        if token.startswith("tts_video:"):
            from .tts_service import manager as tts_manager
            active = [
                item for item in tts_manager.list_jobs(200)
                if item.get("status") in {"queued", "running"}
            ]
            for item in active:
                tts_manager.cancel(str(item["id"]))
            job_manager.release_video_slot(job_id)
            return {"count": len(active), "message": "智能配音任务已停止"}
        raise fail(404, str(exc)) from exc


@app.get("/api/projects/{project_id}/media/{relative:path}")
def get_media(project_id: str, relative: str) -> FileResponse:
    path = project_store.media_path(project_id, relative)
    if not path.exists() or not path.is_file():
        raise fail(404, "媒体文件不存在")
    return FileResponse(
        path,
        filename=path.name if relative.startswith("final/") else None,
        headers={"Cache-Control": "no-store, max-age=0, must-revalidate"},
    )


@app.get("/api/projects/{project_id}/export")
def export_project(project_id: str) -> FileResponse:
    project = project_store.load(project_id)
    export_dir = ROOT / "data" / "exports"
    destination = export_dir / f'{safe_name(project["name"], "project")}.szrproj'
    project_store.export_archive(project_id, destination)
    return FileResponse(destination, filename=destination.name, media_type="application/zip")


@app.post("/api/projects/import")
async def import_project(file: UploadFile = File(...)) -> dict[str, Any]:
    with tempfile.NamedTemporaryFile(suffix=".szrproj", delete=False) as handle:
        temp_path = Path(handle.name)
        while chunk := await file.read(1024 * 1024):
            handle.write(chunk)
    try:
        project = project_store.import_archive(temp_path)
        return public_project(project)
    finally:
        temp_path.unlink(missing_ok=True)


from .same_style import router as same_style_router

app.include_router(same_style_router)

from .tts_service import router as tts_router

app.include_router(tts_router)

from .subtitle_service import router as subtitle_router

app.include_router(subtitle_router)

from .publish_service import router as publish_router

app.include_router(publish_router)

from .publish_auto import router as publish_auto_router

app.include_router(publish_auto_router)

from .upscale_rebuild import router as upscale_router

app.include_router(upscale_router)

from .video_replicate import router as video_replicate_router

app.include_router(video_replicate_router)

from .media_manager import router as media_manager_router

app.include_router(media_manager_router)

from . import longstory as longstory_module
from .longstory import router as longstory_router

app.include_router(longstory_router)

# 小数助手只添加独立 API，不修改任何旧模块的生成流程。
from .xiaoshu_assistant import router as xiaoshu_router

app.include_router(xiaoshu_router)

from . import infinite_canvas as infinite_canvas_module
app.include_router(infinite_canvas_module.router)
from .auto_assets import router as auto_assets_router
app.include_router(auto_assets_router)

# 项目迁出/迁回也是 API，必须在根路径静态文件挂载之前注册；
# 否则 StaticFiles 会先截获 POST /api/user-projects/* 并返回 405。
from .user_projects import router as user_projects_router
app.include_router(user_projects_router)

@app.on_event("startup")
def _canvas_startup_reset() -> None:
    infinite_canvas_module.reset_interrupted()


@app.on_event("startup")
def _longstory_startup_reset() -> None:
    """长篇剧情：软件真正起来之后，把上次没跑完的生成/拆段收成"被中断"。

    放在 startup 而不是模块 import 里，是因为"又开了一个进程、抢端口失败"时
    也会 import 本模块；那种情况下不能去改磁盘上的项目状态（会把正在跑的
    任务写成"已中断"，用户就看不到队列里的任务了）。
    """
    try:
        longstory_module.reset_interrupted_projects_on_startup()
    except Exception:  # noqa: BLE001 - 收尾失败不影响启动
        pass


FRONTEND_DIST = ROOT / "frontend" / "dist"
if FRONTEND_DIST.exists():
    app.mount("/", StaticFiles(directory=FRONTEND_DIST, html=True), name="frontend")
else:
    @app.get("/")
    def frontend_missing() -> dict[str, str]:
        return {"message": "前端尚未构建，请先在 frontend 目录运行 pnpm build"}


if __name__ == "__main__":
    uvicorn.run("backend.main:app", host="127.0.0.1", port=8765, reload=False)
