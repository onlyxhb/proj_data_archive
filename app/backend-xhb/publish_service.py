"""半自动一键发布：生成发布文案 + 复制 + 打开上传页 + 发布记录。

刻意只做半自动（不碰账号密码 / Cookie / 自动登录 / 模拟点击）：
平台风控为零风险，也不违反平台条款。所有平台地址都放在配置文件里，
平台改版时改一行就行（resources/publish/platforms.json，缺省用下面的内置表）。
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Body, File, HTTPException, UploadFile
from fastapi.responses import FileResponse

from .config import DATA_DIR, ROOT


PUBLISH_DIR = DATA_DIR / "publish"
ACCOUNTS_PATH = PUBLISH_DIR / "accounts.json"
RECORDS_PATH = PUBLISH_DIR / "records.json"
PLATFORM_PATH = ROOT / "resources" / "publish" / "platforms.json"
# 用户自己在「一键发布」里导入的视频，落在 data/publish/materials/。
MATERIAL_DIR = PUBLISH_DIR / "materials"
MATERIALS_PATH = PUBLISH_DIR / "materials.json"
MATERIAL_SUFFIX = {".mp4", ".mov", ".mkv", ".webm", ".m4v", ".avi", ".flv",
                   ".wmv", ".ts", ".mpg", ".mpeg", ".3gp"}
MATERIAL_MAX_BYTES = 4096 * 1024 * 1024
# 一键发布用的封面图（横版 16:9 / 竖版 9:16），只服务自动填表，不进素材列表。
COVER_DIR = PUBLISH_DIR / "covers"
COVER_SUFFIX = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
COVER_MAX_BYTES = 64 * 1024 * 1024

# 各平台要的封面比例不一样（B站 4:3+16:9、抖音 3:4+4:3、视频号/小红书/TikTok 3:4……），
# 所以软件按需要把用户选的那张封面居中裁出对应比例再传，用户不用自己准备一堆尺寸。
VARIANT_DIR = COVER_DIR / "variants"
RATIO_SIZES = {"16:9": (16, 9), "4:3": (4, 3), "1:1": (1, 1), "3:4": (3, 4), "9:16": (9, 16)}
VARIANT_SHORT_SIDE = 1080

# 各平台要的封面比例不一样，AI 生图也按这个比例画（标题是按该比例排版的，不会被裁掉）。
COVER_ASPECTS = {
    "16:9": ("横版", "横版 16:9"),
    "4:3": ("横版", "横版 4:3"),
    "3:4": ("竖版", "竖版 3:4"),
    "9:16": ("竖版", "竖版 9:16"),
}


def requested_cover_ratio(payload: dict[str, Any]) -> str:
    """前端点名要哪张封面（16:9 / 4:3 / 3:4 / 9:16），兼容老版的横版 / 竖版写法。"""
    ratio = str(payload.get("ratio") or "").strip()
    if ratio in COVER_ASPECTS:
        return ratio
    kind = str(payload.get("kind") or "").strip().lower()
    if kind in {"portrait", "竖版"}:
        return "9:16"
    if kind in {"landscape", "横版"}:
        return "16:9"
    raise HTTPException(status_code=400, detail="封面比例不对（支持 16:9 / 4:3 / 3:4 / 9:16）")


def cover_variant(source: str, ratio: str) -> str:
    """把 source 按 ratio 居中裁一张（短边不足 1080 就放大到 1080），落盘并返回路径。

    已经是对应比例就原样返回源文件（不改用户选的图）。裁切规则就是各平台自己的默认做法：
    保持中心、切掉多出来的两边，所以封面上的文字尽量放中间最安全。
    """
    from PIL import Image  # noqa: PLC0415  只有用到封面时才需要

    path = Path(str(source or ""))
    if not path.is_file():
        return ""
    size = RATIO_SIZES.get(str(ratio))
    if not size:
        return str(path)
    with Image.open(path) as raw:
        image = raw.convert("RGB")
        width, height = image.size
        if width <= 0 or height <= 0:
            return str(path)
        want = size[0] / size[1]
        have = width / height
        if abs(want - have) < 0.02:
            return str(path)
        if have > want:  # 太宽：切左右
            box_w = int(round(height * want))
            left = max(0, (width - box_w) // 2)
            image = image.crop((left, 0, left + box_w, height))
        else:  # 太高：切上下
            box_h = int(round(width / want))
            top = max(0, (height - box_h) // 2)
            image = image.crop((0, top, width, top + box_h))
        short_side = min(image.size)
        if short_side < VARIANT_SHORT_SIDE:
            scale = VARIANT_SHORT_SIDE / short_side
            image = image.resize((max(1, int(image.width * scale)), max(1, int(image.height * scale))),
                                 Image.LANCZOS)
        VARIANT_DIR.mkdir(parents=True, exist_ok=True)
        target = VARIANT_DIR / f"{path.stem}-{size[0]}x{size[1]}.jpg"
        image.save(target, "JPEG", quality=92)
    return str(target)


def cover_fit(source: str, ratio: str) -> str:
    """把封面塞进目标比例，但**绝不裁掉画面**：比例已经对就原样返回；
    不对就补边（背景用模糊放大的同图，四周不留黑条，像视频封面常见的那种做法）。

    为什么不用裁：实测抖音竖封面收到横版图后居中裁成 3:4，画面里的标题被切掉一半，
    平台自己都提示"文字展示不全"。宁可补边，也不切用户写好的字。
    """
    from PIL import Image, ImageFilter, ImageOps  # noqa: PLC0415

    path = Path(str(source or ""))
    size = RATIO_SIZES.get(str(ratio))
    if not path.is_file() or not size:
        return str(path) if path.is_file() else ""
    # size 是比例单位，不是像素；用整数倍保证最终宽高比精确。
    unit = (VARIANT_SHORT_SIDE + min(size) - 1) // min(size)
    target_w, target_h = size[0] * unit, size[1] * unit
    try:
        with Image.open(path) as raw:
            image = ImageOps.exif_transpose(raw).convert("RGB")
            if (image.width * size[1] == image.height * size[0]
                    and min(image.size) >= VARIANT_SHORT_SIDE
                    and raw.getexif().get(274, 1) == 1):
                return str(path)
            # 背景：铺满整块（会裁一点，但那只是背景），再模糊 + 压暗
            board = ImageOps.fit(image, (target_w, target_h), method=Image.Resampling.LANCZOS)
            board = board.filter(ImageFilter.GaussianBlur(28))
            board = Image.blend(board, Image.new("RGB", board.size, (0, 0, 0)), 0.35)
            # 前景：整张原图等比缩放进目标框（一个字都不切）
            scale = min(target_w / image.width, target_h / image.height)
            front = image.resize((max(1, int(image.width * scale)), max(1, int(image.height * scale))),
                                 Image.LANCZOS)
            board.paste(front, ((target_w - front.width) // 2, (target_h - front.height) // 2))
        VARIANT_DIR.mkdir(parents=True, exist_ok=True)
        target = VARIANT_DIR / f"{path.stem}-fit{target_w}x{target_h}.jpg"
        board.save(target, "JPEG", quality=92)
        return str(target)
    except Exception:  # noqa: BLE001  出图失败就用原文件，别把这一步搞成硬失败
        return str(path)


def cover_upload_file(source: str) -> str:
    """交到平台手上之前，先把封面统一成**真正的** jpg（或本来就是 png 的保持 png）。

    为什么要单独做这一步：界面上允许用户选 webp / bmp 当封面，AI 存下来的图也可能是个
    后缀写错的文件（.jpg 里其实是 webp 数据）。我们这边看着没事，抖音那头会直接弹
    "不支持的图片格式，只支持jpg, png, jpeg"，封面就白传了 —— 用户看到的就是"填不上去"。
    这里按**真实编码**判断，需要就转一张 JPEG（尺寸、裁切都不动）。
    """
    from PIL import Image  # noqa: PLC0415  只有用到封面时才需要

    path = Path(str(source or ""))
    if not path.is_file():
        return ""
    try:
        with Image.open(path) as raw:
            fmt = str(raw.format or "").upper()
            suffix = path.suffix.lower()
            # 真 JPEG（.jpg/.jpeg）和真 PNG（.png）原样用，其余一律转码。
            if fmt == "JPEG" and suffix in {".jpg", ".jpeg"}:
                return str(path)
            if fmt == "PNG" and suffix == ".png":
                return str(path)
            VARIANT_DIR.mkdir(parents=True, exist_ok=True)
            target = VARIANT_DIR / f"{path.stem}-upload.jpg"
            raw.convert("RGB").save(target, "JPEG", quality=92)
        return str(target)
    except Exception:  # noqa: BLE001  转码失败就用原文件，别把这一步搞成硬失败
        return str(path)


DEFAULT_PLATFORMS: list[dict[str, Any]] = [
    {"id": "bilibili", "name": "B站", "kind": "video", "title_max": 80, "desc_max": 2000,
     "upload": "https://member.bilibili.com/platform/upload/video/frame",
     "tags": ["数码", "好物分享", "开箱"], "tag_max": 10},
    {"id": "douyin", "name": "抖音", "kind": "video", "title_max": 30, "desc_max": 1000,
     "upload": "https://creator.douyin.com/creator-micro/content/upload",
     "tags": ["好物推荐", "数码", "生活好物"], "tag_max": 8},
    # 视频号的"短标题"实测上限 16 字（22 会被平台标红"标题超过16字限制"）。
    {"id": "wechat_channels", "name": "视频号", "kind": "video", "title_max": 16, "desc_max": 1000,
     "upload": "https://channels.weixin.qq.com/platform/post/create",
     # 2026-09-28：视频号能挂 10 个话题（原来保守写 8），跟 B站/小红书 对齐。
     "tags": ["好物", "数码"], "tag_max": 10},
    {"id": "xiaohongshu", "name": "小红书", "kind": "video", "title_max": 20, "desc_max": 1000,
     "upload": "https://creator.xiaohongshu.com/publish/publish?source=official",
     "tags": ["好物分享", "数码好物", "种草"], "tag_max": 12},
    {"id": "kuaishou", "name": "快手", "kind": "video", "title_max": 30, "desc_max": 1000,
     "upload": "https://cp.kuaishou.com/article/publish/video",
     "tags": ["好物推荐", "数码"], "tag_max": 8},
    # 百家号的"作品描述"实测上限 50 字（填 245 字时平台角标直接标红 245/50）。
    {"id": "baijiahao", "name": "百家号", "kind": "video", "title_max": 40, "desc_max": 50,
     "upload": "https://baijiahao.baidu.com/builder/rc/edit?type=videoV2",
     # 2026-09-29 更正：百家号的"作品描述"只有 50 字，**而且平台把话题也算进这 50 字**。
     # 上一轮按用户要求提到 10 个，实测 10 个话题（约 55 字）会把 50 字全占完 ——
     # 用户看到的就是"简介根本填不上，只剩一行字"。50 字里 5 个话题约占 21~32 字，
     # 正文还能留 18~29 字，所以定 5，多了会被 publish_auto 的字数保护砍掉。
     "tags": ["数码", "好物"], "tag_max": 5},
    {"id": "tiktok", "name": "TikTok", "kind": "video", "title_max": 100, "desc_max": 2200,
     "upload": "https://www.tiktok.com/tiktokstudio/upload",
     "tags": ["gadgets", "unboxing", "tech"], "tag_max": 8},
    {"id": "youtube", "name": "YouTube", "kind": "video", "title_max": 100, "desc_max": 5000,
     "upload": "https://studio.youtube.com/", "tags": ["gadgets", "review", "tech"], "tag_max": 15},
]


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


def platforms() -> list[dict[str, Any]]:
    saved = _read_json(PLATFORM_PATH, None)
    if isinstance(saved, list) and saved:
        merged: list[dict[str, Any]] = []
        for item in saved:
            if isinstance(item, dict) and item.get("id"):
                merged.append(item)
        if merged:
            return merged
    return DEFAULT_PLATFORMS


def _platform(platform_id: str) -> dict[str, Any]:
    for item in platforms():
        if item.get("id") == platform_id:
            return item
    raise HTTPException(status_code=404, detail="平台不存在")


def _split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[。！？!?；;])", str(text or ""))
    return [part.strip() for part in parts if part.strip()]


def extract_keywords(script: str, limit: int = 4) -> list[str]:
    """用 jieba 抽关键词（包里已装）。抽不出来就不给关键词，宁缺毋滥。"""
    text = str(script or "").strip()
    if not text:
        return []
    try:
        import jieba.analyse  # noqa: PLC0415 - 只在用到时才加载词典

        words = jieba.analyse.extract_tags(text, topK=limit * 2)
    except Exception:  # noqa: BLE001 - 关键词只是锦上添花，失败不能影响文案
        return []
    picked: list[str] = []
    for word in words:
        clean = str(word).strip()
        if 2 <= len(clean) <= 6 and clean not in picked and not clean.isdigit():
            picked.append(clean)
        if len(picked) >= limit:
            break
    return picked


def build_copy(script: str, name: str, platform_ids: list[str], extra_tags: list[str] | None = None) -> dict[str, Any]:
    """本地规则生成文案：标题取第一句、简介用全文、话题=平台词池+文案关键词。离线、零成本。"""
    script = str(script or "").strip()
    sentences = _split_sentences(script)
    headline = re.sub(r"[。！？!?；;，,、\s]+$", "", sentences[0]) if sentences else (name or "短视频")
    keywords = extract_keywords(script)
    result: list[dict[str, Any]] = []
    for platform_id in platform_ids:
        # 平台可能已经下线（比如微博被移除），而项目存档里还留着它的勾选 ——
        # 以前这里会抛 404 "平台不存在"，把整条"AI 写文案"请求打死
        # （用户看到的就是：RH 里生成成功了、这边一直 404 / 没有文案）。
        # 现在直接跳过不认识的平台，别让一条过期勾选拖垮整次生成。
        try:
            item = _platform(platform_id)
        except HTTPException:
            continue
        title_max = int(item.get("title_max") or 30)
        title = headline[:title_max]
        tags: list[str] = []
        for tag in list(item.get("tags") or []) + list(extra_tags or []) + keywords:
            clean = str(tag).strip().lstrip("#")
            if clean and clean not in tags:
                tags.append(clean)
        # 本地规则生成的话题数也跟着平台的 tag_max 走（以前写死 6）：
        # B站 / 视频号 / 小红书 / 百家号 现在都能到 10，别再白白截掉一半。
        tags = tags[: max(1, int(item.get("tag_max") or 6))]
        description = script
        if tags:
            description = (description + "\n\n" + " ".join(f"#{tag}" for tag in tags)).strip()
        description = description[: int(item.get("desc_max") or 2000)]
        result.append({
            "platform_id": platform_id,
            "platform": item.get("name") or platform_id,
            "title": title,
            "description": description,
            "tags": tags,
            "title_max": title_max,
            "desc_max": int(item.get("desc_max") or 2000),
        })
    return {"copy": result, "keywords": keywords}


router = APIRouter(prefix="/api/publish", tags=["publish"])


@router.get("/status")
def publish_status() -> dict[str, Any]:
    return {
        "platforms": platforms(),
        "accounts": _read_json(ACCOUNTS_PATH, {}),
        "records": _read_json(RECORDS_PATH, [])[:100],
        "config_path": str(PLATFORM_PATH),
    }


def _subtitled_version(project_id: str) -> Path | None:
    """这个项目烧好的字幕成片（没有就返回 None）。

    注意：字幕任务是按**任务 id** 落目录的（data/subtitles/<任务id>/），不是项目 id，
    所以要读每个任务目录里的 job.json，用里面的 project_id 才能对上号；
    只认 status=complete 的那一版，取最新的。
    """
    if not project_id:
        return None
    best: tuple[float, Path] | None = None
    for directory in (DATA_DIR / "subtitles").glob("*/"):
        meta = directory / "job.json"
        video = directory / "final_subtitled.mp4"
        if not meta.is_file() or not video.is_file():
            continue
        try:
            data = json.loads(meta.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if str(data.get("project_id") or "") != project_id:
            continue
        if str(data.get("status") or "") != "complete":
            continue
        stamp = video.stat().st_mtime
        if best is None or stamp > best[0]:
            best = (stamp, video)
    return best[1] if best else None


@router.get("/videos")
def publish_videos() -> dict[str, Any]:
    from .subtitle_service import list_videos  # 复用同一套成片扫描，避免两处逻辑

    def _stamp(row: dict[str, Any]) -> float:
        try:
            return Path(str(row.get("video_path") or "")).stat().st_mtime
        except OSError:
            return 0.0

    def _dedupe(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """同一部片子最多留两条：原始成片 + 最新一版烧过字幕的。

        字幕模块把每一次烧字幕的产物都算一条候选；任务记录被历史裁剪掉之后产物目录还在，
        于是同一个片子能列出好几条，下拉里看着像"一堆重复项目"（用户反馈过）。
        按片名归组，保留原来的顺序。
        """
        keep: dict[str, dict[str, Any]] = {}
        burned: dict[str, tuple[float, dict[str, Any]]] = {}
        for row in rows:
            name = str(row.get("name") or "").strip()
            if not name:
                continue
            if row.get("subtitled"):
                current = burned.get(name)
                if current is None or _stamp(row) > current[0]:
                    burned[name] = (_stamp(row), row)
            else:
                current = keep.get(name)
                if current is None or _stamp(row) > _stamp(current):
                    keep[name] = row
        chosen = set(id(item) for item in keep.values()) | {id(item) for _, item in burned.values()}
        return [row for row in rows if id(row) in chosen]

    videos: list[dict[str, Any]] = []
    for item in list_videos():
        # 有"烧好字幕"的版本就用它：用户是在「AI 上字幕」里点进来发布这条的，
        # 以前这里一直拿项目里的原始成片，结果发出去的是没字幕的版本（用户实测踩到）。
        # 只有字幕版比原片新的时候才认，避免"改了原片但字幕是旧的"。
        burned = _subtitled_version(str(item.get("project_id") or ""))
        source = Path(str(item.get("video_path") or ""))
        if burned and (not source.is_file() or burned.stat().st_mtime >= source.stat().st_mtime):
            videos.append({**item, "video_path": str(burned), "subtitled": True,
                           "name": f"{item.get('name') or ''}（已加字幕）".strip()})
        else:
            videos.append({**item, "subtitled": False})
    # return 必须放在 for 外面：以前缩进在循环里，导致
    # ① 片子列表为空时函数返回 None → FastAPI 500（ResponseValidationError）；
    # ② 有片子时只返回第一条，下拉里看不到别的成片。
    return {"videos": _dedupe(videos), "materials": materials()}


@router.post("/subtitles/cleanup")
def cleanup_subtitle_history() -> dict[str, Any]:
    """清掉"任务记录已经不在列表里"的字幕产物目录。

    只删 data/subtitles/<任务id>/ 里那些已经没有对应任务记录的目录；
    各模块的项目、成片和原片一律不动，uploads 也不动。
    """
    from .subtitle_service import cleanup_orphan_dirs

    return cleanup_orphan_dirs()


def materials() -> list[dict[str, Any]]:
    """用户自己导入的素材（只记路径，文件本身也留在 materials 目录里）。"""
    items = []
    for entry in _read_json(MATERIALS_PATH, []):
        if not isinstance(entry, dict):
            continue
        path = Path(str(entry.get("path") or ""))
        if not path.is_file():
            continue
        items.append({
            "id": str(entry.get("id") or path.stem),
            "name": str(entry.get("name") or path.stem),
            "path": str(path),
            "kind": str(entry.get("kind") or "video"),
            "created_at": str(entry.get("created_at") or ""),
        })
    return items


@router.post("/materials")
async def publish_material_upload(file: UploadFile = File(...)) -> dict[str, Any]:
    """导入自己的视频：之后可以生成发布文案、复制路径、丢进上传页。"""
    original = Path(file.filename or "material")
    suffix = original.suffix.lower()
    if suffix not in MATERIAL_SUFFIX:
        raise HTTPException(status_code=400, detail="只支持常见视频（mp4 / mov / mkv / webm 等），图片请走上方封面入口")
    MATERIAL_DIR.mkdir(parents=True, exist_ok=True)
    target = MATERIAL_DIR / f"{uuid.uuid4().hex[:10]}{suffix}"
    written = 0
    try:
        with target.open("wb") as handle:
            while chunk := await file.read(1024 * 1024):
                written += len(chunk)
                if written > MATERIAL_MAX_BYTES:
                    raise HTTPException(status_code=400, detail="文件太大（上限 4GB）")
                handle.write(chunk)
    except HTTPException:
        target.unlink(missing_ok=True)
        raise
    except OSError as exc:
        target.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=f"保存素材失败：{exc}") from exc
    if written <= 0:
        target.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="上传的文件是空的")

    entry = {
        "id": target.stem,
        "name": original.stem[:60] or target.stem,
        "path": str(target),
        "kind": "image" if suffix in {".jpg", ".jpeg", ".png", ".webp", ".bmp"} else "video",
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    records = [item for item in _read_json(MATERIALS_PATH, []) if isinstance(item, dict)]
    _write_json(MATERIALS_PATH, [entry] + records[:199])
    return {"material": entry, "materials": materials()}


@router.post("/materials/delete")
def publish_material_delete(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
    wanted = str(payload.get("id") or "").strip()
    keep: list[dict[str, Any]] = []
    removed = 0
    for entry in _read_json(MATERIALS_PATH, []):
        if not isinstance(entry, dict):
            continue
        if str(entry.get("id") or "") == wanted:
            removed += 1
            try:
                Path(str(entry.get("path") or "")).unlink(missing_ok=True)
            except OSError:
                pass
            continue
        keep.append(entry)
    _write_json(MATERIALS_PATH, keep)
    return {"ok": True, "removed": removed, "materials": materials()}


@router.post("/cover")
async def publish_cover_upload(file: UploadFile = File(...)) -> dict[str, Any]:
    """上传发布要用的封面图（横版 / 竖版各一张），返回本机绝对路径给自动填表用。"""
    original = Path(file.filename or "cover")
    suffix = original.suffix.lower()
    if suffix not in COVER_SUFFIX:
        raise HTTPException(status_code=400, detail="封面只支持 jpg / png / webp 图片")
    COVER_DIR.mkdir(parents=True, exist_ok=True)
    target = COVER_DIR / f"{uuid.uuid4().hex[:10]}{suffix}"
    written = 0
    try:
        with target.open("wb") as handle:
            while chunk := await file.read(1024 * 1024):
                written += len(chunk)
                if written > COVER_MAX_BYTES:
                    raise HTTPException(status_code=400, detail="封面图太大（上限 64MB）")
                handle.write(chunk)
    except HTTPException:
        target.unlink(missing_ok=True)
        raise
    except OSError as exc:
        target.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=f"保存封面失败：{exc}") from exc
    if written <= 0:
        target.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="上传的封面是空的")
    return {"path": str(target), "name": original.name[:80], "size": written}


# 封面预览：把 data/publish/covers 里已经选好的封面回给前端显示缩略图。
# 只放行封面目录里的文件，避免这个接口被拿来读别的路径。
@router.get("/cover/preview")
def publish_cover_preview(path: str) -> FileResponse:
    target = Path(str(path or "").strip())
    try:
        resolved = target.resolve()
        resolved.relative_to(COVER_DIR.resolve())
    except (OSError, ValueError):
        raise HTTPException(status_code=403, detail="只能预览本软件里的封面文件") from None
    if not resolved.is_file():
        raise HTTPException(status_code=404, detail="这张封面文件不在了，重新选一次")
    media = {".png": "image/png", ".webp": "image/webp", ".bmp": "image/bmp"}.get(
        resolved.suffix.lower(), "image/jpeg")
    return FileResponse(resolved, media_type=media, headers={"Cache-Control": "no-store"})


@router.get("/video/preview")
def publish_video_preview(path: str) -> FileResponse:
    """预览"这次到底要发哪一版视频"。

    用户实测踩过：从「AI 上字幕」点进一键发布，发出去的却是没加字幕的原片。
    光靠下拉里那行字看不出来，所以给一个能直接播放的预览，只放行本软件目录里的视频。
    """
    resolved = Path(str(path or "").strip()).resolve()
    allowed = False
    for root in (DATA_DIR / "projects", DATA_DIR / "subtitles", MATERIAL_DIR):
        try:
            resolved.relative_to(root.resolve())
            allowed = True
            break
        except (OSError, ValueError):
            continue
    if not allowed or resolved.suffix.lower() not in MATERIAL_SUFFIX:
        raise HTTPException(status_code=403, detail="只能预览本软件里的成片 / 素材")
    if not resolved.is_file():
        raise HTTPException(status_code=404, detail="这个视频文件不在了，重新选一条")
    return FileResponse(resolved, media_type="video/mp4", headers={"Cache-Control": "no-store"})


def _cover_subtitle(description: str) -> str:
    """副标题取正文第一句：去掉话题 / @ 之后截断，太长的话封面会很挤。"""
    body = re.sub(r"#[^\s#]+#?", " ", str(description or ""))
    body = re.sub(r"@\S+", " ", body)
    body = re.sub(r"\s+", " ", body).strip()
    # 取句号里最早出现的那个（不能按固定顺序找：先用"。"会把前面更早的"？"整句都带进来）。
    for index, char in enumerate(body):
        if char in "。！？!?…":
            body = body[:index]
            break
    return body[:38]


# AI 制作封面：让大模型按当前这份文案写一条画面描述，再用已经配好的生图接口画出来。
# 主标题 / 副标题由生图模型直接排进画面里（比后期压一条黑渐变再打字自然），所以提示词里
# 要求它把标题原样写出来、字号要工整醒目。
COVER_AI_SYSTEM = (
    "你是短视频封面设计师。根据用户给的主标题 / 副标题 / 正文 / 话题，写一条中文的生图提示词，"
    "只输出提示词本身，不要解释、不要引号、不要分点。要求："
    "1) 画面里必须把用户给的主标题原样写出来（一个字都不要改、不要加书名号），副标题也写出来；"
    "2) 主标题用粗体大字排进构图里（横版一般放画面中上或下方、竖版一般放上方或中间），"
    "字要大、工整清晰、有深色描边或投影或半透明色块衬底，保证在画面里看得清；"
    "副标题比主标题小一圈，排在主标题下面或旁边，形成明显的大小层级；"
    "3) 除了主标题和副标题，画面里不要再出现别的文字、字母、数字、水印、logo、界面元素；"
    "4) 主体和文字不要互相遮挡，一眼能看出这条视频讲什么，有视觉冲击力；"
    "5) 不要出现平台名、品牌名、真人明星姓名；"
    "6) 40~80 字，写清主体、场景、光线、色调、镜头感。"
)


_AI_COVER_CANCELS: set[str] = set()
_AI_COVER_LOCK = threading.Lock()
# AI 封面自己的上限：3 分钟。生图正常十几秒到一分钟就出来了；超过这个点还没出，
# 多半是 RunningHub 那边卡住 —— 宁可报错让用户重画，也别一直占着连接和后端线程。
AI_COVER_DEADLINE_SECONDS = 180
# 同一份文案的"提示词"复用：四张封面（16:9 / 4:3 / 3:4 / 9:16）其实是两份描述
# （横版、竖版）。以前每张都单独去问一次大模型 —— 实测一次 40~160 秒，四张就等于把
# 四次大模型请求排在 RunningHub 前面，用户看到的就是"一张跑完才轮到下一张"。
# 现在同文案 + 同方向只写一次，其余请求等这一份结果。
_AI_COVER_PROMPTS: dict[str, tuple[float, str]] = {}
_AI_COVER_PROMPT_EVENTS: dict[str, threading.Event] = {}
_AI_COVER_PROMPT_LOCK = threading.Lock()
AI_COVER_PROMPT_TTL = 600.0


def _ai_cover_prompt(key: str, build: Any) -> str:
    """按 key 复用提示词；同时到达的请求只放一个去写，其它等结果（单飞）。"""
    now = time.time()
    with _AI_COVER_PROMPT_LOCK:
        cached = _AI_COVER_PROMPTS.get(key)
        if cached and now - cached[0] < AI_COVER_PROMPT_TTL and cached[1]:
            return cached[1]
        event = _AI_COVER_PROMPT_EVENTS.get(key)
        owner = event is None
        if owner:
            event = threading.Event()
            _AI_COVER_PROMPT_EVENTS[key] = event
    assert event is not None
    if not owner:
        event.wait(240)
        with _AI_COVER_PROMPT_LOCK:
            cached = _AI_COVER_PROMPTS.get(key)
        if cached and cached[1]:
            return cached[1]
        return build()  # 写提示词的那个请求挂了：自己兜底写一份
    try:
        prompt = build()
    except Exception:
        with _AI_COVER_PROMPT_LOCK:
            _AI_COVER_PROMPT_EVENTS.pop(key, None)
        event.set()
        raise
    with _AI_COVER_PROMPT_LOCK:
        if len(_AI_COVER_PROMPTS) > 20:
            _AI_COVER_PROMPTS.clear()
        _AI_COVER_PROMPTS[key] = (time.time(), prompt)
        _AI_COVER_PROMPT_EVENTS.pop(key, None)
    event.set()
    return prompt


@router.post("/cover/ai")
def publish_cover_ai(payload: dict[str, Any] = Body(default={})) -> dict[str, Any]:
    """按当前文案画一张封面（横版 16:9 / 竖版 9:16），存进封面目录并返回路径。

    和手动上传封面共用同一套存储，所以自动填表那边不用改：拿到的还是 cover_landscape /
    cover_portrait 两条路径。

    这条请求会一直占着（生图要等 RunningHub 出图），所以：
    - 前端带 request_id 进来，点「取消」时后端能在下一轮轮询里立刻收工；
    - 自己也封了上限（AI_COVER_DEADLINE_SECONDS），不让它把浏览器连接和线程一直占住。
    """
    request_id = str(payload.get("request_id") or "").strip()
    if request_id:
        with _AI_COVER_LOCK:
            _AI_COVER_CANCELS.discard(request_id)

    def cancelled() -> bool:
        with _AI_COVER_LOCK:
            return request_id in _AI_COVER_CANCELS

    ratio = requested_cover_ratio(payload)
    shape_label, shape_text = COVER_ASPECTS[ratio]
    title = str(payload.get("title") or "").strip()
    description = str(payload.get("description") or "").strip()
    raw_tags = payload.get("tags") or []
    tags = [str(tag).strip().lstrip("#") for tag in raw_tags if str(tag).strip()] if isinstance(raw_tags, list) else []
    if not title and not description:
        raise HTTPException(status_code=400,
                            detail="先点「AI 写文案」（或自己把标题 / 正文填上），AI 才有东西可画")
    try:
        from .ai_service import ai_service  # noqa: PLC0415 - 避免模块级循环导入
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"AI 模块不可用：{exc}") from exc
    if not ai_service.configured():
        raise HTTPException(status_code=400, detail="还没配置大模型：先在设置里填好 API Key，再来生成封面")
    subtitle = _cover_subtitle(description)
    user = f"主标题（必须原样写进画面）：{title or '（没写，你按正文起一个短标题）'}\n"
    if subtitle:
        user += f"副标题（必须原样写进画面）：{subtitle}\n"
    user += f"正文：{(description or '（没写）')[:600]}"
    if tags:
        user += f"\n话题：{'、'.join(tags[:8])}"
    user += f"\n\n封面方向：{shape_text}。画面里的标题文字照抄，不要改字、不要漏字。"
    phase_started = time.time()
    # 同一份文案 + 同一个方向（横版 / 竖版）共用一条提示词：四张封面只写两次，
    # 不再各自去问一遍大模型（那一步实测 40~160 秒，是"看起来一个接一个"的根源）。
    prompt_key = "\n".join([shape_label, title, subtitle, description, "、".join(tags)])
    raw = _ai_cover_prompt(prompt_key, lambda: ai_service.chat(
        COVER_AI_SYSTEM, user, temperature=0.85, max_tokens=400))
    print(f"[AI封面] {ratio} 提示词就绪，用时 {time.time() - phase_started:.1f}s "
          f"req={request_id or '-'} t={time.strftime('%H:%M:%S')}", flush=True)
    prompt = str(raw or "").strip().strip('"').strip("「」").strip()
    if not prompt:
        raise HTTPException(status_code=400, detail="大模型这次没给出能用的画面描述，可以再点一次")
    COVER_DIR.mkdir(parents=True, exist_ok=True)
    target = COVER_DIR / f"ai-cover-{ratio.replace(':', 'x')}-{uuid.uuid4().hex[:10]}.jpg"
    try:
        image_started = time.time()
        # 按用户点名的那张比例直接画：标题是按这个比例排版的，各平台拿去就不会被裁掉。
        ai_service.generate_image(
            prompt, target, [], ratio,
            cancel_check=cancelled if request_id else None,
            deadline_seconds=AI_COVER_DEADLINE_SECONDS,
            concurrency_mode="cover",  # 封面单独一档并发（24），一次画多张不用排队
        )
        print(f"[AI封面] {ratio} 出图完成，生图段 {time.time() - image_started:.1f}s，"
              f"整条 {time.time() - phase_started:.1f}s t={time.strftime('%H:%M:%S')}", flush=True)
    except Exception as exc:  # noqa: BLE001
        target.unlink(missing_ok=True)
        if request_id and cancelled():
            raise HTTPException(status_code=400, detail="已取消生成封面") from exc
        raise HTTPException(status_code=400, detail=f"生图失败：{exc}") from exc
    finally:
        if request_id:
            with _AI_COVER_LOCK:
                _AI_COVER_CANCELS.discard(request_id)
    if not target.is_file():
        raise HTTPException(status_code=400, detail="生图接口没返回图片，可以再试一次")
    return {"path": str(target), "name": f"AI封面-{shape_label}{ratio}.jpg", "ratio": ratio,
            "size": target.stat().st_size, "prompt": prompt}


@router.post("/cover/ai/cancel")
def cancel_cover_ai(payload: dict[str, Any] = Body(default={})) -> dict[str, Any]:
    """取消正在生成的 AI 封面。

    前端点了「取消」不用等后端那条请求结束 —— 生成中的请求下一轮轮询（≤2 秒）就会退出，
    界面可以立刻恢复（之前没有这个入口，一张图卡住就整页点不动）。
    """
    request_id = str(payload.get("request_id") or "").strip()
    if request_id:
        with _AI_COVER_LOCK:
            _AI_COVER_CANCELS.add(request_id)
    return {"ok": True, "cancelled": bool(request_id)}


def _shape_copy(title: str, description: str, tags: list[str],
                platform_ids: list[str]) -> list[dict[str, Any]]:
    """把一份标题/正文/话题按各平台限制裁好（AI 写完统一走这里）。

    话题只放在 tags 字段里、不写进正文：自动填表时后端会按平台的 tag_style 再补一次，
    两边都写就会在正文里出现两份话题（以前就是这个毛病）。
    """
    result: list[dict[str, Any]] = []
    clean_title = re.sub(r"[。！？!?；;，,、\s]+$", "", str(title or "").strip())
    raw_body = str(description or "").strip()
    # 大模型偶尔把话题写进了正文，这里先剪掉结尾那串 #话题，避免和 tags 重复（重复话题会被
    # 平台当成正文，抖音还会直接弹"允许添加的标签已达上限"）。
    body = _strip_body_tags(raw_body)
    merged_tags: list[str] = []
    for tag in tags:
        clean = str(tag).strip().lstrip("#").strip()
        if not clean or len(clean) > 20:
            continue
        if clean.lower() in {item.lower() for item in merged_tags}:
            continue
        merged_tags.append(clean)
    for platform_id in platform_ids:
        # 过期/已下线的平台勾选直接跳过（微博下线后，老存档里的 weibo 会让整次生成 404）。
        try:
            item = _platform(platform_id)
        except HTTPException:
            continue
        title_max = int(item.get("title_max") or 30)
        desc_max = int(item.get("desc_max") or 2000)
        tag_max = int(item.get("tag_max") or 6)
        result.append({
            "platform_id": platform_id,
            "platform": item.get("name") or platform_id,
            "title": clean_title[:title_max],
            "description": body[:desc_max],
            "tags": merged_tags[:tag_max],
            "title_max": title_max,
            "desc_max": desc_max,
            "tag_max": tag_max,
        })
    return result


def _strip_body_tags(text: str) -> str:
    """剪掉正文结尾那串 #话题。

    大模型经常把话题抄在正文末尾，最后一个标签后面还可能留一个孤立的 #，所以从后往前
    一个标签一个标签地剪；剪完太短就退回原文，避免把正文弄空。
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
    return value if len(value) >= 4 else raw


# 「AI 写文案」可选的语言：选了以后标题 / 正文 / 话题整篇用这门语言写。
AI_COPY_LANGS: dict[str, str] = {
    "zh": "简体中文",
    "zh-tw": "繁体中文",
    "en": "英文（English）",
    "ja": "日文（日本語）",
    "ko": "韩文（한국어）",
    "es": "西班牙语（Español）",
    "pt": "葡萄牙语（Português）",
    "fr": "法语（Français）",
    "de": "德语（Deutsch）",
    "ru": "俄语（Русский）",
    "ar": "阿拉伯语（العربية）",
    "th": "泰语（ไทย）",
    "vi": "越南语（Tiếng Việt）",
}


@router.post("/copy/ai")
def publish_ai_copy(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
    """用大模型写一版标题 / 正文 / 话题（只生成一次，所有平台共用同一份），
    再按各平台字数上限裁剪。没配 API Key 就明确报错，让用户手写。"""
    script = str(payload.get("script") or "").strip()
    if not script:
        raise HTTPException(status_code=400, detail="这条成片还没有文案：先把文案粘到左边文本框，AI 才有东西可写")
    name = str(payload.get("name") or "").strip()
    lang = str(payload.get("language") or "zh").strip().lower()
    lang_name = AI_COPY_LANGS.get(lang, AI_COPY_LANGS["zh"])
    if lang in {"zh", "zh-tw", "ja", "ko"}:
        title_hint = "一个具体的标题，20 字左右"
        body_hint = "6~9 句、200~400 字的完整正文"
    else:
        title_hint = "一个具体的标题，6~10 个词、40 个字符以内"
        body_hint = "4~6 句、120~200 个词的完整正文"
    platform_ids = payload.get("platforms") or [item["id"] for item in platforms()]
    if not isinstance(platform_ids, list):
        raise HTTPException(status_code=400, detail="平台参数不对")
    extra_tags = [str(tag).strip().lstrip("#") for tag in (payload.get("tags") or []) if str(tag).strip()]
    try:
        from .ai_service import _extract_json, ai_service  # noqa: PLC0415 - 避免模块级循环导入
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"AI 模块不可用：{exc}") from exc
    if not ai_service.configured():
        raise HTTPException(status_code=400, detail="还没配置大模型：先在设置里填好 API Key，再来点 AI 写文案")
    system = (
        "你是短视频运营，把用户已经做好的视频包装成可以直接发布的文案。"
        f"标题、正文、话题全部用{lang_name}书写，不要混进别的语言（品牌名、专有名词可以保留原文）。"
        "只输出一个 JSON 对象，不要解释、不要 markdown 代码块。字段："
        f"title（{title_hint}）、"
        f"description（{body_hint}：第一句勾人，中间把卖点 / 看点讲清楚，"
        "最后一句引导评论或收藏；可以用 \\n 分成 2~3 段）、"
        # 2026-09-28 用户反馈：这四个平台（B站 / 视频号 / 小红书 / 百家号）能挂 10 个话题，
        # 而模型只写 6~8 个，剩下的要用户一条条手补。统一改成一口气给 10 个，
        # 各平台再按自己的 tag_max 截（少的平台不会因此超限）。
        "tags（10 个话题词，覆盖产品词、场景词、人群词、痛点词；"
        "不带 # 号、不要重复、不要写在 description 里）。"
        "description 里不要出现任何 #话题（话题统一放 tags 字段，平台会自动挂上去，重复写会失效）。"
        "不要编造视频里没有的信息，不要写夸张到像广告违反平台规则的词。"
    )
    user = f"视频名：{name or '（未命名）'}\n视频文案 / 口播内容：\n{script[:2000]}"
    if extra_tags:
        user += f"\n\n用户指定的额外话题词（必须包含）：{'、'.join(extra_tags)}"
    # 大模型偶尔会吐出解析不了的东西（多几句解释、被截断、纯文本）。
    # 以前一次不成直接 400 回去，用户看到的就是"点了没反应 / 红字 400"。
    # 现在自动重试两次（第二次把温度降下来，逼它老实输出 JSON）。
    raw = ""
    data: Any = None
    for attempt, temperature in enumerate((0.7, 0.3, 0.2)):
        raw = ai_service.chat(system, user, temperature=temperature, max_tokens=3200)
        data = _extract_json(raw)
        if isinstance(data, dict) and str(data.get("title") or "").strip():
            break
        print(f"[AI文案] 第 {attempt + 1} 次返回解析失败，重试…", flush=True)
    if not isinstance(data, dict) or not str(data.get("title") or "").strip():
        snippet = re.sub(r"\s+", " ", str(raw or ""))[:120]
        raise HTTPException(status_code=400,
                            detail=f"大模型这次没给出能用的结果（返回：{snippet}），可以再点一次，或直接手写")
    title = str(data.get("title") or "").strip()
    description = str(data.get("description") or "").strip()
    tag_value = data.get("tags") or []
    if isinstance(tag_value, str):
        tag_value = re.split(r"[、,，#\s]+", tag_value)
    tags: list[str] = []
    # 用户自己填的话题排前面：各平台有话题数上限，超了先保用户指定/必带的词。
    for tag in list(extra_tags) + list(tag_value):
        clean = str(tag).strip().lstrip("#")
        if clean and clean not in tags:
            tags.append(clean)
    if not title and not description:
        raise HTTPException(status_code=400, detail="大模型没给出可用文案，可以再点一次")
    return {
        "copy": _shape_copy(title, description, tags, [str(item) for item in platform_ids]),
        "title": title,
        "description": description,
        "tags": tags,
        "keywords": tags,
        "source": "ai",
    }


@router.post("/copy")
def publish_copy(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
    platform_ids = payload.get("platforms") or [item["id"] for item in platforms()]
    if not isinstance(platform_ids, list):
        raise HTTPException(status_code=400, detail="平台参数不对")
    return build_copy(str(payload.get("script") or ""), str(payload.get("name") or ""),
                      [str(item) for item in platform_ids], payload.get("tags") or [])


@router.post("/accounts")
def publish_accounts(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
    accounts = payload.get("accounts")
    if not isinstance(accounts, dict):
        raise HTTPException(status_code=400, detail="账号备注格式不对")
    clean = {str(key): [str(value) for value in (values or []) if str(value).strip()]
             for key, values in accounts.items()}
    _write_json(ACCOUNTS_PATH, clean)
    return clean


@router.post("/records")
def publish_record_create(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
    platform_id = str(payload.get("platform") or "")
    item = _platform(platform_id)
    raw_platforms = payload.get("platforms")
    platform_ids = [str(value) for value in raw_platforms] if isinstance(raw_platforms, list) else []
    if platform_id and platform_id not in platform_ids:
        platform_ids.insert(0, platform_id)
    records = _read_json(RECORDS_PATH, [])
    record = {
        "id": uuid.uuid4().hex[:10],
        "platform": platform_id,
        "platform_name": item.get("name") or platform_id,
        # 本地发布记录：这次发到了哪些平台（id + 中文名），方便列表里直接看。
        "platforms": platform_ids,
        "platform_names": [(_platform(pid).get("name") or pid) for pid in platform_ids],
        "group": str(payload.get("group") or "")[:60],
        "project": str(payload.get("project") or "")[:120],
        "title": str(payload.get("title") or "")[:120],
        "project_id": str(payload.get("project_id") or ""),
        "video": str(payload.get("video") or ""),
        "account": str(payload.get("account") or ""),
        "note": str(payload.get("note") or "")[:200],
        "published_at": str(payload.get("published_at") or ""),
    }
    records = [record] + [entry for entry in records if isinstance(entry, dict)]
    _write_json(RECORDS_PATH, records[:500])
    return record


@router.post("/records/{record_id}/delete")
def publish_record_delete(record_id: str) -> dict[str, Any]:
    records = [entry for entry in _read_json(RECORDS_PATH, [])
               if isinstance(entry, dict) and entry.get("id") != record_id]
    _write_json(RECORDS_PATH, records)
    return {"ok": True}


DRAFT_PATH = PUBLISH_DIR / "copy_drafts.json"


@router.get("/drafts")
def publish_drafts() -> dict[str, Any]:
    """每个成片 / 素材的发布文案存档（标题 / 正文 / 话题、封面、勾选平台、账号组）。

    重进「一键发布」不该把之前写好的文案弄丢：前端进来先读这里，改了就写回来，
    只有用户点「清除本项目文案」才会删掉对应项目的存档。
    """
    return {"drafts": _read_json(DRAFT_PATH, {})}


@router.post("/drafts")
def publish_drafts_save(payload: dict[str, Any] = Body(default={})) -> dict[str, Any]:
    key = str(payload.get("key") or "").strip()
    if not key:
        raise HTTPException(status_code=400, detail="缺项目 key")
    drafts = _read_json(DRAFT_PATH, {})
    if not isinstance(drafts, dict):
        drafts = {}
    if payload.get("clear"):
        drafts.pop(key, None)
    else:
        state = payload.get("state")
        if not isinstance(state, dict):
            raise HTTPException(status_code=400, detail="缺 state")
        drafts[key] = state
    _write_json(DRAFT_PATH, drafts)
    return {"ok": True}


@router.post("/folder")
def publish_folder(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
    raw = str(payload.get("path") or "").strip()
    if not raw:
        raise HTTPException(status_code=400, detail="缺少路径")
    path = Path(raw)
    target = path if path.is_dir() else path.parent
    if not target.is_dir():
        raise HTTPException(status_code=404, detail="文件夹不存在")
    try:
        subprocess.Popen(["explorer", str(target)])
    except OSError as exc:
        raise HTTPException(status_code=500, detail=f"打不开文件夹：{exc}") from exc
    return {"ok": True, "path": str(target)}
