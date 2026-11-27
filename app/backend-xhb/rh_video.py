"""RunningHub standard closed-source video adapter.

RunningHub exposes each standard model's real input schema through
``/api/sku/detail``. We fetch that schema at runtime and build the request from
the actual fields instead of hard-coding one payload per vendor.
"""
from __future__ import annotations

import json
import mimetypes
import re
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

import requests

from .rh_api import active_key, active_region, image_region
from .rh_image import rh_image_client


CHECKED_AT = "2026-11-08"
CATALOG: tuple[dict[str, Any], ...] = (
    {"id": "2133100000000700023", "name": "Seedance 2.5 · 文生视频", "family": "Seedance", "mode": "text", "price": "$13.38 / 1M Tokens 起"},
    {"id": "2133100000000700024", "name": "Seedance 2.5 · 图生视频", "family": "Seedance", "mode": "image", "modes": ["image", "frames"], "price": "$13.38 / 1M Tokens 起"},
    {"id": "2133100000000700025", "name": "Seedance 2.5 · 多模态参考", "family": "Seedance", "mode": "reference", "price": "$13.38 / 1M Tokens 起"},
    {"id": "2042415417236176905", "name": "Seedance 2.0 · 文生视频", "family": "Seedance", "mode": "text", "price": "$0.10 / 秒起"},
    {"id": "2042415417236176906", "name": "Seedance 2.0 · 图生视频", "family": "Seedance", "mode": "image", "modes": ["image", "frames"], "price": "$0.10 / 秒起"},
    {"id": "2132764885651525684", "name": "Seedance 2.0 · 多模态参考", "family": "Seedance", "mode": "reference", "price": "Token 计费 + 超分 $0.04/秒起"},
    {"id": "2019233725814214658", "name": "可灵 3.0 标准 · 文生视频", "family": "Kling", "mode": "text", "price": "$0.08 / 秒"},
    {"id": "2019243340861870082", "name": "可灵 3.0 标准 · 图生视频", "family": "Kling", "mode": "image", "modes": ["image", "frames"], "price": "$0.08 / 秒"},
    {"id": "2019246066681319426", "name": "可灵 3.0 Pro · 文生视频", "family": "Kling", "mode": "text", "price": "$0.10 / 秒"},
    {"id": "2019246422731591682", "name": "可灵 3.0 Pro · 图生视频", "family": "Kling", "mode": "image", "modes": ["image", "frames"], "price": "$0.10 / 秒"},
    {"id": "2062210220000000401", "name": "可灵 4 · 文生视频", "family": "Kling", "mode": "text", "price": "$0.19 / 秒"},
    {"id": "2062210220000000402", "name": "可灵 4 · 图生视频", "family": "Kling", "mode": "image", "modes": ["image", "frames"], "price": "$0.19 / 秒"},
    {"id": "2062210220000000403", "name": "可灵 4 · Omni 参考", "family": "Kling", "mode": "reference", "price": "$0.10 / 秒"},
    {"id": "2005884261993070594", "name": "Veo 3.1 Fast · 文生视频", "family": "Veo", "mode": "text", "price": "$0.20 / 次"},
    {"id": "2005910264819793921", "name": "Veo 3.1 Fast · 图生视频", "family": "Veo", "mode": "image", "price": "$0.20 / 次"},
    {"id": "2016052223404204034", "name": "Veo 3.1 Fast · 首尾帧", "family": "Veo", "mode": "frames", "price": "$0.20 / 次"},
    {"id": "2005884653783007234", "name": "Veo 3.1 Pro · 文生视频", "family": "Veo", "mode": "text", "price": "$0.13 / 次"},
    {"id": "2018518935961669634", "name": "Veo 3.1 Pro · 图生视频", "family": "Veo", "mode": "image", "price": "$0.13 / 次"},
    {"id": "2018599147311271938", "name": "Veo 3.1 Pro · 首尾帧", "family": "Veo", "mode": "frames", "price": "$0.13 / 次"},
    {"id": "2011736159161741314", "name": "海螺 2.3 标准 · 文生视频", "family": "Hailuo", "mode": "text", "price": "$0.25 / 次"},
    {"id": "2011737762002432002", "name": "海螺 2.3 标准 · 图生视频", "family": "Hailuo", "mode": "image", "price": "$0.25 / 次"},
    {"id": "2011999330699112450", "name": "海螺 2.3 Pro · 文生视频", "family": "Hailuo", "mode": "text", "price": "$0.44 / 次"},
    {"id": "2011758831593648131", "name": "海螺 2.3 Pro · 图生视频", "family": "Hailuo", "mode": "image", "price": "$0.44 / 次"},
    {"id": "2017148354741735426", "name": "Vidu Q3 Pro · 文生视频", "family": "Vidu", "mode": "text", "price": "$0.05 / 秒"},
    {"id": "2017174622010937346", "name": "Vidu Q3 Pro · 图生视频", "family": "Vidu", "mode": "image", "price": "$0.05 / 秒"},
    {"id": "2039544460993695745", "name": "Wan 2.7 · 文生视频", "family": "Wan", "mode": "text", "price": "$0.07 / 秒"},
    {"id": "2039618329897144322", "name": "Wan 2.7 · 图生视频", "family": "Wan", "mode": "image", "modes": ["image", "frames"], "price": "$0.07 / 秒"},
    {"id": "2039648613636050945", "name": "Wan 2.7 · 参考生视频", "family": "Wan", "mode": "reference", "price": "$0.07 / 秒起"},
)

_DETAIL_CACHE: dict[tuple[str, str], tuple[float, dict[str, Any]]] = {}
_PRICE_CACHE: dict[tuple[str, str], tuple[float, dict[str, Any]]] = {}


def catalog() -> list[dict[str, Any]]:
    return [dict(item, provider="runninghub", checked_at=CHECKED_AT) for item in CATALOG]


def model(model_id: str) -> dict[str, Any]:
    return next((item for item in CATALOG if item["id"] == model_id), {})


def price_text(model_id: str) -> str:
    item = model(model_id)
    return str(item.get("price") or "按参数计费") if item else "价格待核对"


def price_table(settings: dict[str, Any], model_id: str) -> dict[str, Any]:
    item = model(model_id)
    if not item:
        raise ValueError("闭源视频模型无效")
    region = active_region(settings)
    key = (region, model_id)
    cached = _PRICE_CACHE.get(key)
    if cached and time.monotonic() - cached[0] < 600:
        return cached[1]
    host = _base(region)
    response = requests.post(
        host + "/api/area/price/table",
        json={"skuId": model_id},
        headers={
            "User-Agent": "Mozilla/5.0",
            "Origin": host,
            "Referer": host + "/call-api/api-detail/" + model_id,
            "Accept-Language": "en-US,en;q=0.9" if region == "ai" else "zh-CN,zh;q=0.9",
        },
        timeout=30,
    )
    response.raise_for_status()
    body = response.json()
    if body.get("code") != 0 or not isinstance(body.get("data"), dict):
        raise RuntimeError("读取 RunningHub 视频价格失败")
    data = body["data"]
    result = {
        "model_id": model_id,
        "region": region,
        "price_type": data.get("priceType"),
        "columns": [str(column.get("name") or "") for column in data.get("columns") or []],
        "rows": [
            [str(cell) for cell in (row.get("cells") or [])]
            for row in data.get("rows") or []
            if isinstance(row, dict)
        ],
        "checked_at": CHECKED_AT,
    }
    _PRICE_CACHE[key] = (time.monotonic(), result)
    return result


def _base(region: str) -> str:
    return "https://www.runninghub.cn" if region == "cn" else "https://www.runninghub.ai"


def _detail(settings: dict[str, Any], model_id: str) -> dict[str, Any]:
    region = active_region(settings)
    key = (region, model_id)
    cached = _DETAIL_CACHE.get(key)
    if cached and time.monotonic() - cached[0] < 3600:
        return cached[1]
    response = requests.post(
        _base(region) + "/api/sku/detail",
        json={"id": model_id},
        headers={
            "User-Agent": "Mozilla/5.0",
            "Origin": _base(region),
            "Referer": _base(region) + "/call-api/api-detail/" + model_id,
        },
        timeout=30,
    )
    response.raise_for_status()
    payload = response.json()
    if payload.get("code") != 0 or not isinstance(payload.get("data"), dict):
        raise RuntimeError("读取 RunningHub 视频模型参数失败")
    detail = payload["data"]
    try:
        detail["_fields"] = json.loads(detail.get("inputConfigJson") or "[]")
    except (TypeError, ValueError) as exc:
        raise RuntimeError("RunningHub 视频模型参数格式异常") from exc
    _DETAIL_CACHE[key] = (time.monotonic(), detail)
    return detail


def _upload(path: Path, base: str, headers: dict[str, str]) -> str:
    return rh_image_client._cached_upload(path, base, headers, 180)


def _request_body(
    fields: list[dict[str, Any]],
    *,
    prompt: str,
    params: dict[str, Any],
    refs: list[dict[str, Any]],
    media_path: Callable[[str], Path],
    base: str,
    headers: dict[str, str],
    runtime_mode: str = "",
) -> dict[str, Any]:
    uploads: dict[str, list[str]] = {"IMAGE": [], "VIDEO": [], "AUDIO": []}
    for ref in refs:
        kind = {"image": "IMAGE", "video": "VIDEO", "audio": "AUDIO"}.get(ref["kind"])
        if kind:
            uploads[kind].append(_upload(media_path(ref["id"]), base, headers))
    body: dict[str, Any] = {}

    def normalize_value(schema: dict[str, Any], value: Any) -> Any:
        field_type = str(schema.get("type") or "")
        if field_type == "LIST":
            options = [str(item.get("value")) for item in schema.get("options") or [] if isinstance(item, dict)]
            if not options:
                return value
            text = str(value)
            exact = next((item for item in options if item == text), None)
            if exact is not None:
                return exact
            insensitive = next((item for item in options if item.lower() == text.lower()), None)
            if insensitive is not None:
                return insensitive
            try:
                number = float(text)
                numeric = [(abs(float(item) - number), item) for item in options if re.fullmatch(r"-?\d+(?:\.\d+)?", item)]
                if numeric:
                    return min(numeric)[1]
            except (TypeError, ValueError):
                pass
            return options[0]
        if field_type == "INT":
            number = int(float(value))
            if schema.get("min") is not None:
                number = max(int(schema["min"]), number)
            if schema.get("max") is not None:
                number = min(int(schema["max"]), number)
            return number
        if field_type == "FLOAT":
            number = float(value)
            if schema.get("min") is not None:
                number = max(float(schema["min"]), number)
            if schema.get("max") is not None:
                number = min(float(schema["max"]), number)
            return number
        if field_type == "BOOLEAN":
            return value if isinstance(value, bool) else str(value).lower() in {"1", "true", "yes", "on"}
        return value
    for schema in fields:
        field_key = str(schema.get("fieldKey") or "")
        field_type = str(schema.get("type") or "")
        if not field_key:
            continue
        if field_key == "prompt":
            body[field_key] = prompt
            continue
        if field_type in uploads:
            values = uploads[field_type]
            multiple = bool(schema.get("multiple") or schema.get("multipleInputs"))
            if values:
                is_last_frame = bool(re.search(
                    r"(?:last|end)(?:frame|image)",
                    field_key,
                    re.I,
                ))
                if is_last_frame:
                    if runtime_mode == "first_last" and len(values) >= 2:
                        body[field_key] = values[1]
                    elif schema.get("required"):
                        body[field_key] = values[-1]
                else:
                    body[field_key] = values if multiple else values[0]
            elif schema.get("required"):
                label = {"IMAGE": "图片", "VIDEO": "视频", "AUDIO": "音频"}[field_type]
                raise ValueError(f"当前视频模型需要连接{label}")
            continue
        if field_key in params and params[field_key] not in {None, ""}:
            body[field_key] = normalize_value(schema, params[field_key])
            continue
        default = schema.get("defaultValue")
        if schema.get("required") and default in {None, ""}:
            raise ValueError(f"缺少视频参数：{schema.get('title') or field_key}")
        if field_type == "COMPLEX" or default is None:
            continue
        body[field_key] = normalize_value(schema, default)
    return body


def generate(
    settings: dict[str, Any],
    payload: dict[str, Any],
    refs: list[dict[str, Any]],
    media_path: Callable[[str], Path],
    on_task: Callable[[str], None],
    stop: Callable[[], bool],
) -> tuple[bytes, str]:
    model_id = str(payload.get("video_model") or "")
    selected_model = model(model_id)
    if not selected_model:
        raise ValueError("闭源视频模型无效")
    runtime_mode = str(payload.get("mode") or "")
    required_mode = {
        "text_to_video": "text",
        "first_frame": "image",
        "first_last": "frames",
        "multi_reference": "reference",
    }.get(runtime_mode)
    allowed_modes = selected_model.get("modes") or [selected_model.get("mode")]
    if not required_mode or required_mode not in allowed_modes:
        raise ValueError("当前视频模型不支持所选生成模式")
    image_count = sum(1 for ref in refs if ref.get("kind") == "image")
    if runtime_mode == "first_frame" and image_count < 1:
        raise ValueError("首帧模式需要连接一张首帧图片")
    if runtime_mode == "first_last" and image_count < 2:
        raise ValueError("首尾帧模式需要连接首帧和尾帧两张图片")
    region = active_region(settings)
    key = active_key(settings)
    if not key:
        raise ValueError("请在设置中配置 RunningHub API Key")
    base = _base(region)
    headers = {"Authorization": "Bearer " + key}
    detail = _detail(settings, model_id)
    schema = detail.get("_fields") or []
    params = dict(payload.get("params") or {})
    params.setdefault("duration", payload.get("duration", 8))
    params.setdefault("resolution", payload.get("resolution", "720p"))
    params.setdefault("aspectRatio", payload.get("aspect", "16:9"))
    params.setdefault("ratio", payload.get("aspect", "16:9"))
    body = _request_body(
        schema,
        prompt=str(payload.get("prompt") or ""),
        params=params,
        refs=refs,
        media_path=media_path,
        base=base,
        headers=headers,
        runtime_mode=runtime_mode,
    )
    endpoint = str(detail.get("rhEndpoint") or "")
    if not endpoint:
        raise ValueError("RunningHub 视频模型缺少接口地址")
    task_id = str(payload.get("remote_task_id") or "")
    if not task_id:
        response = requests.post(
            base + "/openapi/v2" + endpoint,
            headers=headers,
            json=body,
            timeout=180,
        )
        if not response.ok:
            raise ValueError(f"RunningHub 视频提交失败（{response.status_code}）：{response.text[:500]}")
        data = response.json()
        task_id = str(data.get("taskId") or (data.get("data") or {}).get("taskId") or "")
        if not task_id:
            raise ValueError("RunningHub 视频接口没有返回任务编号")
        on_task(task_id)
    else:
        on_task(task_id)
    deadline = time.monotonic() + max(900, int(settings.get("rh_image_task_timeout") or 900))
    last_error = ""
    while time.monotonic() < deadline:
        if stop():
            raise ValueError("任务已取消；云端任务可能仍会计费")
        try:
            query = requests.post(
                base + "/openapi/v2/query",
                headers=headers,
                json={"taskId": task_id},
                timeout=60,
            )
            query.raise_for_status()
            status_data = query.json()
        except (requests.RequestException, ValueError) as exc:
            last_error = str(exc)[:300]
            time.sleep(3)
            continue
        status = str(status_data.get("status") or (status_data.get("data") or {}).get("status") or "").upper()
        if status in {"FAILED", "ERROR", "CANCELLED", "CANCEL"}:
            raise ValueError("RunningHub 视频生成失败：" + str(status_data.get("errorMessage") or status))
        candidates = []
        for group in (status_data, status_data.get("data") or {}):
            if not isinstance(group, dict):
                continue
            if group.get("url") or group.get("outputUrl"):
                candidates.append(group)
            candidates.extend(item for item in group.get("results") or [] if isinstance(item, dict))
        url = next((str(item.get("url") or item.get("outputUrl") or item.get("fileUrl") or "")
                    for item in candidates
                    if item.get("url") or item.get("outputUrl") or item.get("fileUrl")), "")
        if url:
            video = requests.get(url, timeout=300)
            video.raise_for_status()
            suffix = Path(url.split("?", 1)[0]).suffix.lower() or ".mp4"
            return video.content, suffix
        if status in {"SUCCESS", "COMPLETED", "DONE"}:
            raise ValueError("RunningHub 视频任务成功但没有返回视频地址")
        time.sleep(3)
    raise TimeoutError(f"RunningHub 视频任务超时（{task_id}）{('；' + last_error) if last_error else ''}")
