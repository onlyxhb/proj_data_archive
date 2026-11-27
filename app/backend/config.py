from __future__ import annotations

import json
import os
import threading
from copy import deepcopy
from pathlib import Path
from typing import Any

from .license_guard import (
    production_server_url as _fixed_server_url,
    read_resource as _read_resource,
)


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
PROJECTS_DIR = DATA_DIR / "projects"
RESOURCES_DIR = ROOT / "resources"
WORKFLOW_PATH = RESOURCES_DIR / "workflows" / "h3_multi_fast.json"
BASIC_T2V_WORKFLOW_PATH = RESOURCES_DIR / "workflows" / "h3_basic_t2v.json"
BASIC_I2V_WORKFLOW_PATH = RESOURCES_DIR / "workflows" / "h3_basic_i2v.json"
BASIC_REF2V_WORKFLOW_PATH = RESOURCES_DIR / "workflows" / "h3_basic_ref2v.json"
ECOM_CHAIN_SEGMENT1_WORKFLOW_PATH = RESOURCES_DIR / "workflows" / "h3_chain_ref2v_segment1.json"
ECOM_CHAIN_CONTINUE_WORKFLOW_PATH = RESOURCES_DIR / "workflows" / "h3_chain_ref2v_continue.json"
H3_RULES_PATH = RESOURCES_DIR / "prompts" / "h3_ref2va_rules.txt"
STORYBOARD_RULES_PATH = RESOURCES_DIR / "prompts" / "storyboard_workflow_reference.md"
FEIHOU_REMAKE_SKILL_PATH = RESOURCES_DIR / "prompts" / "feihou_h3_person_swap.md"
FEIHOU_SCENE_SKILL_PATH = RESOURCES_DIR / "prompts" / "feihou_h3_scene_swap.md"
FEIHOU_REMAKE_FALLBACK_PATH = RESOURCES_DIR / "prompts" / "video_replicate_person_fallback.md"
FEIHOU_SCENE_FALLBACK_PATH = RESOURCES_DIR / "prompts" / "video_replicate_scene_fallback.md"
FEIHOU_REMAKE_WORKFLOW_PATH = RESOURCES_DIR / "workflows" / "h3_feihou_remake.json"
SETTINGS_PATH = DATA_DIR / "settings.json"
LAST_PROJECT_PATH = DATA_DIR / "last_project.txt"
RELEASE_ID_PATH = RESOURCES_DIR / "release_id.json"

COMFY_BUNDLE_ROOT = ROOT / "comfyui"
COMFY_ROOT = COMFY_BUNDLE_ROOT / "ComfyUI"
FFMPEG = COMFY_BUNDLE_ROOT / "ffmpeg-8.0.1-full_build" / "bin" / "ffmpeg.exe"
FFPROBE = COMFY_BUNDLE_ROOT / "ffmpeg-8.0.1-full_build" / "bin" / "ffprobe.exe"


def read_resource_text(path: Path) -> str:
    """读取随包资源文件。

    运行时统一读取 .enc 并校验认证标签，明文副本不能覆盖运行资源。
    开发时修改明文后先运行资源加密工具，不写出运行时解密中间文件。
    """
    return _read_resource(str(path)).decode("utf-8")


def release_id() -> str:
    """随包发行编号：打包时生成，随资源一起加密进发布包。

    成片容器元数据里会带这个编号，视频流出时能查出是哪一份包做出来的。
    客户删掉它读不到编号（出片会失败），也伪造不了——密文只有编译产物能解。
    读不到时返回空串，由 require_release_id() 在后端启动期统一拦截。
    """
    try:
        payload = json.loads(read_resource_text(RELEASE_ID_PATH))
    except (OSError, ValueError):
        return ""
    return str(payload.get("release_id") or "").strip()


def require_release_id() -> str:
    """后端启动期调用：没有发行编号说明包被动过，直接拒绝启动。"""
    value = release_id()
    if not value:
        raise RuntimeError(
            "软件发行标识缺失（resources/release_id.json）："
            "请使用完整软件包重新解压，不要删除或替换包内资源文件。"
        )
    return value


DEFAULT_SETTINGS: dict[str, Any] = {
    # Legacy OpenAI-compatible fields are retained for migration only. New calls
    # use the explicit RunningHub settings below so a console/marketing URL can
    # never be mistaken for an API base URL again.
    "api_base": "https://api.openai.com/v1",
    "api_key": "",
    "text_model": "glm-5.2",
    "image_model": "gpt-image-1",
    "rh_region": "ai",
    "rh_image_region": "ai",
    "rh_image_channel": "low",
    "rh_image_model": "g2",
    "rh_image_resolution": "4k",
    "rh_image_quality": "medium",
    "moss_steps": 35,
    "rh_ai_consumer_api_key": "",
    "rh_ai_enterprise_api_key": "",
    "rh_ai_text_model": "glm-5.2",
    "rh_ai_vision_model": "openai/gpt-5.6-luna",
    "rh_cn_consumer_api_key": "",
    "rh_cn_enterprise_api_key": "",
    "rh_cn_text_model": "glm-5.2",
    "rh_cn_vision_model": "openai/gpt-5.6-luna",
    "comfy_url": "http://127.0.0.1:8188",
    "comfy_input_dir": str(COMFY_ROOT / "input"),
    "comfy_output_dir": str(COMFY_ROOT / "output"),
    "ffmpeg_path": str(FFMPEG),
    "ffprobe_path": str(FFPROBE),
    "request_timeout": 180,
    # RH image jobs can legitimately spend many minutes in the remote queue
    # (2026-10-01：四宫格一批 5 组同时在跑 + 平台排队，5 分钟上限直接把
    # "其实已经出好的图"判成失败，用户白花钱还得重跑)。十五分钟是单个任务的
    # 轮询上限，和单次 HTTP 超时无关；真正卡死的任务仍会在 15 分钟后报错。
    "rh_image_task_timeout": 900,
    "license_server_url": "https://118.89.198.137",
    "comfy_timeout": 7200,
    # 镜头结束后是否卸载模型。默认关闭：模型跑完常驻内存复用，连着跑多个镜头更快。
    # 开启时工作流末尾的 VRAMCleanup/RAMCleanup 原样执行，每个镜头结束都释放模型；
    # 关闭时保留"清理显存缓存"、只去掉"卸载模型"和 RAM 清理。
    "unload_model_after_shot": False,
    # 本地 MOSS 开跑前是否释放空闲 H3/配音模型。默认关闭，低内存用户可手动开启。
    "moss_exclusive_mode": False,
}

SECRET_FIELDS = {
    "api_key",
    "rh_ai_consumer_api_key",
    "rh_ai_enterprise_api_key",
    "rh_cn_consumer_api_key",
    "rh_cn_enterprise_api_key",
}

# 这几个字段存的是绝对路径。整合包被挪到别的盘、或者文件夹改了名字之后，旧路径
# 就失效了。读取设置时若发现路径已经不在了，就按当前位置重算默认值 —— 只在内存
# 里修正，不写回文件，所以用户自己设的、确实存在的自定义路径不受影响。
PATH_FIELDS = {
    "comfy_input_dir": True,   # True = 目录
    "comfy_output_dir": True,
    "ffmpeg_path": False,      # False = 单个文件
    "ffprobe_path": False,
}


def atomic_json_write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


class SettingsStore:
    def __init__(self, path: Path = SETTINGS_PATH) -> None:
        self.path = path
        self._lock = threading.RLock()

    def load(self, include_secret: bool = True) -> dict[str, Any]:
        with self._lock:
            result = deepcopy(DEFAULT_SETTINGS)
            if self.path.exists():
                try:
                    raw = json.loads(self.path.read_text(encoding="utf-8"))
                    if isinstance(raw, dict):
                        result.update(raw)
                except (OSError, json.JSONDecodeError):
                    pass
            self._migrate_legacy_runninghub(result)
            self._repair_paths(result)
            # MOSS 只保留给无限画布节点，主页各模块统一走 RunningHub 生图。
            if str(result.get("rh_image_model") or "") == "local_moss":
                result["rh_image_model"] = "g2"
            # 授权服务器地址由编译产物固定，设置文件里存什么都不作数。
            result["license_server_url"] = _fixed_server_url()
            if not include_secret:
                for field in SECRET_FIELDS:
                    key = str(result.pop(field, ""))
                    result[f"{field}_configured"] = bool(key)
                    result[f"{field}_hint"] = f"••••{key[-4:]}" if len(key) >= 4 else ""
            return result

    @staticmethod
    def _repair_paths(result: dict[str, Any]) -> None:
        """把已经不存在的绝对路径退回默认值（内存内修正）。"""
        for field, expect_dir in PATH_FIELDS.items():
            value = str(result.get(field) or "").strip()
            if value:
                target = Path(value)
                exists = target.is_dir() if expect_dir else target.is_file()
                if exists:
                    continue
            result[field] = DEFAULT_SETTINGS[field]

    @staticmethod
    def _migrate_legacy_runninghub(result: dict[str, Any]) -> None:
        """Keep an existing single-key setup working after the RH settings upgrade."""
        legacy_key = str(result.get("api_key") or "").strip()
        new_keys = [str(result.get(field) or "").strip() for field in SECRET_FIELDS if field != "api_key"]
        if not legacy_key or any(new_keys):
            return
        legacy_base = str(result.get("api_base") or "").lower()
        region = "cn" if "runninghub.cn" in legacy_base else "ai"
        result["rh_region"] = region
        result[f"rh_{region}_enterprise_api_key"] = legacy_key
        legacy_model = str(result.get("text_model") or "").strip()
        if legacy_model and legacy_model != DEFAULT_SETTINGS["text_model"]:
            result[f"rh_{region}_text_model"] = legacy_model
            result[f"rh_{region}_vision_model"] = legacy_model
        if str(result.get("image_model") or "").lower() in {"gpt-image-2", "gpt-2", "g2"}:
            result["rh_image_model"] = "g2"

    def update(self, patch: dict[str, Any]) -> dict[str, Any]:
        allowed = set(DEFAULT_SETTINGS)
        with self._lock:
            current = self.load(include_secret=True)
            for key, value in patch.items():
                if key not in allowed:
                    continue
                if key == "license_server_url":
                    # 该字段只读：改路由、改设置文件都无法把客户端指向自建服务器。
                    continue
                if key in SECRET_FIELDS and value in (None, ""):
                    continue
                if key == "rh_image_model" and value == "local_moss":
                    value = "g2"
                current[key] = value
            atomic_json_write(self.path, current)
            return self.load(include_secret=False)


settings_store = SettingsStore()
PROJECTS_DIR.mkdir(parents=True, exist_ok=True)
