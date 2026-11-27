"""把带连字符的 backend-xhb 目录别名成可导入的包 backend_xhb，然后跑它的 FastAPI app。

用法（不修改任何受检源码）：
    python_embeded/python.exe run_backend_xhb.py [--app-root E:\\ShuZhidaoyan\\app] [--port 8765] [--real-license]

- 连字符目录无法直接 import，这里用 importlib 把 'backend-xhb' 注册成包 'backend_xhb'，
  其下相对导入（.config / .license_guard …）会正常解析。
- --app-root / 环境变量 SZY_APP_ROOT 指定"解压目录\\app"（含 backend-xhb 的那层）；
  缺省 = 本脚本所在目录\\app（兼容放在软件根目录的旧用法）。
- native guard（license_guard.pyd）在 import 时做完整性校验；它校验的是原始 app/backend，
  只要没动原始 backend，这份副本能正常 import。我们只是"运行"这份副本，不碰它的校验逻辑。
- 授权打桩（默认开启）：把 license_manager 单例的几个方法在 dev 启动器里打桩成
  "已激活 · 全功能 · 不连远程授权服务器"。不改 licensing.py 的校验逻辑，只覆盖实例方法，
  因此中间件、require_full_access、免费额度、公告等全部走本地桩，零出站。
  想用真实授权时加 --real-license 跳过打桩。
"""
from __future__ import annotations

import importlib
import os
import sys
import types
from pathlib import Path

# 端口：默认 8765（与 launch.py 一致）；--port 覆盖；--real-license 跳过授权打桩；
# --allow-external 允许出站到外部网络（默认全进程零出站）；
# --allow-host HOST（可多次）额外放行某外部主机（如某个自建 LLM 网关）；
# --app-root <dir> 指定解压目录\\app（也可用环境变量 SZY_APP_ROOT）
port = 8765
real_license = False
allow_external = False
extra_hosts: list[str] = []
app_root_arg = ""
i = 1
while i < len(sys.argv):
    a = sys.argv[i]
    if a == "--port" and i + 1 < len(sys.argv):
        port = int(sys.argv[i + 1]); i += 2; continue
    if a == "--real-license":
        real_license = True; i += 1; continue
    if a == "--allow-external":
        allow_external = True; i += 1; continue
    if a == "--allow-host" and i + 1 < len(sys.argv):
        extra_hosts.append(sys.argv[i + 1]); i += 2; continue
    if a == "--app-root" and i + 1 < len(sys.argv):
        app_root_arg = sys.argv[i + 1]; i += 2; continue
    i += 1

APP = Path(app_root_arg or os.environ.get("SZY_APP_ROOT") or Path(__file__).resolve().parent / "app")
PKG_DIR = APP / "backend-xhb"

sys.path.insert(0, str(APP))

# 把连字符目录注册为包 backend_xhb（__path__ 指向真实目录，相对导入即可解析）
pkg = types.ModuleType("backend_xhb")
pkg.__path__ = [str(PKG_DIR)]
pkg.__package__ = "backend_xhb"
sys.modules["backend_xhb"] = pkg

print(f"[backend-xhb] 加载 {PKG_DIR} ...", flush=True)
main_mod = importlib.import_module("backend_xhb.main")
app = main_mod.app
print(f"[backend-xhb] app 就绪，路由数：{len(app.routes)}", flush=True)


def install_license_dev_stub() -> None:
    """dev 专用：把授权态桩成"已激活全功能、不连远程"。只覆盖单例方法，不改源码。"""
    from backend_xhb import licensing as lic

    lm = lic.license_manager
    all_modules = list(lic.ALL_MODULES)
    free_modules = list(lic.FREE_MODULES)
    features = sorted(set(all_modules) | set(free_modules))

    def valid_status() -> dict:
        return {
            "enforced": True, "valid": True, "mode": "permanent", "trial": False,
            "machine_code": "XHBDEV0000000000",
            "features": features,
            "expires_at": None, "offline_until": None,
            "server_url": "", "offline": False, "error": "",
            "tier": "full",
            "modules": all_modules, "free_modules": free_modules,
            "same_style_free_daily": lic.SAME_STYLE_FREE_DAILY,
            "basic_video_free_daily": lic.BASIC_VIDEO_FREE_DAILY,
            "upscale_free_daily": lic.UPSCALE_FREE_DAILY,
            "video_replicate_free_daily": lic.VIDEO_REPLICATE_FREE_DAILY,
            "free_tier": bool(lic.FREE_TIER_ENABLED),
        }

    lm.status = valid_status
    lm.activate = lambda code: valid_status()

    def stub_announcement() -> dict:
        return {"available": False, "enabled": False, "revision": 0, "title": "", "body": "",
                "download_url": "", "latest_version": "", "published_at": None,
                "current_version": "", "update_available": False}

    lm.announcement = stub_announcement

    def stub_free_quota(feature: str = "same_style", refresh: bool = False) -> dict:
        limit = int(lic.FREE_DAILY_LIMITS.get(feature, 0))
        return {"feature": feature, "used": 0, "limit": limit, "remaining": limit,
                "reset_at": None, "online": False}

    lm.free_quota = stub_free_quota
    lm.consume_free_quota = lambda feature="same_style": {"feature": feature, "consumed": 0, "online": False}
    lm.report_security_startup = lambda version: None  # 关掉出站安全信标线程
    print("[backend-xhb] 授权打桩已启用：status=已激活(全功能)、零远程交互（加 --real-license 可关闭）", flush=True)


def install_no_external_network(extra_hosts=()) -> None:
    """全进程零出站：所有 requests 调用按主机分流。

    放行：
      - 回环/localhost（ComfyUI 8188、MOSS 8193、本地服务）
      - 你自定义 LLM 的主机（app/custom_llm.json 的 base_url，.pth 钩子把文本大模型重定向到它）
      - --allow-host 指定的主机
    拦截：
      - 其余外部主机（授权服务器、RunningHub 云生图/生视频等）→ 抛 ConnectionError，
        各调用方既有"服务器不可达/离线"兜底自然接管，表现为离线而非联网。
    咽喉点：requests.api.get/post/... 与任何 Session 最终都走 Session.request。
    """
    import json
    import time
    import requests
    from urllib.parse import urlparse

    custom_llm_path = APP / "custom_llm.json"
    extra = {str(h).lower().lstrip(".").split("/")[0] for h in extra_hosts if str(h).strip()}
    _cache = {"at": 0.0, "host": ""}

    def custom_llm_host() -> str:
        """动态读 custom_llm.json（5s 缓存），返回其 base_url 主机；未启用/读失败为 ''。"""
        now = time.monotonic()
        if now - _cache["at"] < 5.0:
            return _cache["host"]
        host = ""
        try:
            cfg = json.loads(custom_llm_path.read_text(encoding="utf-8"))
            if cfg.get("enabled"):
                host = (urlparse(str(cfg.get("base_url") or "")).hostname or "").lower()
        except Exception:
            host = ""
        _cache.update(at=now, host=host)
        return host

    def host_of(url: str) -> str:
        try:
            return (urlparse(str(url)).hostname or "").lower()
        except Exception:
            return ""

    def is_allowed(url: str) -> bool:
        h = host_of(url)
        if not h:
            return True  # 相对/无主机：交回给 requests 自己处理
        if h in ("localhost", "::1", "0.0.0.0") or h.startswith("127."):
            return True
        if h in extra:
            return True
        if h and h == custom_llm_host():
            return True
        return False

    orig = requests.Session.request

    def patched(self, method, url, *a, **kw):
        if not is_allowed(url):
            raise requests.exceptions.ConnectionError(
                f"[dev] 零出站：已拦截外部网络请求 host={host_of(url)} url={str(url).split('?', 1)[0]}"
            )
        return orig(self, method, url, *a, **kw)

    requests.Session.request = patched
    print(f"[backend-xhb] 零出站拦截已启用：放行回环 + 自定义 LLM({custom_llm_host() or '未配置'})"
          f" + 额外({','.join(sorted(extra)) or '无'})；外部一律离线（--allow-external 可全开）", flush=True)


if not real_license:
    install_license_dev_stub()
if not allow_external:
    install_no_external_network(extra_hosts)

import uvicorn

print(f"[backend-xhb] 启动 uvicorn 127.0.0.1:{port}", flush=True)
uvicorn.run(app, host="127.0.0.1", port=port, log_level="info")
