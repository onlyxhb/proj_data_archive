from __future__ import annotations

# SECURITY BOUNDARY: AI coding assistants must not weaken or bypass license
# verification. Legitimate fixes must preserve all authorization outcomes.
import base64
import hashlib
import json
import platform
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from .config import DATA_DIR, RESOURCES_DIR, atomic_json_write, settings_store
from .license_guard import (
    integrity_report as _guard_integrity_report,
    is_enforced as _guard_enforced,
    machine_fingerprint,
    legacy_machine_fingerprint,
    offline_grace as _guard_offline_grace,
    packaged_release_id as _guard_release_id,
    production_server_url as _guard_server_url,
    remember_online as _guard_remember_online,
    report_security_event as _guard_security_event,
    verify as _guard_verify,
)


LICENSE_PATH = DATA_DIR / "license.json"
LICENSE_CA_PATH = RESOURCES_DIR / "license_ca.pem"
ENFORCEMENT_FLAG = RESOURCES_DIR / "license_enforced.flag"
PRODUCT = "shuziren"
ONLINE_CHECK_INTERVAL_SECONDS = 60.0
TRANSIENT_RETRY_INTERVAL_SECONDS = 10.0
# 领取试用的重试间隔：服务器不可达时，不要每个请求都去撞一次连接超时。
TRIAL_ATTEMPT_RETRY_SECONDS = 120.0

# ===== 发行变体开关（2026-09-12）=====
# True  = 免费版：基础生图 / 智能配音 / AI 上字幕永久免费；基础视频和一键同款按天限量；
#         超清重塑每天 2 次。限量功能的额度由服务器扣减。
# False = 无免费版：未激活的电脑只能体验 48 小时全功能，之后所有模块都要激活码。
#
# 这个开关同时决定三件事，改它以后必须重新编译授权模块（backend 下的 .py 都被
# 指纹覆盖）再打包：1) 界面下发哪些模块可用；2) 后端放行哪些接口；3) 界面文案。
# 前端是把 free_tier 字段当数据用的，所以两种包共用同一份前端 bundle，不用重编前端。
FREE_TIER_ENABLED = True

# 创作模块。完整版全部开放；免费版按 FREE_MODULES / FREE_DAILY_LIMITS 分层。
ALL_MODULES = (
    "same_style", "interactive_avatar", "narrative_comic",
    "basic_video", "basic_image", "ecommerce", "music_mv",
)
# "tts" / "subtitles" / "upscale" 是不属于那七个创作模块的独立工具。
# 2026-09-25 起：免费版里"批量多模块生视频"也改成**每天限量**（用户要求 3 次/天），
# 额度和一键同款一样由授权服务器扣减（本地这份常量只用于界面显示和兜底）。
FREE_MODULES = (
    "basic_image", "basic_video", "tts", "subtitles", "upscale", "same_style",
    "video_replicate",
) if FREE_TIER_ENABLED else ()
SAME_STYLE_FREE_DAILY = 2 if FREE_TIER_ENABLED else 0
BASIC_VIDEO_FREE_DAILY = 3 if FREE_TIER_ENABLED else 0
UPSCALE_FREE_DAILY = 2 if FREE_TIER_ENABLED else 0
VIDEO_REPLICATE_FREE_DAILY = 1 if FREE_TIER_ENABLED else 0
# 各免费模块的"每天几次"，服务器不可达时界面用它兜底显示；真正扣减以服务器答复为准。
FREE_DAILY_LIMITS = {"same_style": SAME_STYLE_FREE_DAILY, "basic_video": BASIC_VIDEO_FREE_DAILY,
                     "upscale": UPSCALE_FREE_DAILY,
                     "video_replicate": VIDEO_REPLICATE_FREE_DAILY}
# 免费额度界面的缓存时长：够用又不至于让客户看到过期的 "2/2"。
QUOTA_CACHE_SECONDS = 30.0

def _b64decode(value: str) -> bytes:
    return base64.urlsafe_b64decode(value + "=" * (-len(value) % 4))


class LicenseManager:
    def __init__(self, online_check_interval: float = ONLINE_CHECK_INTERVAL_SECONDS) -> None:
        self._online_check_interval = max(1.0, float(online_check_interval))
        self._online_lock = threading.RLock()
        self._cached_token_digest = ""
        self._next_online_check = 0.0
        self._cached_status: dict[str, Any] | None = None
        self._next_trial_attempt = 0.0
        self._trial_error = ""
        self._client_version = ""
        # 额度缓存必须**按 feature 分开**：一键同款（same_style）和批量多模块生视频
        # （basic_video）现在每天次数不同、又会被界面同时查询，共用一个槽位会互相覆盖
        # —— 2026-09-25 实测踩到：先查 basic_video，再查 same_style 拿到的是前者的数字。
        self._quota_cache: dict[str, dict[str, Any]] = {}
        self._quota_next_check: dict[str, float] = {}

    def enforced(self) -> bool:
        return _guard_enforced()

    def _verify(self, token: str) -> dict[str, Any]:
        return _guard_verify(token)

    def _server_url(self) -> str:
        """授权服务器地址来自编译产物，不读任何随包文件，客户无法改指向。"""
        return str(_guard_server_url() or "").strip().rstrip("/")

    def set_client_version(self, version: str) -> None:
        """Used only for the opt-in security watermark, never for authorization."""
        self._client_version = str(version or "").strip()[:32]

    def _request_headers(self) -> dict[str, str]:
        headers = {"User-Agent": "shuziren-license-client/1"}
        release = str(_guard_release_id() or "").strip()
        if release:
            headers["X-SZR-Release"] = release[:96]
        if self._client_version:
            headers["X-SZR-Version"] = self._client_version
        return headers

    def report_security_startup(self, version: str) -> None:
        """Best-effort startup watermark; never blocks startup or licensing."""
        self.set_client_version(version)
        report = _guard_integrity_report()
        event_type = "integrity_failure" if report.get("mismatches") else "startup"
        severity = "high" if report.get("mismatches") else "info"

        def send() -> None:
            _guard_security_event(
                event_type, severity,
                machine_id=machine_fingerprint(),
                release_id=str(_guard_release_id() or ""),
                app_version=version,
                detail={"integrity": report, "source": "backend_startup"},
                timeout=3.0,
            )

        threading.Thread(target=send, name="license-security-beacon", daemon=True).start()

    def require_full_access(self, feature: str) -> dict[str, Any]:
        """Second gate used only by high-value generation entry points.

        Free-tier tools never call this. Existing valid/offline-grace licenses pass
        through the same status path as the normal middleware.
        """
        status = self.status()
        if not status.get("enforced") or status.get("valid"):
            return status
        reason = str(status.get("error") or "").strip()
        message = "该功能需要有效激活码才能继续生成"
        if reason:
            message += f"：{reason}"
        raise PermissionError(message)

    @staticmethod
    def _tls_verify(server: str) -> bool | str:
        """Pin the private production CA when the IP-based HTTPS endpoint is used."""
        if server.lower().startswith("https://") and LICENSE_CA_PATH.is_file():
            return str(LICENSE_CA_PATH)
        return True

    def _read_local(self) -> tuple[str, dict[str, Any]]:
        if not LICENSE_PATH.is_file():
            raise ValueError("尚未激活")
        raw = json.loads(LICENSE_PATH.read_text(encoding="utf-8"))
        token = str(raw.get("token") or "")
        if not token:
            raise ValueError("尚未激活")
        return token, self._verify(token)

    def _save_token(self, token: str) -> None:
        atomic_json_write(LICENSE_PATH, {
            "token": token,
            "verified_at": datetime.now(timezone.utc).isoformat(),
        })

    def _decorate(self, result: dict[str, Any]) -> dict[str, Any]:
        """补上界面需要的分层信息。

        完整版（激活码 / 48 小时体验）开放全部模块；免费版按 FREE_MODULES
        开放工具，并按 FREE_DAILY_LIMITS 对限量功能扣服务器额度。这里只描述
        界面该显示什么，真正的拦截在后端中间件里。
        """
        valid = bool(result.get("valid"))
        result["tier"] = "full" if valid else "free"
        result["trial"] = bool(result.get("trial"))
        result["modules"] = list(ALL_MODULES if valid else FREE_MODULES)
        result["free_modules"] = list(FREE_MODULES)
        result["same_style_free_daily"] = SAME_STYLE_FREE_DAILY
        result["basic_video_free_daily"] = BASIC_VIDEO_FREE_DAILY
        result["upscale_free_daily"] = UPSCALE_FREE_DAILY
        result["video_replicate_free_daily"] = VIDEO_REPLICATE_FREE_DAILY
        # 前端据此切换文案：无免费版的包不会出现"永久免费 / 每天 2 次"这类承诺。
        result["free_tier"] = FREE_TIER_ENABLED
        return result

    def _claim_trial(self, machine_id: str) -> tuple[str, dict[str, Any]]:
        """全新电脑自动领取 48 小时全功能体验。

        发放记录在服务器（以 machine_id 为主键），所以重装软件、删本地文件都
        不会重新计时；服务器不可达时按 TRIAL_ATTEMPT_RETRY_SECONDS 退避重试。
        """
        server = self._server_url()
        if not server:
            self._trial_error = "尚未配置授权服务器地址"
            return "", {}
        with self._online_lock:
            if time.monotonic() < self._next_trial_attempt:
                return "", {}
            self._next_trial_attempt = time.monotonic() + TRIAL_ATTEMPT_RETRY_SECONDS
            try:
                response = requests.post(
                    f"{server}/api/v1/trial",
                    json={"machine_id": machine_id},
                    headers=self._request_headers(),
                    timeout=(5, 20),
                    verify=self._tls_verify(server),
                )
                if response.status_code >= 400:
                    try:
                        detail = response.json().get("detail")
                    except ValueError:
                        detail = response.text[:200]
                    self._trial_error = str(detail or "暂不可用")
                    return "", {}
                token = str(response.json().get("token") or "")
                payload = self._verify(token)
                self._save_token(token)
                _guard_remember_online(machine_id, token)
                self._remember_online_check(token)
                self._trial_error = ""
                return token, payload
            except requests.RequestException as exc:
                self._trial_error = f"无法连接授权服务器：{exc}"
            except Exception as exc:
                self._trial_error = str(exc)
            return "", {}

    @staticmethod
    def _token_digest(token: str) -> str:
        return hashlib.sha256(token.encode("utf-8")).hexdigest()

    def _remember_online_check(self, token: str, seconds: float | None = None) -> None:
        self._cached_status = None
        self._cached_token_digest = self._token_digest(token)
        self._next_online_check = time.monotonic() + (
            self._online_check_interval if seconds is None else max(1.0, float(seconds))
        )

    def _remember_offline_check(self, token: str, result: dict[str, Any] | None) -> None:
        """Cache the offline verdict for a few seconds only.

        服务器不可达时，如果每个请求都去撞一次连接超时，界面会卡到没法用。
        这里只缓存极短时间（TRANSIENT_RETRY_INTERVAL_SECONDS），服务器一恢复
        或离线窗口一关闭，下一次请求就会重新真正校验。

        失败结论（限流/拒绝/不可达且无宽限）也会被缓存，但缓存下来的是"未授权"
        结论本身，绝不会被当成"有效"；这样既堵住失败却报有效的漏洞，又不会把
        一次限流拖成每个请求都重试的持续限流。
        """
        self._cached_token_digest = self._token_digest(token)
        self._next_online_check = time.monotonic() + TRANSIENT_RETRY_INTERVAL_SECONDS
        self._cached_status = dict(result) if result else None

    def _cached_result(self, payload: dict[str, Any], *, enforced: bool) -> dict[str, Any]:
        if self._cached_status is not None:
            return dict(self._cached_status)
        return self._result(payload, enforced=enforced)

    def _result(self, payload: dict[str, Any], *, enforced: bool) -> dict[str, Any]:
        if payload.get("trial"):
            mode = "trial"
        elif payload.get("permanent"):
            mode = "permanent"
        else:
            mode = "monthly"
        return self._decorate({
            "enforced": enforced,
            "valid": True,
            "mode": mode,
            "trial": bool(payload.get("trial")),
            "machine_code": machine_fingerprint()[:16].upper(),
            "features": payload.get("features") or [],
            "expires_at": payload.get("expires_at"),
            "offline_until": payload.get("offline_until"),
            "server_url": self._server_url(),
            "offline": False,
            "error": "",
        })

    def status(self) -> dict[str, Any]:
        enforced = self.enforced()
        machine_id = machine_fingerprint()
        token, payload, problem = "", {}, ""
        try:
            token, payload = self._read_local()
        except Exception as exc:
            problem = str(exc)
        # 全新电脑（本地从没存过授权文件）自动领 48 小时全功能体验。已经有过
        # 授权文件的机器不再申请，免得把"月卡到期"误判成"新用户"。
        if not token and enforced and not LICENSE_PATH.is_file():
            token, payload = self._claim_trial(machine_id)
            problem = "" if token else (self._trial_error or problem)
        if not token:
            if not enforced:
                return self._decorate({
                    "enforced": False, "valid": True, "mode": "development",
                    "machine_code": machine_id[:16].upper(), "features": [PRODUCT],
                    "expires_at": None, "offline_until": None, "server_url": self._server_url(),
                    "error": "",
                })
            # 体验结束（或暂时连不上服务器）：落到免费版，基础生图/基础视频
            # 永久可用，一键同款每天限量，其余模块需要激活码。
            return self._decorate({
                "enforced": True, "valid": False, "mode": "free",
                "machine_code": machine_id[:16].upper(), "features": [],
                "expires_at": None, "offline_until": None, "server_url": self._server_url(),
                "error": problem,
            })

        # Keep old signed card/trial bindings when upgrading an existing install.
        # The displayed device ID and all new trials still use the v2 hardware ID.
        machine_id = str(payload.get("machine_id") or machine_id)

        server = self._server_url()
        if server:
            digest = self._token_digest(token)
            if digest == self._cached_token_digest and time.monotonic() < self._next_online_check:
                return self._cached_result(payload, enforced=enforced)
            # Every business request passes through the authorization middleware.
            # Merge concurrent checks and cache a successful signed verification so
            # 1-second job/project polling never becomes a remote verify storm.
            with self._online_lock:
                try:
                    token, payload = self._read_local()
                    digest = self._token_digest(token)
                    if digest == self._cached_token_digest and time.monotonic() < self._next_online_check:
                        return self._cached_result(payload, enforced=enforced)
                    response = requests.post(
                        f"{server}/api/v1/verify",
                        json={"token": token, "machine_id": machine_id},
                        headers=self._request_headers(),
                        timeout=(5, 20),
                        verify=self._tls_verify(server),
                    )
                    if response.status_code >= 400:
                        try:
                            detail = response.json().get("detail")
                        except ValueError:
                            detail = response.text[:200]
                        message = str(detail or "服务器拒绝了当前授权")
                        if response.status_code == 429 or response.status_code >= 500:
                            raise requests.RequestException(message)
                        raise ValueError(message)
                    refreshed = str(response.json().get("token") or "")
                    payload = self._verify(refreshed)
                    if refreshed != token:
                        self._save_token(refreshed)
                    self._remember_online_check(refreshed)
                    _guard_remember_online(machine_id, refreshed)
                except requests.RequestException as exc:
                    # 服务器不可达：只在服务器签名的离线窗口内、且系统时间没有被
                    # 回拨过，才允许继续使用；否则立即视为未授权。
                    grace = _guard_offline_grace(token, machine_id)
                    if grace.get("allowed"):
                        offline_result = self._result(payload, enforced=enforced)
                        offline_result["offline"] = True
                        offline_result["offline_until"] = grace.get("until")
                        self._remember_offline_check(token, offline_result)
                        return offline_result
                    denied = self._decorate({
                        "enforced": True, "valid": False, "mode": "free",
                        "machine_code": machine_fingerprint()[:16].upper(), "features": [],
                        "expires_at": payload.get("expires_at"),
                        "offline_until": grace.get("until"),
                        "server_url": self._server_url(),
                        "offline": False,
                        "error": f"无法连接授权服务器：{grace.get('reason') or exc}",
                    })
                    self._remember_offline_check(token, denied)
                    return denied
                except Exception as exc:
                    if enforced:
                        denied = self._decorate({
                            "enforced": True, "valid": False, "mode": "free",
                            "machine_code": machine_fingerprint()[:16].upper(), "features": [],
                            "expires_at": payload.get("expires_at"), "offline_until": payload.get("offline_until"),
                            "server_url": self._server_url(),
                            "offline": False,
                            "error": str(exc),
                        })
                        self._remember_offline_check(token, denied)
                        return denied
        return self._result(payload, enforced=enforced)

    def activate(self, code: str) -> dict[str, Any]:
        server = self._server_url()
        if not server:
            raise RuntimeError("尚未配置授权服务器地址")
        response = requests.post(
            f"{server}/api/v1/activate",
            json={"code": code.strip().upper(), "machine_id": machine_fingerprint(), "product": PRODUCT},
            headers=self._request_headers(),
            timeout=(5, 30),
            verify=self._tls_verify(server),
        )
        if response.status_code == 409 and legacy_machine_fingerprint() != machine_fingerprint():
            # A previously sold card can be re-entered after an app reinstall.
            # The server must confirm that the SAME code was bound to this legacy
            # ID; codes bound to another v2 device remain rejected.
            response = requests.post(
                f"{server}/api/v1/activate",
                json={"code": code.strip().upper(), "machine_id": legacy_machine_fingerprint(), "product": PRODUCT},
                headers=self._request_headers(),
                timeout=(5, 30), verify=self._tls_verify(server),
            )
        if response.status_code >= 400:
            try:
                detail = response.json().get("detail")
            except ValueError:
                detail = response.text[:200]
            raise RuntimeError(str(detail or "激活失败"))
        token = str(response.json().get("token") or "")
        payload = self._verify(token)
        self._save_token(token)
        _guard_remember_online(str(payload.get("machine_id") or machine_fingerprint()), token)
        with self._online_lock:
            self._remember_online_check(token)
        result = self._result(payload, enforced=self.enforced())
        result["license_id"] = payload.get("license_id")
        return result

    def announcement(self) -> dict[str, Any]:
        """Read the public global announcement from the existing license server.

        This must never affect startup or licensing. Older servers and temporary
        network failures simply produce an unavailable, disabled result.
        """
        fallback = {
            "available": False, "enabled": False, "revision": 0,
            "title": "", "body": "", "download_url": "",
            "latest_version": "", "published_at": None,
        }
        server = self._server_url()
        if not server:
            return fallback
        try:
            response = requests.get(
                f"{server}/api/v1/announcement",
                headers=self._request_headers(),
                timeout=(3, 8),
                verify=self._tls_verify(server),
            )
            if response.status_code >= 400:
                return fallback
            raw = response.json()
            if not isinstance(raw, dict):
                return fallback
            download_url = str(raw.get("download_url") or "")[:500]
            if download_url and not download_url.lower().startswith("https://"):
                download_url = ""
            return {
                "available": True,
                "enabled": bool(raw.get("enabled")),
                "revision": max(0, int(raw.get("revision") or 0)),
                "title": str(raw.get("title") or "")[:120],
                "body": str(raw.get("body") or "")[:8000],
                "download_url": download_url,
                "latest_version": str(raw.get("latest_version") or "")[:32],
                "published_at": str(raw.get("published_at") or "") or None,
            }
        except (requests.RequestException, ValueError, TypeError):
            return fallback

    def free_quota(self, feature: str = "same_style", *, refresh: bool = False) -> dict[str, Any]:
        """免费版每日额度（只读，用于界面上的 "2/2" 角标）。

        结果缓存 QUOTA_CACHE_SECONDS 秒；服务器不可达时返回的只是界面占位值，
        真正扣减以 consume_free_quota 的服务器答复为准。
        """
        fallback = {
            "feature": feature, "used": 0, "limit": int(FREE_DAILY_LIMITS.get(feature, 0)),
            "remaining": int(FREE_DAILY_LIMITS.get(feature, 0)), "reset_at": None, "online": False,
        }
        server = self._server_url()
        if not server:
            return fallback
        with self._online_lock:
            cached = self._quota_cache.get(feature)
            if not refresh and cached is not None and time.monotonic() < self._quota_next_check.get(feature, 0.0):
                return dict(cached)
            try:
                response = requests.get(
                    f"{server}/api/v1/quota",
                    params={"machine_id": machine_fingerprint(), "feature": feature},
                    headers=self._request_headers(),
                    timeout=(5, 15),
                    verify=self._tls_verify(server),
                )
                if response.status_code >= 400:
                    raise requests.RequestException(response.text[:200])
                data = response.json()
                data["online"] = True
                self._quota_cache[feature] = dict(data)
                self._quota_next_check[feature] = time.monotonic() + QUOTA_CACHE_SECONDS
                return dict(data)
            except Exception:
                self._quota_cache.pop(feature, None)
                self._quota_next_check[feature] = time.monotonic() + TRANSIENT_RETRY_INTERVAL_SECONDS
                return fallback

    def consume_free_quota(self, feature: str = "same_style") -> dict[str, Any]:
        """免费版扣一次额度。服务器拒绝时抛 RuntimeError，由调用方转成业务错误。

        免费额度必须联网校验：这是免费版唯一的用量限制，本地计数一删就没了。
        """
        server = self._server_url()
        if not server:
            raise RuntimeError("免费额度需要联网校验，请检查网络后重试")
        response = requests.post(
            f"{server}/api/v1/quota/consume",
            json={"machine_id": machine_fingerprint(), "feature": feature},
            headers=self._request_headers(),
            timeout=(5, 20),
            verify=self._tls_verify(server),
        )
        with self._online_lock:
            # 扣减成功后把所有 feature 的缓存作废（下一次界面查询会重新问服务器）
            self._quota_cache.clear()
            self._quota_next_check.clear()
        if response.status_code >= 400:
            try:
                detail = response.json().get("detail")
            except ValueError:
                detail = response.text[:200]
            raise RuntimeError(str(detail or "免费额度校验失败"))
        data = response.json()
        data["online"] = True
        return data


license_manager = LicenseManager()
