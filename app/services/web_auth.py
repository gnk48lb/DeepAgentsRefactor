"""网页登录认证服务：一次性登录码、会话校验、撤销与进程内限速 (所在层: L5)

只存 (platform, raw_id)，当前 platform 恒为 "qq"；每次请求用 resolve_platform_user(raw_id) 现算身份并查 users.blocked。
不新增 user_id 格式，不改 Identity / resolve_platform_user / RequestContext。
日志只记 _id8，严禁记录登录码、token、哈希或完整 raw_id。
"""

import hashlib
import logging
import math
import re
import secrets
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Literal

from app.infra import session_store, web_store
from app.utils.identity import OWNER_USER_ID, Identity, resolve_platform_user

logger = logging.getLogger(__name__)

PLATFORM_QQ = "qq"
CODE_ALPHABET = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"  # Crockford Base32（不含 I / L / O / U）
_CODE_ALPHABET_SET = frozenset(CODE_ALPHABET)
CODE_LENGTH = 8
CODE_TTL_SECONDS = 5 * 60
SESSION_TTL_SECONDS = 30 * 24 * 60 * 60

RATE_WINDOW_SECONDS = 10 * 60
RATE_MAX_IP_FAILURES = 5
RATE_MAX_GLOBAL_FAILURES = 300
RATE_COOLDOWN_SECONDS = 10 * 60
_RATE_MAX_TRACKED_IPS = 10_000

_SEPARATORS_RE = re.compile(r"[\s-]+")

Role = Literal["owner", "member"]
AuthStatus = Literal["ok", "unauthorized", "forbidden"]


@dataclass(frozen=True)
class LoginResult:
    token: str
    role: Role
    max_age: int


@dataclass(frozen=True)
class SessionAuth:
    status: AuthStatus
    role: Role | None = None


def _id8(raw_id: str) -> str:
    """日志脱敏口径与 chat_service._id8 一致：owner / cli / cli-… 原样，QQ openid 只留前 8 位。"""
    return raw_id if raw_id in (OWNER_USER_ID, "cli") or raw_id.startswith("cli-") else raw_id[:8]


def is_cli_raw_id(raw_id: str) -> bool:
    return isinstance(raw_id, str) and (raw_id == "cli" or raw_id.startswith("cli-"))


def hash_secret(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def generate_login_code() -> str:
    return "".join(secrets.choice(CODE_ALPHABET) for _ in range(CODE_LENGTH))


def generate_session_token() -> str:
    return secrets.token_urlsafe(32)  # 256-bit 随机令牌


def format_code(code: str) -> str:
    return f"{code[:4]}-{code[4:]}"


def normalize_code(raw: str) -> str | None:
    """忽略大小写、连字符与空白；校验长度与去歧义字母表，非法返回 None。"""
    if not isinstance(raw, str):
        return None
    cleaned = _SEPARATORS_RE.sub("", raw).upper()
    if len(cleaned) != CODE_LENGTH:
        return None
    if not all(ch in _CODE_ALPHABET_SET for ch in cleaned):
        return None
    return cleaned


def _role_of(is_owner: bool) -> Role:
    return "owner" if is_owner else "member"


def issue_login_code(raw_id: str, *, now: float | None = None) -> str:
    """为 QQ 平台用户签发一次性 8 位登录码，返回展示串 XXXX-XXXX（库里只存 SHA-256 哈希）。"""
    if is_cli_raw_id(raw_id):
        raise ValueError("CLI 身份不支持签发网页登录码")
    resolve_platform_user(raw_id)
    ts = time.time() if now is None else float(now)
    code = generate_login_code()
    web_store.get_web_store().create_login_code(
        hash_secret(code),
        PLATFORM_QQ,
        raw_id,
        created_at=ts,
        expires_at=ts + CODE_TTL_SECONDS,
    )
    logger.info(f"[web_auth] 已签发网页登录码 uid={_id8(raw_id)}")
    return format_code(code)


def redeem_login_code(raw_code: str, *, now: float | None = None) -> LoginResult | None:
    """兑换一次性登录码并创建 30 天固定过期会话。

    失败（格式非法 / 不存在 / 过期 / 已用 / 非 qq / raw_id 非法 / 已被封禁）一律返回 None，
    由 HTTP 层统一返回 401，不区分失败原因。
    """
    ts = time.time() if now is None else float(now)
    store = web_store.get_web_store()
    store.purge_expired(ts)

    code = normalize_code(raw_code)
    if code is None:
        return None
    consumed = store.consume_login_code(hash_secret(code), now=ts)
    if consumed is None:
        return None
    platform, raw_id = consumed
    if platform != PLATFORM_QQ:
        logger.warning(f"[web_auth] 拒绝非 qq 平台的登录码行 platform={platform!r:.16}")
        return None
    try:
        identity = resolve_platform_user(raw_id)
    except ValueError:
        logger.warning("[web_auth] 登录码对应的平台 ID 格式不合法，已拒绝")
        return None
    user = session_store.get_store().get_user(identity.user_id)
    if user is not None and user.blocked and not identity.is_owner:
        logger.info(f"[web_auth] 已封禁用户尝试兑换登录码，已拒绝 uid={_id8(raw_id)}")
        return None

    token = generate_session_token()
    store.create_session(
        hash_secret(token),
        PLATFORM_QQ,
        raw_id,
        created_at=ts,
        expires_at=ts + SESSION_TTL_SECONDS,
    )
    role = _role_of(identity.is_owner)
    logger.info(f"[web_auth] 网页登录成功 uid={_id8(raw_id)} role={role}")
    return LoginResult(token=token, role=role, max_age=SESSION_TTL_SECONDS)


def authenticate_identity(token: str | None, *, now: float | None = None) -> tuple[SessionAuth, Identity | None]:
    """按固定顺序校验网页会话 token 并返回 (SessionAuth, Identity | None)。

    顺序：1) 非空串；2) 查哈希；3) 未过期（过期则删）；4) platform == "qq"；
    5) resolve_platform_user(raw_id)（抛异常则删会话并返回 401）；
    6) users.blocked 且非 owner 返回 403；7) 现算 role 并返回 Identity。
    """
    if not isinstance(token, str) or not token:
        return SessionAuth("unauthorized"), None
    ts = time.time() if now is None else float(now)
    store = web_store.get_web_store()
    sess = store.get_session(hash_secret(token))
    if sess is None:
        return SessionAuth("unauthorized"), None
    if sess.expires_at <= ts:
        store.delete_session(sess.token_hash)
        return SessionAuth("unauthorized"), None
    if sess.platform != PLATFORM_QQ:
        logger.warning(f"[web_auth] 拒绝非 qq 平台的会话行 platform={sess.platform!r:.16}")
        return SessionAuth("unauthorized"), None
    try:
        identity = resolve_platform_user(sess.raw_id)
    except ValueError:
        store.delete_session(sess.token_hash)
        logger.warning("[web_auth] 会话对应的平台 ID 格式不合法，已删除会话")
        return SessionAuth("unauthorized"), None
    user = session_store.get_store().get_user(identity.user_id)
    if user is not None and user.blocked and not identity.is_owner:
        return SessionAuth("forbidden"), None
    return SessionAuth("ok", role=_role_of(identity.is_owner)), identity


def authenticate_session(token: str | None, *, now: float | None = None) -> SessionAuth:
    """按固定顺序校验网页会话 token（只返回脱敏后的 SessionAuth，不返回 Identity）。"""
    return authenticate_identity(token, now=now)[0]


def logout_session(token: str | None) -> None:
    """退出登录：按哈希删除会话，幂等。"""
    if not isinstance(token, str) or not token:
        return
    web_store.get_web_store().delete_session(hash_secret(token))


def revoke_user_sessions(raw_id: str) -> int:
    """撤销指定 QQ 身份的全部网页会话（/web off）。"""
    deleted = web_store.get_web_store().delete_sessions_for_identity(PLATFORM_QQ, raw_id)
    logger.info(f"[web_auth] 已撤销用户网页会话 uid={_id8(raw_id)} count={deleted}")
    return deleted


def purge_expired(*, now: float | None = None) -> tuple[int, int]:
    """清理过期的登录码与会话行。"""
    ts = time.time() if now is None else float(now)
    return web_store.get_web_store().purge_expired(ts)


class LoginRateLimiter:
    """进程内登录失败限速器（线程安全）：单 IP 5 次 / 10 分钟、全局 300 次 / 10 分钟触发冷却。"""

    def __init__(
        self,
        *,
        window_seconds: float = RATE_WINDOW_SECONDS,
        max_ip_failures: int = RATE_MAX_IP_FAILURES,
        max_global_failures: int = RATE_MAX_GLOBAL_FAILURES,
        cooldown_seconds: float = RATE_COOLDOWN_SECONDS,
        max_tracked_ips: int = _RATE_MAX_TRACKED_IPS,
    ) -> None:
        self._window = float(window_seconds)
        self._max_ip = int(max_ip_failures)
        self._max_global = int(max_global_failures)
        self._cooldown = float(cooldown_seconds)
        self._max_ips = max(1, int(max_tracked_ips))
        self._lock = threading.Lock()
        self._ip_failures: dict[str, deque[float]] = {}
        self._ip_cooldown_until: dict[str, float] = {}
        self._global_failures: deque[float] = deque()
        self._global_cooldown_until: float = 0.0

    def _prune_locked(self, ts: float) -> None:
        cutoff = ts - self._window
        while self._global_failures and self._global_failures[0] <= cutoff:
            self._global_failures.popleft()
        if self._global_cooldown_until <= ts:
            self._global_cooldown_until = 0.0

        stale_ips: list[str] = []
        for ip, q in self._ip_failures.items():
            while q and q[0] <= cutoff:
                q.popleft()
            if not q and self._ip_cooldown_until.get(ip, 0.0) <= ts:
                stale_ips.append(ip)
        for ip in stale_ips:
            self._ip_failures.pop(ip, None)
            self._ip_cooldown_until.pop(ip, None)

        expired_cooldowns = [ip for ip, until in self._ip_cooldown_until.items() if until <= ts]
        for ip in expired_cooldowns:
            self._ip_cooldown_until.pop(ip, None)

    def check(self, ip: str, *, now: float | None = None) -> int | None:
        """若当前处于冷却期，返回建议 Retry-After 秒数（≥1）；否则返回 None。"""
        ts = time.monotonic() if now is None else float(now)
        with self._lock:
            self._prune_locked(ts)
            until = max(self._global_cooldown_until, self._ip_cooldown_until.get(ip, 0.0))
            if until > ts:
                return max(1, math.ceil(until - ts))
            return None

    def record_failure(self, ip: str, *, now: float | None = None) -> None:
        ts = time.monotonic() if now is None else float(now)
        with self._lock:
            self._prune_locked(ts)
            self._global_failures.append(ts)
            if len(self._global_failures) >= self._max_global:
                self._global_cooldown_until = ts + self._cooldown

            q = self._ip_failures.get(ip)
            if q is None:
                if len(self._ip_failures) >= self._max_ips:
                    oldest_ip = next(iter(self._ip_failures))
                    self._ip_failures.pop(oldest_ip, None)
                    self._ip_cooldown_until.pop(oldest_ip, None)
                q = deque()
                self._ip_failures[ip] = q
            q.append(ts)
            if len(q) >= self._max_ip:
                self._ip_cooldown_until[ip] = ts + self._cooldown

    def record_success(self, ip: str) -> None:
        """成功登录清除该 IP 的失败计数与冷却，不影响全局计数。"""
        with self._lock:
            self._ip_failures.pop(ip, None)
            self._ip_cooldown_until.pop(ip, None)
