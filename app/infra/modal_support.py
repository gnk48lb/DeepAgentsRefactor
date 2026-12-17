"""Modal 沙箱的公共工具：脱敏、失败解释、审计日志 (所在层: L1)"""

import hashlib
import json
import logging
import logging.handlers
import os
import re
import threading
import time
from typing import Any

from app import config

logger = logging.getLogger(__name__)

# 传给沙箱的环境变量只有这四项；绝不放任何凭证
_ENV_WHITELIST = {
    "PYTHONUNBUFFERED": "1",
    "PYTHONIOENCODING": "utf-8",
    "LANG": "C.UTF-8",
    "HOME": "/work",
}


# 给模型 / member 看的文案：通用、不泄露基础设施细节
_MSG_UNAVAILABLE = "云端代码沙箱暂时不可用，请稍后再试"


_MSG_TOTAL_BUSY = "云端代码沙箱现在比较繁忙，请稍后再试"


_MSG_OWNER_DENIED = "云端沙箱仅供成员使用"


_MSG_NO_IDENTITY = "无法确定当前用户，已拒绝使用云端沙箱"


def _msg_user_cap(n: int) -> str:
    return f"你同时运行的代码沙箱已达上限（{n} 个），请等当前任务结束后再试"


# 形如 ak-… / as-…（后面跟 10 个以上字母数字）的令牌形状，以及 MODAL_TOKEN_ID/SECRET = 值
_TOKEN_SHAPE_RE = re.compile(r"\b(?:ak|as)-[A-Za-z0-9]{10,}")


_TOKEN_ASSIGN_RE = re.compile(r"MODAL_TOKEN_(?:ID|SECRET)\s*[=:]\s*\S+")


def _redact(text: Any) -> str:
    """把令牌形状替换成 ***。它不需要读取令牌值本身；所有写进日志 / 控制台 / 返回值的异常文本都先过它。"""
    try:
        s = str(text)
    except Exception:
        s = f"<{type(text).__name__}>"
    s = _TOKEN_ASSIGN_RE.sub("MODAL_TOKEN_***=***", s)
    return _TOKEN_SHAPE_RE.sub("***", s)


def redact(text: Any) -> str:
    """公开版的脱敏（构建 / 管理脚本打印异常前用）。"""
    return _redact(text)


def sandbox_create_kwargs(
    modal_mod: Any,
    app: Any,
    *,
    tags: dict,
    image_name: str | None = None,
    timeout: int | None = None,
    idle_timeout: int | None = None,
) -> dict:
    """Sandbox.create 的关键字参数（除入口命令 'sleep infinity' 外）：运行时、镜像验收脚本、真机验收脚本共用这一份，
    保证“验收时用的创建参数”就是“运行时用的创建参数”。不挂 secrets / volumes / 端口 / pty，环境变量只有四项白名单。"""
    return dict(
        app=app,
        image=modal_mod.Image.from_name(image_name or config.MODAL_IMAGE_NAME),
        env=dict(_ENV_WHITELIST),
        timeout=timeout if timeout is not None else config.MODAL_MAX_LIFETIME_SECONDS,
        idle_timeout=idle_timeout if idle_timeout is not None else config.MODAL_IDLE_TIMEOUT_SECONDS,
        workdir="/work",
        cpu=(config.MODAL_CPU_REQUEST, config.MODAL_CPU_LIMIT),
        memory=(config.MODAL_MEMORY_MB_REQUEST, config.MODAL_MEMORY_MB_LIMIT),
        block_network=config.MODAL_BLOCK_NETWORK,
        tags=dict(tags),
    )


def _safe_text(exc: BaseException, limit: int = 200) -> str:
    return _redact(f"{type(exc).__name__}: {exc}")[:limit]


def _deepest_cause(exc: BaseException) -> BaseException:
    """沿 __cause__ / __context__ 链找出最底层的那个异常。"""
    best: BaseException = exc
    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        nxt = cur.__cause__ or cur.__context__
        if nxt is None:
            break
        best = nxt
        cur = nxt
    return best


def root_cause(exc: BaseException, limit: int = 300) -> str:
    """最底层原因的一行文本（脱敏、截断）。

    Modal SDK 把建通道失败包装成 "Could not connect to the Modal server."，真正的原因（缺 python-socks、
    DNS 失败、TLS 失败）在 __cause__ 里。运营者看到的应该是真原因，不是包装层。
    """
    best = _deepest_cause(exc)
    return _redact(f"{type(best).__name__}: {best}")[:limit]


def explain(exc: BaseException, limit: int = 300) -> str:
    """脚本用的一行失败说明：包装层文案 + 真原因（真因藏在 __cause__ 链里时才附上）。已脱敏。"""
    top = _redact(f"{type(exc).__name__}: {exc}")[:limit]
    if _deepest_cause(exc) is exc:
        return top
    return f"{top}（真原因：{root_cause(exc, limit)}）"


def _proxy_support_missing(exc: BaseException) -> bool:
    """判断失败是不是“系统代理已启用但缺 gRPC 代理支持包”造成的。

    Modal 走系统代理时需要 python-socks（modal[api-proxy-support]）；缺了它时 SDK 会把 ImportError
    包成 ConnectionError("Could not connect to the Modal server.")，只有沿 __cause__ 链才看得到。
    """
    cur: BaseException | None = exc
    seen: set[int] = set()
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        try:
            text = str(cur)
        except Exception:
            text = ""
        if "python-socks" in text or "python_socks" in text:
            return True
        cur = cur.__cause__ or cur.__context__
    return False


def _uhash(user_id: Any) -> str:
    return hashlib.sha256(str(user_id).encode("utf-8")).hexdigest()[:12]


def _shash(session_id: Any) -> str:
    return hashlib.sha256(str(session_id).encode("utf-8")).hexdigest()[:8]


def _console(message: str) -> None:
    """给运营者看的提示（脱敏；不含明文用户 / 会话 ID），记一条 WARNING。
    不带 exc_info：栈里的异常正文不经过 _redact，带上会把令牌形状漏进日志。"""
    try:
        logger.warning(_redact(message))
    except Exception:
        pass


_AUDIT_FIELD_CHARS = 500  # 命令 / 代码截断到 500 字符；其余字符串字段同样封顶


_audit_lock = threading.Lock()


_audit_logger: logging.Logger | None = None


_audit_disabled = False


_audit_warned = False


def _get_audit_logger() -> logging.Logger | None:
    """惰性创建审计 logger（第一次写才建目录与 handler）；创建失败就关掉审计并只提示一次。"""
    global _audit_logger, _audit_disabled, _audit_warned
    with _audit_lock:
        if _audit_disabled:
            return None
        if _audit_logger is not None:
            return _audit_logger
        try:
            path = config.MODAL_AUDIT_LOG
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            handler = logging.handlers.RotatingFileHandler(
                path, maxBytes=5 * 1024 * 1024, backupCount=3, encoding="utf-8"
            )
            handler.setFormatter(logging.Formatter("%(message)s"))
            handler.handleError = lambda record: None  # 写入失败也不能吵到别人
            logger = logging.getLogger("gnk48.modal_audit")
            logger.propagate = False
            logger.setLevel(logging.INFO)
            for old in list(logger.handlers):
                logger.removeHandler(old)
            logger.addHandler(handler)
            _audit_logger = logger
            return logger
        except Exception as e:
            _audit_disabled = True
            if not _audit_warned:
                _audit_warned = True
                _console(f"⚠️ [modal] 审计日志不可用，已关闭（非致命）: {_safe_text(e)}")
            return None


def _reset_audit() -> None:
    """关闭并重置审计 handler：下一次写审计会按当时的 config.MODAL_AUDIT_LOG 重新创建。"""
    global _audit_logger, _audit_disabled, _audit_warned
    with _audit_lock:
        logger = logging.getLogger("gnk48.modal_audit")
        for handler in list(logger.handlers):
            try:
                handler.close()
            except Exception:
                pass
            logger.removeHandler(handler)
        _audit_logger = None
        _audit_disabled = False
        _audit_warned = False


def _audit(event: str, user_id: Any = None, session_id: Any = None, **fields: Any) -> None:
    """一行一个 JSON：{ts, event, u, s, ...}。u / s 是哈希；绝不记录输出内容、环境变量、令牌、明文 ID。绝不抛异常。"""
    try:
        logger = _get_audit_logger()
        if logger is None:
            return
        record: dict[str, Any] = {
            "ts": round(time.time(), 3),
            "event": event,
            "u": _uhash(user_id) if user_id else "",
            "s": _shash(session_id) if session_id else "",
        }
        for key, value in fields.items():
            if isinstance(value, str):
                value = _redact(value)[:_AUDIT_FIELD_CHARS]
            record[key] = value
        logger.info(json.dumps(record, ensure_ascii=False, default=str))
    except Exception:
        pass


class _CreateTimeout(Exception):
    """创建沙箱超过 MODAL_STARTUP_TIMEOUT_SECONDS。"""


def _modal_exc(modal_mod: Any, name: str) -> type | None:
    """取 modal.exception 里的异常类（modal 的 ConnectionError / TimeoutError 与内建同名，必须经这里取，不能裸写）。"""
    cls = getattr(getattr(modal_mod, "exception", None), name, None)
    return cls if isinstance(cls, type) else None


def _is_modal_exc(exc: BaseException, modal_mod: Any, *names: str) -> bool:
    for name in names:
        cls = _modal_exc(modal_mod, name)
        if cls is not None and isinstance(exc, cls):
            return True
    return False


def _describe_failure(exc: BaseException, modal_mod: Any) -> tuple[str, str]:
    """创建沙箱失败的原因分类：返回 (类别, 给运营者看的中文文案)。文案已脱敏。"""
    if _is_modal_exc(exc, modal_mod, "NotFoundError"):
        return "image_missing", "镜像可能没有发布，请运行 scripts/build_modal_image.py（可加 --check-only 检查）"
    if _is_modal_exc(exc, modal_mod, "AuthError"):
        return "auth", "凭证无效或已过期，请检查 .env 里的 Modal 令牌"
    if _is_modal_exc(exc, modal_mod, "ResourceExhaustedError"):
        return "quota", "Modal 资源或额度不足"
    if _proxy_support_missing(exc):
        return "proxy", (
            "系统代理已启用，但缺少 Modal 走代理所需的 python-socks："
            "请安装 modal[api-proxy-support]，或在 .env 里设 MODAL_DISABLE_API_PROXY=1 改为直连"
        )
    if isinstance(exc, _CreateTimeout) or _is_modal_exc(
        exc, modal_mod, "ConnectionError", "ServiceError", "TimeoutError"
    ):
        return "network", "连不上 Modal（网络、服务异常或创建超时）"
    return "other", _safe_text(exc)


class _Latch:
    """倒计数门闩：所有读流线程收尾后放行，用一次 wait(timeout) 给整体限时。"""

    def __init__(self, count: int):
        self._count = count
        self._lock = threading.Lock()
        self._event = threading.Event()
        if count <= 0:
            self._event.set()

    def count_down(self) -> None:
        with self._lock:
            self._count -= 1
            if self._count <= 0:
                self._event.set()

    def wait(self, timeout: float) -> bool:
        return self._event.wait(timeout)
