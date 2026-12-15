"""Modal 云端代码沙箱（member 的 CodeAgent 用） (所在层: L1)

契约与分层规则：
  - desktop 形态：owner 的 CodeAgent 用本机 Docker 沙箱（app/infra/sandbox.py），member 的 CodeAgent 用本模块的 Modal 沙箱，
    两条路径完全分开：本模块不引用本机沙箱的任何入口，也不触碰宿主机命令；owner 在这里一律被拒绝。
    cloud 形态（config.is_cloud_mode()）：没有本机 Docker 路径，owner 与普通租户一样按 (owner, session_id) 取沙箱；
    其余的失败即关闭（没有上下文、非法 user_id、空 session_id）照旧。
  - 复用 app.infra.sandbox 里的纯数据 / 工具类（RunResult、OutputsResult、SandboxImage、StreamingBuffer、SandboxUnavailable）。
  - `modal` 只在 load_modal() 里惰性导入：没装 modal、没有令牌时，全部 app 模块照样能被导入。
  - 令牌只由 modal SDK 自己从环境变量读取；本模块只看 config.MODAL_TOKENS_PRESENT（布尔），
    绝不读取、保存、打印、记录令牌值；所有写进日志 / 控制台 / 返回值的异常文本都先过 _redact()。
  - 所有 Modal 调用都是阻塞的：调用方必须在线程里用（异步路径一律 asyncio.to_thread）。
  - 时间：整个文件只允许 clock= 参数的默认值与审计的 ts 字段直接读系统时钟；等待一律用 Event / join。

结构：ModalSandbox（一个 (用户, 会话) 的沙箱）< ModalSandboxPool（上限、驱逐、熔断）< ModalRoutedSandbox（按请求上下文路由）。
"""

import atexit
import importlib.metadata
import importlib.util
import posixpath
import re
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

from deepagents.backends.protocol import (
    ExecuteResponse,
    FileDownloadResponse,
    FileUploadResponse,
)
from deepagents.backends.sandbox import BaseSandbox

from app import config
from app.infra.modal_box import (  # noqa: F401  re-export：旧名字仍可从 modal_sandbox 取到
    _EXEC_GRACE_SECONDS,
    _HEALTH_TIMEOUT,
    _HELPER_EXEC_TIMEOUT,
    _IMAGE_EXTS,
    _KILL_TIMEOUT,
    _MAX_CODE_BYTES,
    _MAX_IMAGE_PIXELS,
    _MAX_OUTPUT_ENTRIES,
    _MAX_UPLOAD_BYTES,
    _MSG_CLOSED,
    _MSG_DEAD,
    _MSG_INTERRUPTED,
    _MSG_OVERFLOW,
    _MSG_REBUILT,
    _READER_JOIN_SECONDS,
    _STREAM_HARD_CAP_BYTES,
    ModalSandbox,
    _decode_lines,
    _fs_error_code,
    _kill_script,
    _kill_wrapper_trees,
    _Run,
)
from app.infra.modal_support import (  # noqa: F401  re-export：旧名字仍可从 modal_sandbox 取到（审计三件套除外：它们会被 global 重绑，不 re-export）
    _AUDIT_FIELD_CHARS,
    _ENV_WHITELIST,
    _MSG_NO_IDENTITY,
    _MSG_OWNER_DENIED,
    _MSG_TOTAL_BUSY,
    _MSG_UNAVAILABLE,
    _TOKEN_ASSIGN_RE,
    _TOKEN_SHAPE_RE,
    _audit,
    _audit_lock,
    _console,
    _CreateTimeout,
    _deepest_cause,
    _describe_failure,
    _get_audit_logger,
    _is_modal_exc,
    _Latch,
    _modal_exc,
    _msg_user_cap,
    _proxy_support_missing,
    _redact,
    _reset_audit,
    _safe_text,
    _shash,
    _uhash,
    explain,
    redact,
    root_cause,
    sandbox_create_kwargs,
)
from app.infra.sandbox import (
    OutputsResult,
    RunResult,
    SandboxUnavailable,
)
from app.utils.context import get_request_context
from app.utils.identity import OWNER_USER_ID, validate_user_id

# ══════════════════════════════════════════════════════════════════════════════
# 常量与文案
# ══════════════════════════════════════════════════════════════════════════════


_BREAKER_THRESHOLD = 3
_BREAKER_OPEN_SECONDS = 60


# ══════════════════════════════════════════════════════════════════════════════
# 脱敏与哈希
# ══════════════════════════════════════════════════════════════════════════════


# ══════════════════════════════════════════════════════════════════════════════
# 审计日志
# ══════════════════════════════════════════════════════════════════════════════


# ══════════════════════════════════════════════════════════════════════════════
# 异常分类（给运营者看的文案）
# ══════════════════════════════════════════════════════════════════════════════


# ══════════════════════════════════════════════════════════════════════════════
# 软杀：只杀我们自己的命令包装进程及其后代
# ══════════════════════════════════════════════════════════════════════════════


# ══════════════════════════════════════════════════════════════════════════════
# 小工具
# ══════════════════════════════════════════════════════════════════════════════


# ══════════════════════════════════════════════════════════════════════════════
# ModalSandbox：一个 (用户, 会话) 的沙箱
# ══════════════════════════════════════════════════════════════════════════════


# ══════════════════════════════════════════════════════════════════════════════
# ModalSandboxPool：上限、驱逐、熔断
# ══════════════════════════════════════════════════════════════════════════════


class _Entry:
    __slots__ = ("sandbox", "busy", "last_used")

    def __init__(self, sandbox: ModalSandbox, now: float):
        self.sandbox = sandbox
        self.busy = 0
        self.last_used = now


class ModalSandboxPool:
    """(user_id, session_id) -> ModalSandbox。池锁绝不跨网络调用持有（终止、创建、健康检查都在锁外）。"""

    def __init__(self, modal_mod: Any, *, clock: Callable[[], float] = time.monotonic):
        self._modal = modal_mod
        self._clock = clock
        self._lock = threading.Lock()
        self._entries: dict[tuple[str, str], _Entry] = {}
        self._closing = False
        self._app: Any = None
        self._app_lock = threading.Lock()
        self._breaker_lock = threading.Lock()
        self._fail_count = 0
        self._open_until: float | None = None
        self._probing = False

    # ── 租用 ─────────────────────────────────────────────────────────────────

    @contextmanager
    def lease(self, user_id: str, session_id: str, *, create: bool = True) -> Iterator[ModalSandbox | None]:
        """唯一的取用方式：租用期间条目的 busy 计数 +1，不会被驱逐。create=False 时条目不存在就交出 None。"""
        entry = self._acquire(user_id, session_id, create)
        try:
            yield entry.sandbox if entry is not None else None
        finally:
            if entry is not None:
                with self._lock:
                    entry.busy -= 1
                    entry.last_used = self._clock()

    def _acquire(self, user_id: str, session_id: str, create: bool) -> _Entry | None:
        to_close: list[tuple[_Entry, str]] = []
        try:
            with self._lock:
                if self._closing:
                    raise SandboxUnavailable(_MSG_UNAVAILABLE)
                key = (user_id, session_id)
                entry = self._entries.get(key)
                if entry is None:
                    if not create:
                        return None
                    now = self._clock()
                    # 先剪掉已死且不在租用的条目，以及早该被 Modal 回收的空闲条目
                    stale_after = config.MODAL_IDLE_TIMEOUT_SECONDS + 60
                    for k in [
                        k
                        for k, e in self._entries.items()
                        if e.busy == 0 and (e.sandbox.dead or now - e.last_used > stale_after)
                    ]:
                        to_close.append((self._entries.pop(k), "evict"))
                    # 每用户上限：从这个用户自己的空闲条目里驱逐最久没用的
                    while sum(1 for k in self._entries if k[0] == user_id) >= config.MODAL_MAX_SANDBOXES_PER_USER:
                        victim = self._oldest_idle(lambda k: k[0] == user_id)
                        if victim is None:
                            _audit("reject", user_id, session_id, reason="cap_user")
                            raise SandboxUnavailable(_msg_user_cap(config.MODAL_MAX_SANDBOXES_PER_USER))
                        to_close.append((self._entries.pop(victim), "evict"))
                    # 全局上限：从所有用户的空闲条目里驱逐
                    while len(self._entries) >= config.MODAL_MAX_SANDBOXES_TOTAL:
                        victim = self._oldest_idle(lambda k: True)
                        if victim is None:
                            _audit("reject", user_id, session_id, reason="cap_total")
                            raise SandboxUnavailable(_MSG_TOTAL_BUSY)
                        to_close.append((self._entries.pop(victim), "evict"))
                    entry = _Entry(ModalSandbox(self, user_id, session_id), now)
                    self._entries[key] = entry
                entry.busy += 1
                entry.last_used = self._clock()
                return entry
        finally:
            for victim_entry, reason in to_close:  # 被摘掉的条目在池锁之外终止
                victim_entry.sandbox.close(reason)

    def _oldest_idle(self, match: Callable[[tuple[str, str]], bool]) -> tuple[str, str] | None:
        candidates = [(e.last_used, k) for k, e in self._entries.items() if match(k) and e.busy == 0]
        return min(candidates)[1] if candidates else None

    # ── 重置、中止、关闭 ──────────────────────────────────────────────────────

    @staticmethod
    def _close_entry(entry: _Entry, reason: str) -> bool:
        had_live = entry.sandbox._sb is not None
        entry.sandbox.close(reason)
        return had_live

    def reset_session(self, user_id: str, session_id: str) -> None:
        with self._lock:
            entry = self._entries.pop((user_id, session_id), None)
        if entry is not None:
            self._close_entry(entry, "reset")

    def reset_user(self, user_id: str) -> int:
        with self._lock:
            keys = [k for k in self._entries if k[0] == user_id]
            entries = [self._entries.pop(k) for k in keys]
        return sum(1 for e in entries if self._close_entry(e, "reset_user"))

    def interrupt_session(self, user_id: str, session_id: str) -> bool:
        with self._lock:
            entry = self._entries.get((user_id, session_id))
        return entry.sandbox.interrupt() if entry is not None else False

    def shutdown(self, *, deadline_s: float = 15.0) -> None:
        """先设 closing（之后的 lease 直接拒绝），摘下全部条目并行终止，整体最多等 deadline_s 秒（超时就走）。"""
        with self._lock:
            self._closing = True
            entries = list(self._entries.values())
            self._entries.clear()
        if not entries:
            return
        latch = _Latch(len(entries))

        def closer(e: _Entry) -> None:
            try:
                self._close_entry(e, "shutdown")
            finally:
                latch.count_down()

        for e in entries:
            threading.Thread(target=closer, args=(e,), name="modal-shutdown", daemon=True).start()
        latch.wait(deadline_s)

    def snapshot(self) -> list[dict]:
        """诊断 / 测试用：哈希后的 id、状态、busy、last_used。"""
        with self._lock:
            return [
                {
                    "u": _uhash(k[0]),
                    "s": _shash(k[1]),
                    "alive": e.sandbox.alive,
                    "busy": e.busy,
                    "last_used": e.last_used,
                }
                for k, e in self._entries.items()
            ]

    # ── App 缓存 ─────────────────────────────────────────────────────────────

    def _lookup_app(self) -> Any:
        """App.lookup 只查一次并缓存（线程安全）；失败不缓存。"""
        with self._app_lock:
            if self._app is None:
                self._app = self._modal.App.lookup(config.MODAL_APP_NAME, create_if_missing=True)
            return self._app

    # ── 熔断 ─────────────────────────────────────────────────────────────────

    def _breaker_check(self, user_id: str, session_id: str) -> None:
        """创建前询问：开路期间立即拒绝；到期后只放行一次试探（试探期间其他创建仍被拒绝）。"""
        reject = False
        with self._breaker_lock:
            if self._open_until is not None:
                if self._clock() < self._open_until or self._probing:
                    reject = True
                else:
                    self._probing = True
        if reject:
            _audit("reject", user_id, session_id, reason="breaker")
            raise SandboxUnavailable(_MSG_UNAVAILABLE)

    def _breaker_success(self) -> None:
        with self._breaker_lock:
            was_open = self._open_until is not None
            self._fail_count = 0
            self._open_until = None
            self._probing = False
        if was_open:
            _audit("breaker_close")

    def _breaker_failure(self) -> None:
        opened = False
        with self._breaker_lock:
            self._fail_count += 1
            self._probing = False
            if self._fail_count >= _BREAKER_THRESHOLD:
                self._open_until = self._clock() + _BREAKER_OPEN_SECONDS
                opened = True
        if opened:
            _audit("breaker_open", seconds=_BREAKER_OPEN_SECONDS)


# ══════════════════════════════════════════════════════════════════════════════
# ModalRoutedSandbox：按请求上下文路由的无状态单例
# ══════════════════════════════════════════════════════════════════════════════


class ModalRoutedSandbox(BaseSandbox):
    """同时当 CompositeBackend 的 default 与 execute_python_code / SandboxOutputsMiddleware 的“沙箱”用。

    无状态：每次调用都现解析请求上下文，拿到 (user_id, session_id) 后用池的 lease() 取沙箱并转发。
    失败即关闭：没有上下文、非法 user_id、空 session_id 一律拒绝；desktop 下 owner 也拒绝（owner 永远不该走到这里，这是纵深防御），
    cloud 下 owner 是普通租户，不拒绝（config.is_cloud_mode() 在每次调用时现读）。
    deepagents 同步路径下工具跑在 LangChain 的线程池（copy_context），异步路径下 BaseSandbox.aexecute 走 asyncio.to_thread，
    两条路径都会继承 ContextVar。
    """

    @property
    def id(self) -> str:
        return "modal-routed"

    def _target(self) -> tuple[str, str]:
        ctx = get_request_context()
        reason = None
        if ctx is None:
            reason, text = "no_context", _MSG_NO_IDENTITY
        elif (
            ctx.is_owner and not config.is_cloud_mode()
        ):  # desktop 下 owner 用本机 Docker，不该走到这里；cloud 下 owner 是普通租户
            reason, text = "owner", _MSG_OWNER_DENIED
        elif not ctx.session_id or not isinstance(ctx.session_id, str):
            reason, text = "no_session", _MSG_NO_IDENTITY
        else:
            try:
                validate_user_id(ctx.user_id)
            except ValueError:
                reason, text = "bad_user", _MSG_NO_IDENTITY
        if reason is not None:
            _audit(
                "reject",
                ctx.user_id if ctx is not None else None,
                ctx.session_id if ctx is not None else None,
                reason="context",
                detail=reason,
            )
            raise SandboxUnavailable(text)
        return ctx.user_id, ctx.session_id

    def execute(self, command: str, *, timeout: int | None = None) -> ExecuteResponse:
        try:
            uid, sid = self._target()
            with get_pool().lease(uid, sid) as sb:
                return sb.execute(command, timeout=timeout)
        except SandboxUnavailable as e:
            return ExecuteResponse(output=f"[云端沙箱不可用] {e}", exit_code=1, truncated=False)
        except Exception as e:
            _console(f"⚠️ [modal] execute 路由异常（非致命）: {_safe_text(e)}")
            return ExecuteResponse(output=f"[云端沙箱不可用] {_MSG_UNAVAILABLE}", exit_code=1, truncated=False)

    def run_python(self, code: str, *, timeout: int | None = None) -> RunResult:
        """拒绝或创建失败时抛 SandboxUnavailable（和 Docker 版一致，由 execute_python_code 转成文本）。"""
        uid, sid = self._target()
        with get_pool().lease(uid, sid) as sb:
            return sb.run_python(code, timeout=timeout)

    def upload_files(self, files: list[tuple[str, bytes]]) -> list[FileUploadResponse]:
        try:
            uid, sid = self._target()
            with get_pool().lease(uid, sid) as sb:
                return sb.upload_files(files)
        except Exception as e:
            msg = str(e) if isinstance(e, SandboxUnavailable) else _MSG_UNAVAILABLE
            return [FileUploadResponse(path=str(f[0]) if f else "", error=msg) for f in files]

    def download_files(self, paths: list[str]) -> list[FileDownloadResponse]:
        try:
            uid, sid = self._target()
            with get_pool().lease(uid, sid) as sb:
                return sb.download_files(paths)
        except Exception as e:
            msg = str(e) if isinstance(e, SandboxUnavailable) else _MSG_UNAVAILABLE
            return [FileDownloadResponse(path=str(p), content=None, error=msg) for p in paths]

    def collect_new_outputs(self) -> OutputsResult:
        """只扫描、不创建：拒绝、没有条目、出错一律返回空结果。"""
        try:
            uid, sid = self._target()
            with get_pool().lease(uid, sid, create=False) as sb:
                return sb.collect_new_outputs() if sb is not None else OutputsResult()
        except Exception:
            return OutputsResult()

    def interrupt(self) -> bool:
        try:
            uid, sid = self._target()
            return get_pool().interrupt_session(uid, sid)
        except Exception:
            return False


# ══════════════════════════════════════════════════════════════════════════════
# 模块级函数（chat_service 只通过它们访问，且必须用模块属性调用）
# ══════════════════════════════════════════════════════════════════════════════

_modal_override: Any = None
_pool: ModalSandboxPool | None = None
_pool_lock = threading.Lock()
_routed: ModalRoutedSandbox | None = None


def _modal_uses_proxy() -> bool:
    """Modal 的 SDK 会不会给 api.modal.com 走系统代理（读本机代理设置，不联网、不导入 modal）。

    Windows 上 urllib 读的是注册表里的系统代理，所以 `set HTTP_PROXY` 之类查不到，这里才看得到。
    """
    try:
        import urllib.request

        if not urllib.request.getproxies():
            return False
        return not urllib.request.proxy_bypass("api.modal.com")
    except Exception:
        return False


def _proxy_misconfigured(*, has_python_socks: bool | None = None) -> bool:
    """系统代理会被用于 Modal，但缺少 Modal 走代理所需的 python-socks —— 这时 Modal 一定连不上。

    只读本地状态，不联网、不导入 modal。has_python_socks 只给测试用（默认现场判断）。
    """
    if has_python_socks is None:
        has_python_socks = importlib.util.find_spec("python_socks") is not None
    if has_python_socks:
        return False
    return _modal_uses_proxy()


def load_modal() -> Any:
    """返回 modal 模块（或 set_modal_module 注入的假模块）。整个文件里唯一导入 modal 的地方；导入失败就让 ImportError 往上抛。"""
    if _modal_override is not None:
        return _modal_override
    import modal

    if _proxy_misconfigured():
        _console(
            "⚠️ [modal] 系统代理已启用，但缺少 python-socks，Modal 连不上："
            "请安装 modal[api-proxy-support]，或在 .env 里设 MODAL_DISABLE_API_PROXY=1 改为直连"
        )
    return modal


def set_modal_module(mod: Any) -> None:
    """测试钩子：注入 FakeModal（传 None 恢复真实导入）。同时清空池单例、关闭并重置审计 handler。"""
    global _modal_override, _pool
    with _pool_lock:
        old, _pool = _pool, None
        _modal_override = mod
    if old is not None:
        try:
            old.shutdown(deadline_s=2.0)
        except Exception:
            pass
    _reset_audit()


def get_pool() -> ModalSandboxPool:
    """惰性单例：首次调用才经 load_modal() 导入 modal；导入失败抛 SandboxUnavailable。"""
    global _pool
    with _pool_lock:
        if _pool is None:
            try:
                modal_mod = load_modal()
            except Exception as e:
                _console(f"⚠️ [modal] 无法加载 modal 包: {_safe_text(e)}")
                raise SandboxUnavailable(_MSG_UNAVAILABLE) from None
            _pool = ModalSandboxPool(modal_mod)
        return _pool


def get_routed_sandbox() -> ModalRoutedSandbox:
    """ModalRoutedSandbox 的进程级单例；创建它既不导入 modal 也不联网。"""
    global _routed
    with _pool_lock:
        if _routed is None:
            _routed = ModalRoutedSandbox()
        return _routed


def reset_session(user_id: str, session_id: str) -> None:
    """终止这个会话的沙箱（池还没创建时是空操作，不 import modal，永不抛异常）。"""
    try:
        pool = _pool
        if pool is not None:
            pool.reset_session(user_id, session_id)
    except Exception:
        pass


def reset_user(user_id: str) -> int:
    """终止这个用户的全部沙箱，返回个数（池还没创建时返回 0，永不抛异常）。"""
    try:
        pool = _pool
        return pool.reset_user(user_id) if pool is not None else 0
    except Exception:
        return 0


_UPLOAD_ROOT = "/work/uploads/"
_MSG_UPLOAD_FAILED = "文件放入云端工作区失败，请稍后重新发送"
_MSG_UPLOAD_TOO_LARGE = "文件超过云端工作区允许的大小上限"


def upload_session_file(
    user_id: str, session_id: str, remote_path: str, data: bytes, *, max_bytes: int | None = None
) -> tuple[bool, str]:
    """把一个用户上传的文件写进这个 (用户, 会话) 的沙箱（desktop 下 member 专用，owner 绝不能走到这里；cloud 下 owner 是普通租户）。
    成功 -> (True, 沙箱代标识)；失败 -> (False, 给用户看的中文短句)。永不抛异常，返回的文案不含内部细节。
    阻塞调用：调用方用 asyncio.to_thread。"""
    try:
        try:
            validate_user_id(user_id)
        except ValueError:
            return False, _MSG_UPLOAD_FAILED
        if (
            (user_id == OWNER_USER_ID and not config.is_cloud_mode())
            or not isinstance(session_id, str)
            or not session_id
        ):
            return False, _MSG_UPLOAD_FAILED
        if (
            not isinstance(remote_path, str)
            or not remote_path.startswith(_UPLOAD_ROOT)
            or posixpath.normpath(remote_path) != remote_path
        ):
            return False, _MSG_UPLOAD_FAILED
        pool = get_pool()
        with pool.lease(user_id, session_id, create=True) as sb:
            resp = sb.upload_files([(remote_path, data)], max_bytes=max_bytes)[0]
            if resp.error is None:
                gen = sb.generation(check_remote=False)
                return (True, gen) if gen is not None else (False, _MSG_UPLOAD_FAILED)
            if resp.error == "file_too_large":
                return False, _MSG_UPLOAD_TOO_LARGE
            return False, _MSG_UPLOAD_FAILED
    except SandboxUnavailable as e:
        return False, str(e)
    except Exception:
        return False, _MSG_UPLOAD_FAILED


def session_sandbox_generation(user_id: str, session_id: str, *, check_remote: bool = True) -> str | None:
    """该会话当前那一代沙箱的标识；池没创建 / 没有这个会话的沙箱 / 已死 -> None。
    绝不创建沙箱、绝不 import modal（不调用 get_pool），永不抛异常。"""
    try:
        pool = _pool
        if pool is None:
            return None
        with pool.lease(user_id, session_id, create=False) as sb:
            return sb.generation(check_remote=check_remote) if sb is not None else None
    except Exception:
        return None


def interrupt_session(user_id: str, session_id: str) -> bool:
    try:
        pool = _pool
        return pool.interrupt_session(user_id, session_id) if pool is not None else False
    except Exception:
        return False


def interrupt_session_nowait(user_id: str, session_id: str) -> None:
    """/stop 用：起一个守护线程去中断，调用方立即返回（池还没创建时什么都不做）。"""
    try:
        if _pool is None:
            return
        threading.Thread(
            target=interrupt_session, args=(user_id, session_id), name="modal-interrupt", daemon=True
        ).start()
    except Exception:
        pass


def shutdown_pool() -> None:
    """终止全部沙箱（池还没创建时是空操作）。之后再用会建一个新池，所以关闭服务后重启不会被旧的 closing 状态卡住。"""
    global _pool
    try:
        with _pool_lock:
            pool, _pool = _pool, None
        if pool is not None:
            pool.shutdown()
    except Exception:
        pass


atexit.register(shutdown_pool)


# ══════════════════════════════════════════════════════════════════════════════
# 编译期门控
# ══════════════════════════════════════════════════════════════════════════════


def member_code_status() -> tuple[bool, str]:
    """member 图能不能编译进云端 CodeAgent（纯静态判断：不联网、不导入 modal，每次现读 config）。

    语义是“可以编译进图”，不是“现在一定能用”：令牌是否有效、镜像是否已发布、Modal 是否可达，
    要到第一次真的创建沙箱时才知道。返回的原因是给运营者看的中文短句，不带任何令牌值。
    """
    if config.MODAL_DISABLED:
        return False, "MODAL_DISABLED=true"
    if not config.MODAL_TOKENS_PRESENT:
        return False, "未配置 MODAL_TOKEN_ID / MODAL_TOKEN_SECRET"
    try:
        spec = importlib.util.find_spec("modal")
    except (ImportError, ValueError):
        spec = None
    if spec is None:
        return False, "未安装 modal 包"
    try:
        version = importlib.metadata.version("modal")
    except Exception:
        return False, "无法识别 modal 版本（需要 >= 1.6）"
    m = re.match(r"^(\d+)\.(\d+)", str(version))
    if m is None:
        return False, "无法识别 modal 版本（需要 >= 1.6）"  # 失败即关闭
    if (int(m.group(1)), int(m.group(2))) < (1, 6):
        return False, "modal 版本过低（需要 >= 1.6）"
    return True, ""
