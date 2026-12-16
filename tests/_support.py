"""测试公用辅助（只给 tests/ 下的脚本用，不属于 app/）。

这些脚本都是直接 `python tests/smoke_xxx.py` 运行的，此时 tests/ 在 sys.path 里，可以 `from _support import ...`。
"""

import logging
import sys
from typing import Any

from app.utils.context import RequestContext, request_context


def owner_context(session_id: str = "test-session"):
    """owner 的请求上下文：run_host_command / 桌面 / 浏览器 / 文档转换这些 require_owner() 门控的工具只在它里面可用。"""
    return request_context(RequestContext(user_id="owner", session_id=session_id, is_owner=True))


def member_context(user_id: str = "member001", session_id: str = "test-session"):
    """member 的请求上下文（user_id 默认是一个合法的 openid 形状）。"""
    return request_context(RequestContext(user_id=user_id, session_id=session_id, is_owner=False))


# ---------------------------------------------------------------------------
# 日志支撑：旧测试用 redirect_stdout / capsys 断言日志文本（含"日志里不含 URL / 文件名 / 异常正文"这类反向断言），
# 所以这几个项目 logger 的输出要落到"当前的 sys.stdout"，格式只有消息本身，和迁移前的 print 一致。
# ---------------------------------------------------------------------------

LOG_ROOTS = ("app", "plugins", "cli", "bot", "scripts")


class StdoutLogHandler(logging.StreamHandler):
    """stream 每次 emit 时返回当前的 sys.stdout：redirect_stdout / capsys 在测试里才抓得到。格式 %(message)s。"""

    def __init__(self) -> None:
        super().__init__()
        self.setFormatter(logging.Formatter("%(message)s"))

    @property
    def stream(self) -> Any:
        return sys.stdout

    @stream.setter
    def stream(self, value: Any) -> None:  # StreamHandler.__init__ 会赋值；固定走 sys.stdout 的当前值
        pass


def install_test_log_handler() -> StdoutLogHandler:
    """把 StdoutLogHandler 挂到项目 logger 根集合上（级别 DEBUG、propagate=False），返回它以便还原。

    propagate=False，所以 caplog（挂在 root 上）默认看不到这些记录：要用 caplog 的新测试在测试里临时打开 propagate。
    """
    handler = StdoutLogHandler()
    for name in LOG_ROOTS:
        logger = logging.getLogger(name)
        logger.setLevel(logging.DEBUG)
        logger.propagate = False
        logger.addHandler(handler)
    return handler


def uninstall_test_log_handler(handler: StdoutLogHandler) -> None:
    for name in LOG_ROOTS:
        logger = logging.getLogger(name)
        logger.removeHandler(handler)
        logger.propagate = True
        logger.setLevel(logging.NOTSET)


def block_logging_setup() -> Any:
    """让 app.logging_config.setup_logging 在测试进程里变成空操作，返回原来的 _state 以便还原。

    smoke_scheduler / smoke_session_archive 会在进程里 import main.py，而 main.py 顶层要调 setup_logging("cli")：
    不拦的话，真正的 root handler 会装进测试进程，和上面的 StdoutLogHandler 叠在一起重复输出。
    test_logging_config.py 自己的 fixture 会先把它摘掉再测真正的装配。
    """
    from app import logging_config

    previous = logging_config._state
    logging_config._state = logging_config._State(mode="test")
    return previous
