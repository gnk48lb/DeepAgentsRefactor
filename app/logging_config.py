"""日志装配（顶层模块，与 bootstrap 同级，不在分层表里，只由入口调用）

入口在 bootstrap.apply() 之后调用 setup_logging(mode)：bot.py -> "server"，main.py -> "cli"，scripts/ 里的脚本 -> "script"。
app/ 内部的业务模块只写 `logger = logging.getLogger(__name__)`，不 import 本模块（tests/smoke_architecture.py 的 B 会拦）。

运行模式：
  cli     项目 logger 默认 DEBUG；终端走 stdout（带颜色的条件：TTY 且没有 NO_COLOR）；默认不落盘，APP_LOG_FILE=1 才写 logs/cli.log
  server  项目 logger 默认 INFO；stdout 是 TTY（本机手动跑 bot.py）时终端同 cli，否则（systemd）只把项目 logger 的 WARNING+
          以纯文本写到 stderr（进 journald）；默认落盘 logs/bot.log
  script  项目 logger 默认 INFO；终端走 stderr 纯文本；默认不落盘

文件日志一条记录一行（无 ANSI、无框线）：
  2026-12-14 08:15:03.123 INFO     app.services.chat_round  sid=1a2b3c4d uid=owner turn=9f8e7d | 消息
消息里的换行写成字面量 \\n（同时防止用户原话伪造日志行）；异常栈的续行以 TAB 开头。时间用进程本地时间。

记录可以带 extra={"ui": {...}}：只有终端 formatter 读它（画框线 / 横幅 / 着色），文件 formatter 不看，文件里永远是 msg 本身。

所有 handler 都挂在 root logger 上，项目 logger 向上传播到它；第三方 logger 只有 WARNING+ 才会被记下（见 _ThirdPartyGate）。
不桥接 NoneBot / loguru：它们的输出继续进 journald。
"""

import logging
import logging.handlers
import os
import re
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from functools import cache
from typing import Any, Literal

from app import config
from app.utils import logctx

Mode = Literal["cli", "server", "script"]

# 项目自己的 logger 根集合：级别由 APP_LOG_LEVEL 决定；其余都算第三方
PROJECT_LOGGERS = ("app", "plugins", "cli", "bot", "scripts")
# 模型思考 / 推理文本的 logger：默认不写文件，APP_LOG_THINKING=1 才写（终端不受影响）
THINKING_LOGGER = "app.trace.thinking"

_MODES = ("cli", "server", "script")
_LEVELS = {
    "DEBUG": logging.DEBUG,
    "INFO": logging.INFO,
    "WARNING": logging.WARNING,
    "ERROR": logging.ERROR,
    "CRITICAL": logging.CRITICAL,
}
_DEFAULT_LEVEL = {"cli": "DEBUG", "server": "INFO", "script": "INFO"}
_FILE_NAME = {"cli": "cli.log", "server": "bot.log", "script": "script.log"}
_MAIN_LOGGER = {"cli": "cli", "server": "bot", "script": "scripts"}  # 启动横幅与崩溃记录用的 logger 名

# ---------------------------------------------------------------------------
# 脱敏：文件与终端两种 formatter 输出最终字符串时都做；对消息和异常栈都生效
# ---------------------------------------------------------------------------

# 与 app/runtime/cli_logger.py 的 DATA_URI_REGEX / BASE64_LONG_REGEX 相同（本模块不 import cli_logger：
# 它会在 import nonebot 之前拉起 langchain，还带 import 期副作用）；tests/test_logging_config.py 断言两边 .pattern 相等
_DATA_URI_REGEX = re.compile(r"data:image/[^;]+;base64,[A-Za-z0-9+/=\s]+")
_BASE64_LONG_REGEX = re.compile(r"^[A-Za-z0-9+/=\r\n\s]{200,}$")
_BEARER_REGEX = re.compile(r"Bearer\s+\S+")
_SK_KEY_REGEX = re.compile(r"sk-[A-Za-z0-9_-]{16,}")
_KV_SECRET_REGEX = re.compile(r"(api[_-]?key|token|secret|password)=\S+", re.IGNORECASE)
# openid 只做"锚定前缀"的脱敏：紧跟在 "平台 ID：/ 平台 ID= / 内部 ID：/ 内部 ID=" 后面的保留前 8 位。
# 不做裸 32 位匹配（会误伤同为 32 位十六进制的 session_id）；owner / cli / cli-xxx 不足 9 位字母数字，原样保留。
_OPENID_REGEX = re.compile(r"((?:平台|内部) ?ID[ \t]*[：=][ \t]*)([A-Za-z0-9]{9,})")
_SECRET_ENV_SUFFIXES = ("_KEY", "_TOKEN", "_SECRET", "_PASSWORD")
_SECRET_ENV_MIN_LEN = 8

_ANSI_REGEX = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
# 会被 splitlines 当成换行的字符，全部转成可见的转义写法，一条记录才一定是一行
_LINE_BREAKS = {
    ord("\n"): "\\n",
    ord("\r"): "\\r",
    0x0B: "\\x0b",
    0x0C: "\\x0c",
    0x1C: "\\x1c",
    0x1D: "\\x1d",
    0x1E: "\\x1e",
    0x85: "\\x85",
    0x2028: "\\u2028",
    0x2029: "\\u2029",
}


def _secret_env_values() -> list[str]:
    """环境变量里名字以 _KEY / _TOKEN / _SECRET / _PASSWORD 结尾且长度 >= 8 的值；长的在前，避免短值先替换把长值切碎。"""
    values = {
        v for k, v in os.environ.items() if k.upper().endswith(_SECRET_ENV_SUFFIXES) and len(v) >= _SECRET_ENV_MIN_LEN
    }
    return sorted(values, key=len, reverse=True)


def redact(text: str) -> str:
    """日志里的统一脱敏：base64 图片、常见密钥写法、环境变量里的密钥原值、锚定前缀的 openid。绝不抛异常。"""
    try:
        text = _DATA_URI_REGEX.sub("<Base64 Image>", text)
        # 整串都是一段很长的 base64（没有任何空白）：和 cli_logger._desensitize_str 一样整体替换
        if len(text) > 200 and not any(c.isspace() for c in text) and _BASE64_LONG_REGEX.match(text):
            return f"<Base64 Data, len={len(text)}>"
        text = _BEARER_REGEX.sub("Bearer ***", text)
        text = _SK_KEY_REGEX.sub("sk-***", text)
        text = _KV_SECRET_REGEX.sub(lambda m: f"{m.group(1)}=***", text)
        for value in _secret_env_values():
            text = text.replace(value, "***")
        return _OPENID_REGEX.sub(lambda m: m.group(1) + m.group(2)[:8], text)
    except Exception:
        return "<日志脱敏失败，内容已丢弃>"  # 宁可丢内容，也不能把没脱敏的原文写出去


def _truncate(text: str, limit: int) -> str:
    """limit <= 0 表示不限。"""
    if limit > 0 and len(text) > limit:
        return f"{text[:limit]}…(记录共 {len(text)} 字符，已截断)"
    return text


def _one_line(text: str) -> str:
    """去 ANSI，并把所有换行类字符转义成字面量，保证一条记录只占一行。"""
    text = _ANSI_REGEX.sub("", text).replace("\x1b", "")
    return text.translate(_LINE_BREAKS)


# ---------------------------------------------------------------------------
# formatter
# ---------------------------------------------------------------------------


def _timestamp(record: logging.LogRecord, *, with_date: bool) -> str:
    fmt = "%Y-%m-%d %H:%M:%S" if with_date else "%H:%M:%S"
    stamp = time.strftime(fmt, time.localtime(record.created))
    return f"{stamp}.{int(record.msecs):03d}" if with_date else stamp


def _exception_text(formatter: logging.Formatter, record: logging.LogRecord) -> str:
    """异常栈与 stack_info 的文本（未脱敏）；没有就返回空串。"""
    parts: list[str] = []
    if record.exc_info:
        parts.append(formatter.formatException(record.exc_info))
    elif record.exc_text:
        parts.append(record.exc_text)
    if record.stack_info:
        parts.append(formatter.formatStack(record.stack_info))
    return "\n".join(parts)


class FileFormatter(logging.Formatter):
    """文件用：单行纯文本，字段见模块文档。单条记录上限读 config.APP_LOG_RECORD_MAX_CHARS（0 = 不限）。"""

    def format(self, record: logging.LogRecord) -> str:
        limit = int(getattr(config, "APP_LOG_RECORD_MAX_CHARS", 200000))
        message = _one_line(_truncate(redact(record.getMessage()), limit))
        head = (
            f"{_timestamp(record, with_date=True)} {record.levelname:<8} {record.name}  "
            f"sid={getattr(record, 'sid', '-')} uid={getattr(record, 'uid', '-')} turn={getattr(record, 'turn', '-')}"
            f" | {message}"
        )
        trace = _exception_text(self, record)
        if not trace:
            return head
        trace = _ANSI_REGEX.sub("", _truncate(redact(trace), limit)).replace("\x1b", "")
        return head + "".join(f"\n\t{line}" for line in trace.splitlines())


_RESET = "\033[0m"
_BOLD = "\033[1m"
# extra["ui"]["color"] 给颜色的名字，转义码只在这里：调用方（cli_logger）不碰 ANSI
_UI_COLORS = {
    "gray": "\033[90m",
    "red": "\033[91m",
    "green": "\033[92m",
    "yellow": "\033[93m",
    "blue": "\033[94m",
    "magenta": "\033[95m",
    "cyan": "\033[96m",
}
_BOX_WIDTH = 70  # 与迁移前 print_box / print_banner 的默认宽度一致
_BANNER_WIDTH = 72
_LEVEL_COLORS = {
    logging.DEBUG: "\033[90m",
    logging.INFO: "\033[92m",
    logging.WARNING: "\033[93m",
    logging.ERROR: "\033[91m",
    logging.CRITICAL: "\033[1;91m",
}


class ConsoleFormatter(logging.Formatter):
    """终端用：`HH:MM:SS 级别 来源模块 | 消息`；消息里的换行保留（和原来的 print 一致）。

    color 由 handler 在每次 emit 时按当前 stream 决定；show_time=False 给 journald 用（它自己带时间戳）。
    boxes=True（本机终端）时认记录上的 extra["ui"]，画成框线 / 横幅 / 着色的一行；journald 与脚本的 stderr 传 False，
    一律输出纯文本的消息本身。
    """

    def __init__(self, *, show_time: bool = True, boxes: bool = True) -> None:
        super().__init__()
        self.show_time = show_time
        self.boxes = boxes
        self.color = False

    def _meta(self, record: logging.LogRecord) -> str:
        """框线标题栏里的 `HH:MM:SS 级别 来源模块`（show_time=False 时没有时间）。"""
        parts = [_timestamp(record, with_date=False)] if self.show_time else []
        return " ".join([*parts, f"{record.levelname:<5}", record.name])

    def _render_ui(self, record: logging.LogRecord, ui: dict[str, Any]) -> str | None:
        """按 ui 提示渲染：kind 为 line / box / banner，color 是颜色名。kind 不认识就返回 None，调用方退回普通的一行。
        内容渲染前先脱敏；不附异常栈（栈只进文件）。"""
        kind = ui.get("kind")
        color = _UI_COLORS.get(str(ui.get("color", "")), "") if self.color else ""
        reset = _RESET if color else ""
        meta = self._meta(record)
        if kind == "line":
            # ui["text"] 是终端上显示的文字（比如带 ┌── 树形符号的版本）；没有就用 msg，文件里永远是 msg
            text = redact(str(ui["text"]) if ui.get("text") else record.getMessage())
            bold = ui.get("bold")
            if color:
                if isinstance(bold, str) and bold and bold in text:
                    text = text.replace(bold, f"{_BOLD}{bold}{_RESET}{color}", 1)
                text = f"{color}{text}{_RESET}"
            level = f"{record.levelname:<8}"
            if self.color:
                level = f"{_LEVEL_COLORS.get(record.levelno, '')}{level}{_RESET}"
            prefix = f"{_timestamp(record, with_date=False)} " if self.show_time else ""
            return ("\n" if ui.get("gap") else "") + f"{prefix}{level} {record.name} | {text}"
        if kind == "box":
            title = redact(str(ui.get("title", ""))).strip()
            body = redact(str(ui.get("body", "")))
            lines = body.splitlines() if body else ["(无内容)"]
            bar = f"╭─ {meta} ─ {title} "
            dashes = max(4, _BOX_WIDTH - len(title) - 6 - len(meta) - 3)
            top = f"{color}{bar}{'─' * dashes}{reset}"
            bottom = f"{color}╰{'─' * max(20, len(bar) + dashes - 2)}{reset}"
            return "\n".join([top, *(f"{color}│{reset}  {line}" for line in lines), bottom])
        if kind == "banner":
            lines = [redact(str(line)) for line in ui.get("lines") or []]
            top = f"{color}╔═ {meta} {'═' * max(4, _BANNER_WIDTH - 1 - len(meta) - 3)}{reset}"
            bottom = f"{color}╚{'═' * (_BANNER_WIDTH - 1)}{reset}"
            return "\n".join(["", top, *(f"{color}║{reset}  {line}" for line in lines), bottom])
        return None

    def format(self, record: logging.LogRecord) -> str:
        ui = getattr(record, "ui", None) if self.boxes else None
        if isinstance(ui, dict):
            try:
                rendered = self._render_ui(record, ui)
            except Exception:  # 渲染出错就退回普通的一行，不能丢记录
                rendered = None
            if rendered is not None:
                return rendered
        level = f"{record.levelname:<8}"
        if self.color:
            level = f"{_LEVEL_COLORS.get(record.levelno, '')}{level}{_RESET}"
        prefix = f"{_timestamp(record, with_date=False)} " if self.show_time else ""
        text = f"{prefix}{level} {record.name} | {redact(record.getMessage())}"
        trace = _exception_text(self, record)
        return f"{text}\n{redact(trace)}" if trace else text


# ---------------------------------------------------------------------------
# filter
# ---------------------------------------------------------------------------


def _short_sid(value: str | None) -> str:
    return value[:8] if value else "-"


def _short_uid(value: str | None) -> str:
    """owner / cli-… 原样，QQ openid 取前 8 位。"""
    if not value:
        return "-"
    return value if value == "owner" or value.startswith("cli") else value[:8]


class _ContextFilter(logging.Filter):
    """给记录补 sid / uid / turn（缺什么补什么，记录上已有的——比如显式 extra——不覆盖）。

    故意不用 logging.setLogRecordFactory 预设这几个字段：Logger.makeRecord 发现 extra 里的键已存在于记录上会抛 KeyError，
    调用方一旦写 extra={"sid": …}，日志调用本身就炸了。
    """

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            fields = logctx.current_fields()
        except Exception:  # 日志器自身出错不能影响业务
            fields = logctx.LogFields(None, None, None)
        attrs = record.__dict__
        attrs.setdefault("sid", _short_sid(fields.session_id))
        attrs.setdefault("uid", _short_uid(fields.user_id))
        attrs.setdefault("turn", fields.turn or "-")
        return True


def _is_project_logger(name: str) -> bool:
    return name.split(".", 1)[0] in PROJECT_LOGGERS


class _ThirdPartyGate(logging.Filter):
    """名字不在项目根集合里、且级别低于 WARNING 的记录一律丢弃（APP_LOG_VERBOSE 点名的除外）。

    不靠给第三方 logger 逐个 setLevel：nonebot.run() 里 uvicorn.run(log_config=…) 会在启动后执行 dictConfig，
    把 uvicorn.error / uvicorn.access 重新设成 INFO 且仍向 root 传播，setLevel 会被覆盖。按名字过滤不受影响。
    """

    def __init__(self, verbose: tuple[str, ...] = ()) -> None:
        super().__init__()
        self._verbose = verbose

    def filter(self, record: logging.LogRecord) -> bool:
        if record.levelno >= logging.WARNING or _is_project_logger(record.name):
            return True
        return any(record.name == v or record.name.startswith(v + ".") for v in self._verbose)


class _ProjectOnly(logging.Filter):
    """journald 那路 handler：只收项目自己的 logger。第三方的 WARNING+ 本来就由 NoneBot 的 LoguruHandler 写进了 journald，
    再收一遍会重复；它们照常进文件。"""

    def filter(self, record: logging.LogRecord) -> bool:
        return _is_project_logger(record.name)


def _cli_debug_enabled() -> bool:
    """CLI_DEBUG 现读（测试会在运行中改它）；语义与 cli_logger.is_debug_enabled 一致。"""
    return str(getattr(config, "CLI_DEBUG", "1")).strip().lower() not in ("0", "false", "no", "off")


class _ConsoleSwitch(logging.Filter):
    """CLI_DEBUG 只管终端渲染：为 0 时终端只留 WARNING+，不影响落盘；file_only 的记录（启动横幅）不上终端。"""

    def filter(self, record: logging.LogRecord) -> bool:
        if getattr(record, "file_only", False):
            return False
        return record.levelno >= logging.WARNING or _cli_debug_enabled()


class _ThinkingGate(logging.Filter):
    """文件 handler：思考 / 推理文本默认不写，APP_LOG_THINKING=1 才写（现读）。"""

    def filter(self, record: logging.LogRecord) -> bool:
        name = record.name
        if name == THINKING_LOGGER or name.startswith(THINKING_LOGGER + "."):
            return bool(getattr(config, "APP_LOG_THINKING", False))
        return True


# ---------------------------------------------------------------------------
# handler
# ---------------------------------------------------------------------------


class _QuietErrors:
    """写日志失败绝不影响业务：只向 stderr 提示一次，之后静默。"""

    _error_reported = False

    def handleError(self, record: logging.LogRecord) -> None:
        if self._error_reported:
            return
        self._error_reported = True
        try:
            exc = sys.exc_info()[1]
            kind = type(exc).__name__ if exc is not None else "未知错误"
            sys.stderr.write(f"[logging] 写日志失败（{kind}），之后不再提示\n")
        except Exception:
            pass


class _ConsoleHandler(_QuietErrors, logging.StreamHandler):
    """每次 emit 时再取 sys.stdout / sys.stderr：redirect_stdout / capsys 才捕获得到，也和保留的 print 的输出顺序一致。"""

    def __init__(
        self, stream_name: Literal["stdout", "stderr"], formatter: ConsoleFormatter, *, color_ok: bool
    ) -> None:
        self._stream_name = stream_name
        self._color_ok = color_ok
        super().__init__()
        self.setFormatter(formatter)

    @property
    def stream(self) -> Any:
        return sys.stdout if self._stream_name == "stdout" else sys.stderr

    @stream.setter
    def stream(self, value: Any) -> None:  # StreamHandler.__init__ / setStream 会赋值；固定走 sys 的当前值
        pass

    def _wants_color(self) -> bool:
        if not self._color_ok or os.environ.get("NO_COLOR"):
            return False
        try:
            return bool(self.stream.isatty())
        except Exception:
            return False

    def format(self, record: logging.LogRecord) -> str:
        if isinstance(self.formatter, ConsoleFormatter):
            self.formatter.color = self._wants_color()
        return super().format(record)


class _DailyFileHandler(_QuietErrors, logging.handlers.TimedRotatingFileHandler):
    """每天零点切分：当天写 bot.log，历史是 bot.log.2026-12-14；切分后按总量上限清理。"""

    def __init__(self, path: str, retention_days: int, max_total_mb: int) -> None:
        super().__init__(path, when="midnight", backupCount=retention_days, encoding="utf-8", delay=True)
        self._max_total_mb = max_total_mb

    def doRollover(self) -> None:
        super().doRollover()
        prune_logs(os.path.dirname(self.baseFilename), self._max_total_mb)


# ---------------------------------------------------------------------------
# 容量
# ---------------------------------------------------------------------------

_ROTATED_REGEX = re.compile(r"^(?P<base>.+\.log)\.(?P<date>\d{4}-\d{2}-\d{2})$")


def prune_logs(log_dir: str, max_total_mb: int) -> list[str]:
    """日志目录总量超过上限时，从最旧的切分文件（xxx.log.YYYY-MM-DD）删起，直到不超；返回被删的文件名。

    当天文件（xxx.log，以及日期是今天的切分文件）永不删；只认 *.log 与 *.log.日期 两种名字，目录里别的文件不碰。
    任何异常都吞掉：清理失败不能影响业务。
    """
    removed: list[str] = []
    try:
        limit = int(max_total_mb) * 1024 * 1024
        today = time.strftime("%Y-%m-%d")
        total = 0
        candidates: list[tuple[str, float, str, str, int]] = []
        with os.scandir(log_dir) as entries:
            for entry in entries:
                if not entry.is_file():
                    continue
                rotated = _ROTATED_REGEX.match(entry.name)
                if not rotated and not entry.name.endswith(".log"):
                    continue
                stat = entry.stat()
                total += stat.st_size
                if rotated and rotated.group("date") != today:
                    candidates.append((rotated.group("date"), stat.st_mtime, entry.name, entry.path, stat.st_size))
        candidates.sort()
        for _date, _mtime, name, path, size in candidates:
            if total <= limit:
                break
            try:
                os.remove(path)
            except OSError:
                continue
            total -= size
            removed.append(name)
    except Exception:
        pass
    return removed


# ---------------------------------------------------------------------------
# 装配
# ---------------------------------------------------------------------------


@dataclass
class _State:
    mode: str
    handlers: list[logging.Handler] = field(default_factory=list)
    root_level: int = logging.WARNING
    saved_loggers: dict[str, tuple[int, bool]] = field(default_factory=dict)  # 名字 -> (原级别, 原 propagate)
    pinned: list[tuple[logging.Logger, int]] = field(default_factory=list)  # (被钉住级别的 logger, 原级别)
    raise_exceptions: bool = True
    prev_excepthook: Any = None
    our_excepthook: Any = None
    prev_thread_hook: Any = None
    our_thread_hook: Any = None


_state: _State | None = None


def _resolve_level(mode: str) -> int:
    name = str(getattr(config, "APP_LOG_LEVEL", "") or "").strip().upper()
    return _LEVELS.get(name) or _LEVELS[_DEFAULT_LEVEL[mode]]


def _file_enabled(mode: str) -> bool:
    value = str(getattr(config, "APP_LOG_FILE", "auto")).strip().lower()
    if value == "1":
        return True
    if value == "0":
        return False
    return mode == "server"


def _stdout_is_tty() -> bool:
    try:
        return bool(sys.stdout.isatty())
    except Exception:
        return False


def _remember_logger(state: _State, logger: logging.Logger) -> None:
    state.saved_loggers.setdefault(logger.name, (logger.level, logger.propagate))


def _build_console_handler(mode: str) -> logging.Handler:
    if mode == "server" and not _stdout_is_tty():
        # systemd：只把项目 logger 的 WARNING+ 以纯文本写到 stderr，进 journald
        handler = _ConsoleHandler("stderr", ConsoleFormatter(show_time=False, boxes=False), color_ok=False)
        handler.setLevel(logging.WARNING)
        handler.addFilter(_ProjectOnly())
    elif mode == "script":
        handler = _ConsoleHandler("stderr", ConsoleFormatter(boxes=False), color_ok=False)
    else:
        handler = _ConsoleHandler("stdout", ConsoleFormatter(), color_ok=True)
    handler.addFilter(_ConsoleSwitch())
    return handler


def _build_file_handler(mode: str) -> _DailyFileHandler | None:
    path = os.path.join(config.APP_LOG_DIR, _FILE_NAME[mode])
    try:
        os.makedirs(config.APP_LOG_DIR, exist_ok=True)
        handler = _DailyFileHandler(path, int(config.APP_LOG_RETENTION_DAYS), int(config.APP_LOG_MAX_TOTAL_MB))
    except Exception as e:  # 目录建不出来 / 不可写：没有文件日志，业务照常
        try:
            sys.stderr.write(f"[logging] 无法写日志文件 {path}（{type(e).__name__}），本次运行不落盘\n")
        except Exception:
            pass
        return None
    handler.setFormatter(FileFormatter())
    handler.addFilter(_ThinkingGate())
    return handler


@cache
def _git_short_sha() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=config.PROJECT_ROOT,
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
        sha = result.stdout.strip()
        return sha if result.returncode == 0 and sha else None
    except Exception:
        return None


def _pin_level(state: _State, logger: logging.Logger, level: int) -> None:
    """APP_LOG_VERBOSE 点名的第三方 logger：设级别，并让库自己之后的 setLevel 不再生效。

    app/infra/models.py 在 import 时会把 httpx / openai / anthropic 等压回 WARNING，而它晚于 setup_logging 才被 import；
    不钉住的话，APP_LOG_VERBOSE=httpx 这个最典型的用法就会被它盖掉。只在显式排障时才会走到这里。
    """
    state.pinned.append((logger, logger.level))
    logger.setLevel(level)
    # 实例字典里的函数压过类上的方法：库之后再调 logger.setLevel(...) 就成了空操作（reset 时从字典里摘掉）
    logger.__dict__["setLevel"] = lambda _level: None


def _install_crash_hooks(state: _State) -> None:
    """崩溃前最后一个栈也要留在文件里：记一条 CRITICAL（带栈）后再调用原 hook，行为不变。"""
    crash_logger = logging.getLogger(_MAIN_LOGGER["server"])
    prev_sys = sys.excepthook
    prev_thread = threading.excepthook

    def _sys_hook(exc_type: type[BaseException], exc: BaseException, tb: Any) -> None:
        if not issubclass(exc_type, KeyboardInterrupt):
            try:
                crash_logger.critical("未捕获的异常，进程即将退出", exc_info=(exc_type, exc, tb))
            except Exception:
                pass
        prev_sys(exc_type, exc, tb)

    def _thread_hook(args: threading.ExceptHookArgs) -> None:
        if args.exc_type is not SystemExit and args.exc_type is not None:
            try:
                name = args.thread.name if args.thread is not None else "?"
                crash_logger.critical(
                    f"线程 {name} 里有未捕获的异常",
                    exc_info=(args.exc_type, args.exc_value, args.exc_traceback),  # type: ignore[arg-type]
                )
            except Exception:
                pass
        prev_thread(args)

    state.prev_excepthook, state.our_excepthook = prev_sys, _sys_hook
    state.prev_thread_hook, state.our_thread_hook = prev_thread, _thread_hook
    sys.excepthook = _sys_hook
    threading.excepthook = _thread_hook


def install_asyncio_exception_handler(loop: Any) -> None:
    """asyncio 任务里未处理的异常 sys.excepthook 抓不到：先记一条 CRITICAL（有异常就带栈），再交给 loop 原来的默认处理。

    本模块不 import nonebot，所以由 bot.py 在 driver.on_startup 钩子里（拿到运行中的 loop 之后）调用。
    """
    crash_logger = logging.getLogger(_MAIN_LOGGER["server"])

    def _handler(the_loop: Any, context: dict[str, Any]) -> None:
        try:
            exc = context.get("exception")
            crash_logger.critical(
                f"asyncio 里有未处理的异常：{context.get('message', '')}",
                exc_info=exc if isinstance(exc, BaseException) else None,
            )
        except Exception:
            pass
        the_loop.default_exception_handler(context)

    loop.set_exception_handler(_handler)


def setup_logging(mode: Mode) -> None:
    """装配日志（幂等：重复调用不重复挂 handler，也不改已装好的配置）。写不了日志文件之类的问题只提示、不抛。"""
    global _state
    if mode not in _MODES:
        raise ValueError(f"setup_logging 的 mode 只能是 {' / '.join(_MODES)}，收到 {mode!r}")
    if _state is not None:
        return
    state = _State(mode=mode)
    _state = state
    try:
        _configure(state)
    except Exception as e:  # 装配出错也不能让进程起不来：已装好的部分照用，其余只提示
        try:
            sys.stderr.write(f"[logging] 日志装配未完成（{type(e).__name__}: {e}）\n")
        except Exception:
            pass


def _configure(state: _State) -> None:
    mode = state.mode
    root = logging.getLogger()
    state.root_level = root.level
    root.setLevel(logging.WARNING)  # 第三方库的 INFO / DEBUG 既不产生内容也不产生开销

    level = _resolve_level(mode)
    for name in (*PROJECT_LOGGERS, THINKING_LOGGER):
        _remember_logger(state, logging.getLogger(name))
    for name in PROJECT_LOGGERS:
        logger = logging.getLogger(name)
        logger.setLevel(level)
        logger.propagate = True  # handler 都在 root 上
    if getattr(config, "APP_LOG_THINKING", False):
        logging.getLogger(THINKING_LOGGER).setLevel(
            logging.DEBUG
        )  # 只放开思考这一个 logger（server 默认 INFO 会挡掉它）

    verbose = tuple(getattr(config, "APP_LOG_VERBOSE", ()))
    for name in verbose:
        _pin_level(state, logging.getLogger(name), logging.DEBUG)

    gate = _ThirdPartyGate(verbose)
    handlers: list[logging.Handler] = [_build_console_handler(mode)]
    file_handler = _build_file_handler(mode) if _file_enabled(mode) else None
    if file_handler is not None:
        handlers.append(file_handler)
    for handler in handlers:
        handler.addFilter(gate)
        handler.addFilter(_ContextFilter())
        root.addHandler(handler)
    state.handlers = handlers

    state.raise_exceptions = logging.raiseExceptions
    if mode == "server":
        logging.raiseExceptions = False
        _install_crash_hooks(state)

    if file_handler is not None:
        prune_logs(config.APP_LOG_DIR, int(config.APP_LOG_MAX_TOTAL_MB))
        _emit_banner(mode, level, file_handler.baseFilename)


def _emit_banner(mode: str, level: int, path: str) -> None:
    """事后翻日志要能知道是哪个版本、什么配置跑出来的。只进文件，不上终端。"""
    sha = _git_short_sha()
    git = f" git={sha}" if sha else ""
    logging.getLogger(_MAIN_LOGGER[mode]).info(
        "日志已启动：mode=%s pid=%d level=%s dir=%s python=%s%s",
        mode,
        os.getpid(),
        logging.getLevelName(level),
        os.path.dirname(path),
        sys.version.split()[0],
        git,
        extra={"file_only": True},
    )


def _reset_for_tests() -> None:
    """撤销 setup_logging：摘 handler、还原级别 / propagate / 钉住的 logger / 全局开关 / 异常钩子。只给测试用。"""
    global _state
    state, _state = _state, None
    if state is None:
        return
    root = logging.getLogger()
    for handler in state.handlers:
        root.removeHandler(handler)
        try:
            handler.close()
        except Exception:
            pass
    root.setLevel(state.root_level)
    for logger, original in state.pinned:
        logger.__dict__.pop("setLevel", None)
        logger.setLevel(original)
    for name, (level, propagate) in state.saved_loggers.items():
        logger = logging.getLogger(name)
        logger.setLevel(level)
        logger.propagate = propagate
    logging.raiseExceptions = state.raise_exceptions
    if state.our_excepthook is not None and sys.excepthook is state.our_excepthook:
        sys.excepthook = state.prev_excepthook
    if state.our_thread_hook is not None and threading.excepthook is state.our_thread_hook:
        threading.excepthook = state.prev_thread_hook
