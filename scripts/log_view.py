"""日志查看：按 sid / uid / turn / 级别 / 时间 / 关键字过滤 logs/bot.log*（含按日切分的历史文件）。

纯标准库，不 import app.*，不读 .env，Windows / Linux 都能跑。默认读 <仓库根>/logs/bot.log*（切分文件按日期从旧到新，当天的最后）；
日志目录被改过，或要看 cli.log 时用 --file（可重复，可带通配符）。

    python scripts/log_view.py --turn a1b2c3                  一个回合的完整脉络
    python scripts/log_view.py --sid 3f9a1c2e --full          一个会话，原样输出（含 traceback）
    python scripts/log_view.py --level WARNING --since 2h     最近两小时的告警
    python scripts/log_view.py --list-sessions --since 2d     最近两天有哪些会话
    python scripts/log_view.py --file logs/cli.log --tail 50

默认把每条记录折叠成一行（紧凑前缀：时间、级别、来源模块、sid、turn；日期只在换天时单独占一行），消息放不下或带多行
（traceback）时末尾写 …(共 N 字符[，M 行])；--full 原样输出文件里的行。终端宽度取 COLUMNS 环境变量或实际终端，取不到按 120。
前缀占 60 列，其后给"消息 + 标注"至少留 60 列：终端窄于 120 列时行会比终端宽，由终端自己折行，不会把消息压成几个字。

--sid 会把"与该会话的记录同属一个 turn"的其他记录一并带上：回合开始、回复发送这些记录还没有会话号（sid=-），否则会被漏掉。
"""

import argparse
import glob
import os
import re
import shutil
import sys
import unicodedata
from collections.abc import Iterable, Iterator
from datetime import date, datetime, time, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LOG = ROOT / "logs" / "bot.log"

# 与 app.logging_config.FileFormatter 的行格式一一对应（tests/test_log_view.py 里用真正的 formatter 核对过）
_HEAD = re.compile(
    r"^(?P<ts>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\.\d{3}) (?P<level>[A-Z]+) +(?P<name>\S+)  "
    r"sid=(?P<sid>\S+) uid=(?P<uid>\S+) turn=(?P<turn>\S+) \| (?P<msg>.*)$"
)
_ROTATED = re.compile(r"\.\d{4}-\d{2}-\d{2}$")
_RELATIVE = re.compile(r"^(\d+)([smhd])$")
_LEVELS = {"DEBUG": 10, "INFO": 20, "WARNING": 30, "ERROR": 40, "CRITICAL": 50}
_LEVEL_ABBR = {"DEBUG": "DEBUG", "INFO": "INFO", "WARNING": "WARN", "ERROR": "ERROR", "CRITICAL": "CRIT"}
_NAME_WIDTH = 22
_MIN_ROOM = 60  # 前缀之后留给"消息 + 标注"的最小列数：窄终端上宁可让行超宽（终端折行），也不把消息压成几个字
_MIN_TEXT = 40  # 消息被截断时正文至少保留的列数：标注再长也不挤占它


class Record:
    """一条日志记录：lines[0] 是行首，其余是 TAB 开头的续行（traceback 等）。ts 是 'YYYY-MM-DD HH:MM:SS.mmm' 文本，可直接按字典序比较。"""

    __slots__ = ("lines", "level", "msg", "name", "sid", "ts", "turn", "uid")

    def __init__(self, head: re.Match, line: str) -> None:
        self.ts, self.level, self.name = head["ts"], head["level"], head["name"]
        self.sid, self.uid, self.turn, self.msg = head["sid"], head["uid"], head["turn"], head["msg"]
        self.lines = [line]

    def text(self) -> str:
        return "\n".join(self.lines)

    def size(self) -> int:
        """消息正文加续行的字符数（不含行首的时间、字段）。"""
        return len(self.msg) + sum(len(line) for line in self.lines[1:])


# ── 与 app.logging_config 里的显示规则一致（那边不能 import：会拉起 config 与 dotenv）──


def short_sid(value: str) -> str:
    return value[:8] if value else "-"


def short_uid(value: str) -> str:
    """owner / cli-… 原样，QQ openid 取前 8 位。"""
    if not value:
        return "-"
    return value if value == "owner" or value.startswith("cli") else value[:8]


# ── 读取 ──


def _file_key(path: Path) -> tuple:
    """同一个日志的切分文件按日期从旧到新，当天的（没有日期后缀的）排最后。"""
    return (str(path.parent), 0 if _ROTATED.search(path.name) else 1, path.name)


def resolve_files(patterns: list[str] | None) -> list[Path]:
    """--file 给的路径 / 通配符；没给就用 logs/bot.log*。找不到任何文件时抛 FileNotFoundError。"""
    found: list[Path] = []
    for pattern in patterns or [str(DEFAULT_LOG) + "*"]:
        matches = sorted((Path(p) for p in glob.glob(pattern)), key=_file_key)
        if not matches:
            raise FileNotFoundError(pattern)
        found.extend(m for m in matches if m.is_file())
    return found


def iter_records(paths: Iterable[Path]) -> Iterator[Record]:
    """按行首时间戳切分；TAB 开头的续行和其他不匹配的行都归上一条（第一条之前的残行丢弃）。"""
    for path in paths:
        current: Record | None = None
        with open(path, encoding="utf-8", errors="replace") as handle:
            for raw in handle:
                line = raw.rstrip("\r\n")
                head = _HEAD.match(line)
                if head:
                    if current is not None:
                        yield current
                    current = Record(head, line)
                elif current is not None:
                    current.lines.append(line)
        if current is not None:
            yield current


# ── 过滤条件 ──


def parse_when(spec: str, now: datetime, *, end: bool = False) -> str:
    """把 --since / --until 的写法转成 'YYYY-MM-DD HH:MM:SS.mmm' 文本。

    支持：30m / 2h / 1d（相对现在）、HH:MM[:SS]（今天）、YYYY-MM-DD（end 时是当天最后一刻）、YYYY-MM-DD HH:MM[:SS]。
    """
    spec = spec.strip()
    relative = _RELATIVE.match(spec)
    if relative:
        unit = {"s": "seconds", "m": "minutes", "h": "hours", "d": "days"}[relative[2]]
        moment = now - timedelta(**{unit: int(relative[1])})
    elif re.fullmatch(r"\d{1,2}:\d{2}(:\d{2})?", spec):
        parts = [int(p) for p in spec.split(":")]
        moment = datetime.combine(now.date(), time(*parts))
    elif re.fullmatch(r"\d{4}-\d{2}-\d{2}", spec):
        moment = datetime.combine(date.fromisoformat(spec), time.max if end else time.min)
    else:
        moment = datetime.fromisoformat(spec.replace("T", " "))
    return moment.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]


def select(args: argparse.Namespace, paths: list[Path], now: datetime) -> Iterator[Record]:
    """先把参数全部解析好（写法有误立刻抛 ValueError / re.error），再返回惰性的记录迭代器。"""
    sid = short_sid(args.sid) if args.sid is not None else None
    uid = short_uid(args.uid) if args.uid is not None else None
    turn = args.turn.lower() if args.turn is not None else None
    minimum = _LEVELS[args.level] if args.level else 0
    since = parse_when(args.since, now) if args.since else None
    until = parse_when(args.until, now, end=True) if args.until else None
    pattern = re.compile(args.grep, re.IGNORECASE) if args.grep else None
    return _filtered(paths, sid, uid, turn, minimum, since, until, pattern)


def _filtered(paths, sid, uid, turn, minimum, since, until, pattern) -> Iterator[Record]:
    same_turn: set[str] = set()
    if sid is not None and sid != "-":  # --sid - 是"没有会话号的记录"，不做同 turn 的扩展
        same_turn = {r.turn for r in iter_records(paths) if r.sid == sid and r.turn != "-"}
    for rec in iter_records(paths):
        if sid is not None and rec.sid != sid and rec.turn not in same_turn:
            continue
        if uid is not None and rec.uid != uid:
            continue
        if turn is not None and rec.turn != turn:
            continue
        if _LEVELS.get(rec.level, 0) < minimum:
            continue
        if since is not None and rec.ts < since:
            continue
        if until is not None and rec.ts > until:
            continue
        if pattern is not None and not pattern.search(rec.text()):
            continue
        yield rec


# ── 输出 ──


def _char_width(ch: str) -> int:
    if unicodedata.category(ch) in ("Mn", "Me", "Cf"):
        return 0
    return 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1


def display_width(text: str) -> int:
    return sum(_char_width(ch) for ch in text)


def _cut(text: str, columns: int) -> str:
    """按显示宽度截取，不拆开宽字符。"""
    used = 0
    out: list[str] = []
    for ch in text:
        used += _char_width(ch)
        if used > columns:
            break
        out.append(ch)
    return "".join(out)


def _short_name(name: str) -> str:
    name = name[4:] if name.startswith("app.") else name
    return name if len(name) <= _NAME_WIDTH else "…" + name[-(_NAME_WIDTH - 1) :]


def fold(rec: Record, columns: int) -> str:
    prefix = (
        f"{rec.ts[11:]} {_LEVEL_ABBR.get(rec.level, rec.level[:5]):<5} {_short_name(rec.name):<{_NAME_WIDTH}} "
        f"{rec.sid:<8} {rec.turn:<6} | "
    )
    room = max(columns - display_width(prefix), _MIN_ROOM)
    extra_lines = len(rec.lines) - 1
    if extra_lines == 0 and display_width(rec.msg) <= room:
        return prefix + rec.msg  # 放得下就原样，不加标注
    suffix = f"…(共 {rec.size()} 字符" + (f"，{len(rec.lines)} 行" if extra_lines else "") + ")"
    suffix_width = display_width(suffix)
    if extra_lines and display_width(rec.msg) + 1 + suffix_width <= room:
        return prefix + rec.msg + " " + suffix  # 首行放得下，标注只说明后面还有几行
    return prefix + _cut(rec.msg, max(room - suffix_width, _MIN_TEXT)) + suffix


def _write(text: str) -> None:
    sys.stdout.write(text + "\n")


def print_records(records: Iterable[Record], *, full: bool, columns: int) -> int:
    count = 0
    last_day = ""
    for rec in records:
        count += 1
        if full:
            _write(rec.text())
            continue
        if rec.ts[:10] != last_day:
            last_day = rec.ts[:10]
            _write(f"── {last_day} ──")
        _write(fold(rec, columns))
    return count


def _pad(text: str, width: int) -> str:
    return text + " " * max(width - display_width(text), 0)


def print_sessions(records: Iterable[Record]) -> int:
    """每个 sid 一行：首末时间、turn 数、WARNING / ERROR 数；最近活动的在前，没有会话号（sid=-）的记录单独一行放最后。"""
    sessions: dict[str, dict] = {}
    for rec in records:
        info = sessions.setdefault(
            rec.sid, {"uid": "-", "first": rec.ts, "last": rec.ts, "turns": set(), "warn": 0, "error": 0}
        )
        if info["uid"] == "-" and rec.sid != "-":
            info["uid"] = rec.uid
        info["last"] = max(info["last"], rec.ts)
        info["first"] = min(info["first"], rec.ts)
        if rec.turn != "-":
            info["turns"].add(rec.turn)
        if rec.level == "WARNING":
            info["warn"] += 1
        elif rec.level in ("ERROR", "CRITICAL"):
            info["error"] += 1
    if not sessions:
        return 0
    ordered = sorted((s for s in sessions if s != "-"), key=lambda s: sessions[s]["last"], reverse=True)
    ordered += ["-"] if "-" in sessions else []
    rows = [("SID", "UID", "首条", "末条", "TURN", "WARN", "ERROR")]
    for sid in ordered:
        info = sessions[sid]
        rows.append(
            (
                sid,
                info["uid"],
                info["first"][5:19],
                info["last"][5:19],
                str(len(info["turns"])),
                str(info["warn"]),
                str(info["error"]),
            )
        )
    widths = [max(display_width(row[i]) for row in rows) for i in range(len(rows[0]))]
    for row in rows:
        _write("  ".join(_pad(cell, widths[i]) for i, cell in enumerate(row)).rstrip())
    return len(rows) - 1


# ── 入口 ──


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="按 sid / uid / turn / 级别 / 时间 / 关键字查看 logs/bot.log*。",
        epilog="--sid 会带上与该会话同属一个 turn 的其他记录。--tail 对 --list-sessions 不生效。",
    )
    parser.add_argument("--sid", help="会话号（日志里显示前 8 位，贴整串也行；写 - 表示没有会话号的记录）")
    parser.add_argument("--uid", help="用户：owner / cli-… 原样，QQ openid 取前 8 位（贴整串也行）")
    parser.add_argument("--turn", help="一条入站消息的 turn 号（6 位十六进制）")
    parser.add_argument("--level", type=str.upper, choices=list(_LEVELS), help="最低级别，如 WARNING 即 WARNING 及以上")
    parser.add_argument("--grep", help="正则，忽略大小写，匹配整条记录（含 traceback 续行）")
    parser.add_argument("--since", help="起始时间：30m / 2h / 1d、HH:MM、YYYY-MM-DD [HH:MM[:SS]]")
    parser.add_argument("--until", help="截止时间（写法同 --since；只写日期表示含当天）")
    parser.add_argument("--tail", type=int, metavar="N", help="过滤之后只留最后 N 条")
    parser.add_argument(
        "--list-sessions", action="store_true", help="列出每个会话的首末时间、turn 数、WARNING / ERROR 数"
    )
    parser.add_argument(
        "--file", action="append", metavar="PATH", help="日志文件（可重复、可带通配符）；默认 logs/bot.log*"
    )
    parser.add_argument("--full", action="store_true", help="原样输出整条记录，不折叠")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        paths = resolve_files(args.file)
    except FileNotFoundError as e:
        sys.stderr.write(f"找不到日志文件：{e}（用 --file 指定）\n")
        return 2
    try:
        records = select(args, paths, datetime.now())
        if args.tail is not None and not args.list_sessions:
            records = iter(list(records)[-args.tail :] if args.tail > 0 else [])
        if args.list_sessions:
            count = print_sessions(records)
        else:
            count = print_records(records, full=args.full, columns=shutil.get_terminal_size((120, 24)).columns)
    except (re.error, ValueError) as e:
        sys.stderr.write(f"参数有误：{e}\n")
        return 2
    if count == 0:
        sys.stderr.write("没有匹配的记录\n")
        return 1
    return 0


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    try:
        sys.exit(main())
    except BrokenPipeError:  # 下游（如 head）提前关闭：静默退出
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        sys.exit(0)
