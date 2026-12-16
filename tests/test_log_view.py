"""scripts/log_view.py（原生 pytest，共享道）：切分记录、各项过滤、折叠 / 展开输出、--list-sessions、切分文件的顺序。
纯标准库脚本，按文件路径加载；样例日志在 tmp_path 里合成，另用真正的 FileFormatter 核对行格式没有漂移。

  1  解析：TAB 续行归上一条、残行归上一条、第一条之前的残行丢弃、CRLF 文件；真 FileFormatter 的输出能被解析
  2  文件：默认 logs/bot.log*，切分文件按日期从旧到新、当天最后；--file 通配；找不到报错
  3  过滤：--sid（含同 turn 的记录、贴整串）/ --uid / --turn / --level / --grep / --since / --until / --tail，及其组合
  4  时间写法：相对 / HH:MM / 日期 / 日期时间，非法写法
  5  输出：80 / 120 列下短消息完整显示、消息至少留 60 列（窄终端上行会超宽）、截断才加标注且标注不挤占正文、
     末尾标注字符数与行数、换天分隔行；--full 与文件原样一致
  6  --list-sessions：计数、排序、无会话行放最后、各列按显示宽度对齐
  7  与 app.logging_config 的显示规则（sid / uid 缩短）一致
"""

import importlib.util
import logging
import re
import sys
from datetime import datetime
from pathlib import Path

import pytest

from app import logging_config as lc

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def lv():
    spec = importlib.util.spec_from_file_location("log_view_under_test", ROOT / "scripts" / "log_view.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def line(ts, level="INFO", name="app.x", sid="-", uid="-", turn="-", msg="m"):
    return f"2026-12-16 {ts} {level:<8} {name}  sid={sid} uid={uid} turn={turn} | {msg}"


TRACE = ["\tTraceback (most recent call last):", '\t  File "x.py", line 1, in f', "\tRuntimeError: boom"]
LONG_MSG = "工具返回：" + "很长的内容" * 400  # 2005 个字符

DATASET = [
    line("14:00:00.000", sid="aaaaaaaa", uid="owner", turn="000001", msg="alpha"),
    line("14:00:01.000", "WARNING", sid="aaaaaaaa", uid="owner", turn="000001", msg="Beta fail"),
    line("14:01:00.000", sid="-", uid="owner", turn="000001", msg="reply sent"),
    line("14:02:00.000", "ERROR", "app.services.chat_steering", "bbbbbbbb", "MEMBERAA", "000002", "gamma"),
    *TRACE,
    line("14:03:00.000", sid="-", uid="cli-alice", turn="000003", msg="cli msg"),
    line("15:00:00.000", "DEBUG", sid="bbbbbbbb", uid="MEMBERAA", turn="000004", msg="delta"),
]


@pytest.fixture
def log_file(tmp_path):
    path = tmp_path / "bot.log"
    path.write_text("\n".join(DATASET) + "\n", encoding="utf-8")
    return path


def run(lv, capsys, *argv):
    code = lv.main(list(argv))
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def messages(out: str) -> list[str]:
    """--full 的输出里每条记录首行的消息正文。"""
    return [m[1] for ln in out.split("\n") if (m := re.search(r" \| (.*)$", ln)) and not ln.startswith("\t")]


# ── 1 解析 ──


def test_continuations_and_stray_lines_attach_to_the_previous_record(lv, tmp_path):
    path = tmp_path / "bot.log"
    path.write_text(
        "残行，第一条之前，应当丢弃\n"
        + line("14:00:00.000", msg="one")
        + "\n\ttab\n游离的一行\n"
        + line("14:00:01.000", msg="two")
        + "\n",
        encoding="utf-8",
    )
    first, second = list(lv.iter_records([path]))
    assert first.lines == [line("14:00:00.000", msg="one"), "\ttab", "游离的一行"]
    assert second.msg == "two" and second.lines == [line("14:00:01.000", msg="two")]


def test_crlf_files_parse_cleanly(lv, tmp_path):
    path = tmp_path / "bot.log"
    path.write_bytes((line("14:00:00.000", msg="one") + "\r\n\ttab\r\n").encode("utf-8"))
    (rec,) = lv.iter_records([path])
    assert rec.msg == "one" and rec.lines[1] == "\ttab"


def test_output_of_the_real_file_formatter_is_parsed(lv, tmp_path):
    try:
        raise RuntimeError("boom")
    except RuntimeError:
        exc_info = sys.exc_info()
    record = logging.LogRecord(
        "app.services.chat_steering", logging.ERROR, __file__, 1, "处理失败\n第二行", (), exc_info
    )
    record.sid, record.uid, record.turn = "3f9a1c2e", "owner", "a1b2c3"
    path = tmp_path / "bot.log"
    path.write_text(lc.FileFormatter().format(record) + "\n", encoding="utf-8")
    (rec,) = lv.iter_records([path])
    assert (rec.level, rec.name, rec.sid, rec.uid, rec.turn) == (
        "ERROR",
        "app.services.chat_steering",
        "3f9a1c2e",
        "owner",
        "a1b2c3",
    )
    assert rec.msg == "处理失败\\n第二行"  # 消息里的换行在文件里是字面量 \n
    assert len(rec.lines) > 1 and all(ln.startswith("\t") for ln in rec.lines[1:])
    assert "RuntimeError: boom" in rec.text()


# ── 2 文件 ──


def test_rotated_files_come_oldest_first_and_today_last(lv, tmp_path):
    for name in ("bot.log", "bot.log.2026-12-15", "bot.log.2026-12-14", "other.log"):
        (tmp_path / name).write_text(line("14:00:00.000", msg=name) + "\n", encoding="utf-8")
    got = lv.resolve_files([str(tmp_path / "bot.log*")])
    assert [p.name for p in got] == ["bot.log.2026-12-14", "bot.log.2026-12-15", "bot.log"]


def test_default_files_are_logs_bot_log_star(lv, tmp_path, monkeypatch):
    (tmp_path / "bot.log").write_text("", encoding="utf-8")
    (tmp_path / "bot.log.2026-12-15").write_text("", encoding="utf-8")
    monkeypatch.setattr(lv, "DEFAULT_LOG", tmp_path / "bot.log")
    assert [p.name for p in lv.resolve_files(None)] == ["bot.log.2026-12-15", "bot.log"]


def test_missing_file_is_a_usage_error(lv, capsys, tmp_path):
    code, out, err = run(lv, capsys, "--file", str(tmp_path / "nope.log"))
    assert code == 2 and out == "" and "找不到日志文件" in err


# ── 3 过滤 ──


@pytest.mark.parametrize(
    "args, expected",
    [
        (["--sid", "aaaaaaaa"], ["alpha", "Beta fail", "reply sent"]),  # 同 turn 的 sid=- 记录一并带上
        (["--sid", "aaaaaaaa" + "0123456789abcdef01234567"], ["alpha", "Beta fail", "reply sent"]),  # 贴整串也行
        (["--sid", "bbbbbbbb"], ["gamma", "delta"]),
        (["--sid", "-"], ["reply sent", "cli msg"]),
        (["--uid", "owner"], ["alpha", "Beta fail", "reply sent"]),
        (["--uid", "MEMBERAAA0001"], ["gamma", "delta"]),  # openid 缩短成前 8 位
        (["--uid", "cli-alice"], ["cli msg"]),
        (["--turn", "000001"], ["alpha", "Beta fail", "reply sent"]),
        (["--level", "WARNING"], ["Beta fail", "gamma"]),
        (["--level", "error"], ["gamma"]),
        (["--grep", "beta|GAMMA"], ["Beta fail", "gamma"]),  # 正则，忽略大小写
        (["--grep", "Traceback"], ["gamma"]),  # 续行也参与匹配
        (["--since", "2026-12-16 14:01", "--until", "2026-12-16 14:02:59"], ["reply sent", "gamma"]),
        (
            ["--until", "2026-12-16"],
            ["alpha", "Beta fail", "reply sent", "gamma", "cli msg", "delta"],
        ),  # 只写日期含当天
        (["--tail", "2"], ["cli msg", "delta"]),
        (["--sid", "aaaaaaaa", "--level", "WARNING"], ["Beta fail"]),
        (["--uid", "owner", "--grep", "reply"], ["reply sent"]),
    ],
)
def test_filters(lv, capsys, log_file, args, expected):
    code, out, _ = run(lv, capsys, "--file", str(log_file), "--full", *args)
    assert code == 0
    assert messages(out) == expected


def test_closure_does_not_pull_in_other_turns(lv, capsys, log_file):
    _, out, _ = run(lv, capsys, "--file", str(log_file), "--full", "--sid", "bbbbbbbb")
    assert "reply sent" not in out and "cli msg" not in out  # 000001 / 000003 与该会话无关


def test_tail_zero_and_no_match_exit_one(lv, capsys, log_file):
    for args in (["--tail", "0"], ["--turn", "ffffff"], ["--until", "2026-12-15"]):
        code, out, err = run(lv, capsys, "--file", str(log_file), *args)
        assert code == 1 and out == "" and "没有匹配的记录" in err, args


def test_bad_arguments_exit_two(lv, capsys, log_file):
    for args in (["--grep", "("], ["--since", "昨天"], ["--until", "2026-13-45"]):
        code, out, err = run(lv, capsys, "--file", str(log_file), *args)
        assert code == 2 and "参数有误" in err, args
    with pytest.raises(SystemExit) as exc:
        lv.main(["--file", str(log_file), "--level", "LOUD"])
    assert exc.value.code == 2


# ── 4 时间写法 ──


@pytest.mark.parametrize(
    "spec, end, expected",
    [
        ("30m", False, "2026-12-16 14:00:15.000"),
        ("2h", False, "2026-12-16 12:30:15.000"),
        ("1d", False, "2026-12-15 14:30:15.000"),
        ("45s", False, "2026-12-16 14:29:30.000"),
        ("09:05", False, "2026-12-16 09:05:00.000"),
        ("9:05:30", False, "2026-12-16 09:05:30.000"),
        ("2026-12-14", False, "2026-12-14 00:00:00.000"),
        ("2026-12-14", True, "2026-12-14 23:59:59.999"),
        ("2026-12-14 08:30", False, "2026-12-14 08:30:00.000"),
        ("2026-12-14T08:30:07", False, "2026-12-14 08:30:07.000"),
    ],
)
def test_parse_when(lv, spec, end, expected):
    assert lv.parse_when(spec, datetime(2026, 12, 16, 14, 30, 15), end=end) == expected


@pytest.mark.parametrize("spec", ["昨天", "25:00", "2026-13-01", "", "10x"])
def test_parse_when_rejects_garbage(lv, spec):
    with pytest.raises(ValueError):
        lv.parse_when(spec, datetime(2026, 12, 16, 14, 30, 15))


# ── 5 输出 ──


SHORT_MSG = "收到消息 text=帮我查一下明天台北的天气 images=0"  # 31 个字符、47 列：手动验证时在 80 列下被截成 "收到消…"
PREFIX_COLUMNS = 60  # 紧凑前缀的显示宽度
MIN_ROOM = 60  # 前缀之后给"消息 + 标注"至少留的列数


def fold_all(lv, tmp_path, columns, *rows):
    path = tmp_path / "fold.log"
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return [lv.fold(rec, columns) for rec in lv.iter_records([path])]


@pytest.mark.parametrize("columns", [80, 120])
def test_folded_output_marks_what_was_cut_and_keeps_the_message_readable(lv, capsys, tmp_path, monkeypatch, columns):
    monkeypatch.setenv("COLUMNS", str(columns))
    path = tmp_path / "bot.log"
    rows = [
        line("14:00:00.000", sid="3f9a1c2e", uid="owner", turn="a1b2c3", msg="短消息"),
        line("14:00:01.000", name="app.runtime.cli_logger", sid="3f9a1c2e", uid="owner", turn="a1b2c3", msg=LONG_MSG),
        line("14:00:02.000", "ERROR", "app.services.chat_steering", "3f9a1c2e", "owner", "a1b2c3", "处理失败 boom"),
        *TRACE,
        line("14:00:03.000", name="app.services.scheduler_service", sid="3f9a1c2e", uid="owner", turn="a1b2c3"),
    ]
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    code, out, _ = run(lv, capsys, "--file", str(path))
    assert code == 0
    folded = out.rstrip("\n").split("\n")
    assert folded[0] == "── 2026-12-16 ──"
    limit = max(columns, PREFIX_COLUMNS + MIN_ROOM)  # 窄终端上行会比终端宽，但不会超过这个值
    assert all(lv.display_width(ln) <= limit for ln in folded), [ln for ln in folded if lv.display_width(ln) > limit]
    short, long_, failed, last = folded[1:]
    assert short.startswith("14:00:00.000 INFO  x ") and short.endswith("| 短消息")  # app.x 去掉 app. 前缀
    assert "uid" not in short and "2026-12-16" not in short  # 紧凑前缀：没有日期、没有 uid
    assert long_.endswith(f"…(共 {len(LONG_MSG)} 字符)") and "runtime.cli_logger" in long_
    assert failed.endswith(f"…(共 {len('处理失败 boom') + sum(len(t) for t in TRACE)} 字符，4 行)")
    assert failed.split(" | ", 1)[1].startswith("处理失败 boom ")  # 首行消息放得下就完整保留
    assert "ERROR" in failed and "services.chat_steering" in failed
    assert last.split(" | ")[0].count("…") == 1  # 过长的模块名从左边截断，保留末尾


@pytest.mark.parametrize("columns", [80, 120])
def test_short_message_is_shown_in_full_without_a_marker(lv, tmp_path, columns):
    assert len(SHORT_MSG) == 31
    (folded,) = fold_all(lv, tmp_path, columns, line("14:03:21.049", name="plugins.chat", turn="a1b2c3", msg=SHORT_MSG))
    assert folded == f"14:03:21.049 INFO  {'plugins.chat':<22} {'-':<8} a1b2c3 | {SHORT_MSG}"


@pytest.mark.parametrize("columns", [80, 120, 200])
def test_marker_only_appears_once_the_message_no_longer_fits_and_fills_the_budget(lv, tmp_path, columns):
    room = max(columns - PREFIX_COLUMNS, MIN_ROOM)  # 80 列的终端也按 60 算，120 列正好 60，200 列是 140
    fits, over = fold_all(
        lv,
        tmp_path,
        columns,
        line("14:00:00.000", msg="a" * room),
        line("14:00:01.000", msg="a" * (room + 1)),
    )
    assert fits.endswith(" | " + "a" * room) and "…" not in fits
    marker = f"…(共 {room + 1} 字符)"
    assert over.endswith(marker) and over.count("…") == 1
    assert lv.display_width(over) == PREFIX_COLUMNS + room  # 正文加标注正好填满预算
    text = over.split(" | ", 1)[1][: -len(marker)]
    assert text == "a" * (room - lv.display_width(marker))  # 标注占多少列，正文就让多少列，不多不少


def test_a_long_marker_never_squeezes_the_text_below_forty_columns(lv, tmp_path):
    rows = [line("14:00:00.000", msg="x" * 200000), *["\ty"] * 1500]
    (folded,) = fold_all(lv, tmp_path, 80, *rows)
    marker = "…(共 203000 字符，1501 行)"  # 26 列：60 - 26 = 34 < 40
    assert folded.endswith(marker)
    assert folded.split(" | ", 1)[1] == "x" * 40 + marker


def test_day_change_gets_a_separator(lv, capsys, tmp_path):
    path = tmp_path / "bot.log"
    path.write_text(
        line("23:59:59.000", msg="a") + "\n" + line("00:00:01.000", msg="b").replace("2026-12-16", "2026-12-17") + "\n",
        encoding="utf-8",
    )
    _, out, _ = run(lv, capsys, "--file", str(path))
    assert [ln for ln in out.split("\n") if ln.startswith("──")] == ["── 2026-12-16 ──", "── 2026-12-17 ──"]


def test_full_is_the_file_verbatim(lv, capsys, log_file):
    _, out, _ = run(lv, capsys, "--file", str(log_file), "--full")
    assert out == "\n".join(DATASET) + "\n"


def test_wide_characters_are_not_split_or_miscounted(lv):
    assert lv.display_width("你好a") == 5 and lv.display_width("a\u0301") == 1 and lv.display_width("⚠\ufe0f") == 1
    assert lv._cut("你好世界", 5) == "你好" and lv._cut("你好世界", 4) == "你好" and lv._cut("abc", 0) == ""


# ── 6 --list-sessions ──


def test_list_sessions(lv, capsys, tmp_path):
    path = tmp_path / "bot.log"
    rows = [
        line("14:00:00.000", sid="aaaaaaaa", uid="owner", turn="000001", msg="a"),
        line("14:00:01.000", "WARNING", sid="aaaaaaaa", uid="owner", turn="000001", msg="b"),
        line("14:00:02.000", "ERROR", sid="aaaaaaaa", uid="owner", turn="000002", msg="c"),
        line("14:00:03.000", "CRITICAL", sid="aaaaaaaa", uid="owner", turn="000002", msg="d"),
        line("14:10:00.000", sid="bbbbbbbb", uid="MEMBERAA", turn="000003", msg="e"),
        line("13:00:00.000", "WARNING", sid="-", uid="-", turn="-", msg="startup"),
        line("14:20:00.000", sid="-", uid="owner", turn="000004", msg="no session"),
    ]
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    code, out, _ = run(lv, capsys, "--file", str(path), "--list-sessions", "--tail", "1")  # --tail 对它不生效
    assert code == 0
    header, *body = out.rstrip("\n").split("\n")
    pattern = re.compile(
        r"(\S+)\s+(\S+)\s+(\d\d-\d\d \d\d:\d\d:\d\d)\s+(\d\d-\d\d \d\d:\d\d:\d\d)\s+(\d+)\s+(\d+)\s+(\d+)"
    )
    parsed = [pattern.fullmatch(ln) for ln in body]
    assert all(parsed), body
    got = [(m[1], m[2], m[3], m[4], m[5], m[6], m[7]) for m in parsed]
    assert got == [
        ("bbbbbbbb", "MEMBERAA", "12-16 14:10:00", "12-16 14:10:00", "1", "0", "0"),  # 最近活动的在前
        ("aaaaaaaa", "owner", "12-16 14:00:00", "12-16 14:00:03", "2", "1", "2"),  # CRITICAL 计入 ERROR 列
        ("-", "-", "12-16 13:00:00", "12-16 14:20:00", "1", "1", "0"),  # 没有会话号的记录单独一行放最后
    ]
    assert header.startswith("SID") and "首条" in header and header.endswith("ERROR")


def test_list_sessions_columns_line_up_by_display_width(lv, capsys, tmp_path):
    path = tmp_path / "bot.log"
    rows = [
        line("14:00:00.000", sid="aaaaaaaa", uid="owner", turn="000001", msg="a"),
        line("14:00:01.000", "ERROR", sid="bbbbbbbb", uid="MEMBERAA", turn="000002", msg="b"),
        line("14:00:02.000", "WARNING", sid="-", uid="-", turn="-", msg="c"),
    ]
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    _, out, _ = run(lv, capsys, "--file", str(path), "--list-sessions")
    header, *body = out.rstrip("\n").split("\n")
    assert header.split() == ["SID", "UID", "首条", "末条", "TURN", "WARN", "ERROR"]  # 表头每个词之间不多不少

    def grid(text):
        """显示列 → 该列上的字符；宽字符的第二列记成空串。"""
        cells, col = {}, 0
        for ch in text:
            width = lv._char_width(ch)
            cells[col] = ch
            for extra in range(1, width):
                cells[col + extra] = ""
            col += width
        return cells

    def token_starts(cells):
        return [c for c, ch in cells.items() if ch not in (" ", "") and (c == 0 or cells.get(c - 1, " ") == " ")]

    head = token_starts(grid(header))
    assert len(head) == 7
    for row in body:
        starts = token_starts(grid(row))
        for col in head:  # 每个表头词起头的那一列，数据行也得是一个词的开头
            assert col in starts, (col, row)


# ── 7 与 logging_config 的显示规则一致 ──


@pytest.mark.parametrize(
    "value",
    ["", "owner", "cli", "cli-alice", "MEMBERAAA0001", "3f9a1c2e5b6d4f7a8b9c0d1e2f3a4b5c", "abc", "-"],
)
def test_short_rules_match_logging_config(lv, value):
    assert lv.short_sid(value) == lc._short_sid(value)
    assert lv.short_uid(value) == lc._short_uid(value)
