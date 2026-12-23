"""scripts/trace_view.py（原生 pytest，共享道）：list 过滤与隐藏斜杠命令、show Markdown 导出、未结束/撞额度/未执行标记。

纯标准库脚本，按文件路径加载（参照 tests/test_log_view.py）。
"""

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def tv():
    spec = importlib.util.spec_from_file_location("trace_view_under_test", ROOT / "scripts" / "trace_view.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_trace(base: Path, day: str, filename: str, events: list[dict]) -> Path:
    folder = base / day
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / filename
    path.write_text("\n".join(json.dumps(e, ensure_ascii=False) for e in events) + "\n", encoding="utf-8")
    return path


def _make_dataset(base: Path) -> Path:
    # 1. 斜杠命令：正常结束且没调过模型 -> 默认隐藏
    _write_trace(
        base,
        "2026-12-22",
        "090000-cmd001.jsonl",
        [
            {
                "event": "turn_start",
                "time": "2026-12-22 09:00:00.000",
                "turn": "cmd001",
                "sid": "11111111aaaa",
                "uid": "owner",
                "channel": "chat",
                "user_text": "/new",
                "image_count": 0,
            },
            {
                "event": "turn_end",
                "time": "2026-12-22 09:00:00.050",
                "turn": "cmd001",
                "sid": "22222222bbbb",
                "outcome": "ok",
                "awaiting_approval": False,
                "dur": 0.05,
                "reply_text": "已新建会话",
                "unended": [],
            },
        ],
    )
    # 2. 超时回合：含并行派活、未结束调用、thinking、派活正文
    _write_trace(
        base,
        "2026-12-23",
        "100000-tm0001.jsonl",
        [
            {
                "event": "turn_start",
                "time": "2026-12-23 10:00:00.000",
                "turn": "tm0001",
                "sid": "",
                "uid": "owner",
                "channel": "web",
                "deploy_mode": "desktop",
                "git": "abc1234",
                "user_text": "帮我把 a.pdf 转成 markdown",
                "image_count": 1,
            },
            {
                "event": "llm_start",
                "time": "2026-12-23 10:00:00.100",
                "run_id": "r-sup-1",
                "ns": "model:1",
                "agent": "主管",
                "model": "sup-m",
                "new_messages": [
                    {"type": "system", "hash": "s1", "content": "system prompt secret hidden"},
                    {"type": "human", "id": "h0", "content": "旧历史问题"},
                    {"type": "ai", "id": "a0", "content": "旧历史回答"},
                    {
                        "type": "tool",
                        "id": "tm0",
                        "name": "task",
                        "tool_call_id": "old-t",
                        "status": "error",
                        "content": "TOOL_RESULT_FULL_" + ("Z" * 700),
                    },
                    {
                        "type": "human",
                        "id": "h1",
                        "content": "<previous_turn_status>\n上一轮超时\n</previous_turn_status>\n\n帮我把 a.pdf 转成 markdown",
                    },
                ],
            },
            {
                "event": "llm_end",
                "time": "2026-12-23 10:00:00.400",
                "run_id": "r-sup-1",
                "ns": "model:1",
                "agent": "主管",
                "model": "sup-m",
                "content": "PREAMBLE_TEXT",
                "thinking": ["我先派 FileAgent"],
                "tool_calls": [
                    {"id": "tc1", "name": "task", "args": {"subagent_type": "FileAgent", "description": "转 md"}},
                ],
                "stop_reason": "tool_use",
                "usage": {"input_tokens": 200, "output_tokens": 30, "cache_read": 50},
                "dur": 0.3,
            },
            {
                "event": "tool_start",
                "time": "2026-12-23 10:00:00.410",
                "run_id": "r-task-1",
                "ns": "tools:1",
                "agent": "主管",
                "name": "task",
                "tool_call_id": "tc1",
                "subagent_type": "FileAgent",
                "target_agent": "FileAgent#1",
                "args": {"subagent_type": "FileAgent", "description": "转 md"},
            },
            {
                "event": "tool_start",
                "time": "2026-12-23 10:00:00.600",
                "run_id": "r-sub-tool",
                "ns": "tools:1|tools:2",
                "agent": "FileAgent#1",
                "name": "convert_pdf",
                "tool_call_id": "sc1",
                "args": {"path": "a.pdf"},
            },
            {
                "event": "turn_end",
                "time": "2026-12-23 10:00:03.000",
                "turn": "tm0001",
                "sid": "99999999cccc",
                "outcome": "timeout",
                "awaiting_approval": False,
                "dur": 3.0,
                "reply_text": "这次处理超时了",
                "unended": [
                    {"kind": "tool", "run_id": "r-task-1", "name": "task", "agent": "主管", "elapsed": 2.59},
                    {
                        "kind": "tool",
                        "run_id": "r-sub-tool",
                        "name": "convert_pdf",
                        "agent": "FileAgent#1",
                        "elapsed": 2.4,
                    },
                ],
            },
        ],
    )
    # 3. 撞额度 + 请求了但没执行
    _write_trace(
        base,
        "2026-12-23",
        "100500-lim001.jsonl",
        [
            {
                "event": "turn_start",
                "time": "2026-12-23 10:05:00.000",
                "turn": "lim001",
                "sid": "33333333dddd",
                "uid": "MEMBER01",
                "channel": "scheduled",
                "user_text": "连续调用",
                "image_count": 0,
            },
            {
                "event": "llm_end",
                "time": "2026-12-23 10:05:00.200",
                "run_id": "r-l1",
                "ns": "model:1",
                "agent": "主管",
                "model": "m",
                "content": "",
                "thinking": [],
                "tool_calls": [
                    {"id": "p2", "name": "ping", "args": {}},
                    {"id": "ghost", "name": "never_ran", "args": {}},
                ],
                "stop_reason": "tool_use",
                "usage": {},
                "dur": 0.2,
            },
            {
                "event": "llm_start",
                "time": "2026-12-23 10:05:00.250",
                "run_id": "r-l2",
                "ns": "model:2",
                "agent": "主管",
                "model": "m",
                "new_messages": [
                    {
                        "type": "tool",
                        "id": "tm-lim",
                        "tool_call_id": "p2",
                        "status": "error",
                        "content": "Tool call limit exceeded",
                    }
                ],
            },
            {
                "event": "turn_end",
                "time": "2026-12-23 10:05:00.400",
                "turn": "lim001",
                "sid": "33333333dddd",
                "outcome": "ok",
                "awaiting_approval": False,
                "dur": 0.4,
                "reply_text": "LONG_REPLY_" + ("R" * 700),
                "unended": [],
            },
        ],
    )
    return base


def _run(tv, capsys, *argv):
    code = tv.main(list(argv))
    cap = capsys.readouterr()
    return code, cap.out, cap.err


def test_list_hides_trivial_commands_by_default_and_shows_with_all(tv, tmp_path, capsys):
    base = _make_dataset(tmp_path / "traces")
    code, out, _ = _run(tv, capsys, "--dir", str(base), "list")
    assert code == 0
    assert "cmd001" not in out
    assert "tm0001" in out and "99999999" in out and "未结束,出错" in out
    assert "lim001" in out and "撞额度" in out and "scheduled" in out

    # --all 显示斜杠命令；--dir 也可以写在子命令后面
    code2, out2, _ = _run(tv, capsys, "list", "--dir", str(base), "--all")
    assert code2 == 0 and "cmd001" in out2 and "22222222" in out2


def test_list_filters_by_outcome_since_and_grep(tv, tmp_path, capsys):
    base = _make_dataset(tmp_path / "traces")
    code, out, _ = _run(tv, capsys, "--dir", str(base), "list", "--outcome", "timeout")
    assert code == 0 and "tm0001" in out and "lim001" not in out

    code2, out2, _ = _run(tv, capsys, "--dir", str(base), "list", "--since", "2026-12-23", "--all")
    assert code2 == 0 and "cmd001" not in out2 and "tm0001" in out2 and "lim001" in out2

    code3, out3, _ = _run(tv, capsys, "--dir", str(base), "list", "--grep", "a\\.pdf")
    assert code3 == 0 and "tm0001" in out3 and "lim001" not in out3

    code4, out4, err4 = _run(tv, capsys, "--dir", str(base), "list", "--outcome", "recursion_limit")
    assert code4 == 1 and out4 == "" and "没有匹配" in err4


def test_show_renders_context_indent_thinking_and_unended(tv, tmp_path, capsys):
    base = _make_dataset(tmp_path / "traces")
    code, out, _ = _run(tv, capsys, "--dir", str(base), "show", "tm0001")
    assert code == 0
    assert "# 回合 `tm0001`" in out
    assert "系统提示：1 条；旧历史：2 条" in out
    assert "system prompt secret hidden" not in out  # 旧历史/系统提示只给条数
    assert "<previous_turn_status>" in out  # 注入块给全文
    assert "TOOL_RESULT_FULL_" + ("Z" * 700) in out  # 工具结果给全文（不截断）
    assert "PREAMBLE_TEXT" in out
    assert "我先派 FileAgent" in out
    assert "  - `[10:00:00.600]` **FileAgent#1** 工具开始 `convert_pdf`" in out  # 按 agent 缩进
    assert "**[未结束]**" in out
    assert "### 未结束的调用" in out


def test_show_marks_unexecuted_and_limit_calls_and_supports_full_and_output_file(tv, tmp_path, capsys):
    base = _make_dataset(tmp_path / "traces")
    code, out, _ = _run(tv, capsys, "--dir", str(base), "show", "lim001")
    assert code == 0
    assert "**[撞额度]**" in out
    assert "**[未执行]**" in out
    assert "### 模型请求了但未执行的调用" in out
    assert "加 --full 查看全文" in out
    assert "LONG_REPLY_" + ("R" * 700) not in out

    dest = tmp_path / "out" / "lim.md"
    code2, out2, err2 = _run(tv, capsys, "--dir", str(base), "show", "lim001", "--full", "-o", str(dest))
    assert code2 == 0 and out2 == "" and "已写入" in err2
    full_md = dest.read_text(encoding="utf-8")
    assert "LONG_REPLY_" + ("R" * 700) in full_md
    assert "加 --full 查看全文" not in full_md


def test_show_missing_dir_missing_turn_and_prefix_errors(tv, tmp_path, capsys):
    code, _, err = _run(tv, capsys, "--dir", str(tmp_path / "missing"), "list")
    assert code == 2 and "找不到轨迹目录" in err

    base = _make_dataset(tmp_path / "traces")
    code2, _, err2 = _run(tv, capsys, "--dir", str(base), "show", "nope")
    assert code2 == 1 and "找不到回合" in err2

    code3, _, _ = _run(tv, capsys, "--dir", str(base), "show", "tm0")
    assert code3 == 0  # 唯一前缀可匹配


def test_show_handles_missing_turn_end_and_bad_json_lines(tv, tmp_path, capsys):
    base = tmp_path / "traces"
    folder = base / "2026-12-23"
    folder.mkdir(parents=True)
    (folder / "110000-crash1.jsonl").write_text(
        json.dumps({"event": "turn_start", "time": "2026-12-23 11:00:00.000", "turn": "crash1", "user_text": "hi"})
        + "\n{broken json\n",
        encoding="utf-8",
    )
    code, out, _ = _run(tv, capsys, "--dir", str(base), "show", "crash1")
    assert code == 0
    assert "未收到 `turn_end` 事件" in out
    assert "跳过 1 行损坏 JSON" in out
