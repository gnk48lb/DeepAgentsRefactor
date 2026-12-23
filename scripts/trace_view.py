"""结构化轨迹查看：列出并导出 {APP_LOG_DIR}/traces/YYYY-MM-DD/HHMMSS-<turn>.jsonl。

纯标准库，不 import app.*，不读 .env，Windows / Linux 都能跑。默认读 <仓库根>/logs/traces；
从服务器拷回本地后用 --dir 指向对应目录。

    python scripts/trace_view.py list                              列出回合（隐藏“正常结束且没调过模型”的斜杠命令）
    python scripts/trace_view.py list --all --since 2d             含斜杠命令，最近两天
    python scripts/trace_view.py list --outcome timeout            只看超时的回合
    python scripts/trace_view.py list --grep "pdf|预算"             按用户原话/回复/正文正则过滤
    python scripts/trace_view.py show a1b2c3                       导出单轮 Markdown 时间线到 stdout
    python scripts/trace_view.py show a1b2c3 d4e5f6 --full -o out.md
    python scripts/trace_view.py --dir ./server_traces list
"""

import argparse
import json
import os
import re
import sys
import unicodedata
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TRACES_DIR = ROOT / "logs" / "traces"

_RELATIVE = re.compile(r"^(\d+)([smhd])$")
_DATE_DIR = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_TRACE_FILE = re.compile(r"^(?P<hms>\d{6})-(?P<turn>[^.]+)\.jsonl$")
_INJECT_TAG_RE = re.compile(
    r"<(?P<tag>previous_turn_status|channel_context|scheduled_push_context|uploaded_files|long_term_memory)>"
    r"[\s\S]*?</(?P=tag)>"
)
_OUTCOME_LABELS = {
    "ok": "正常结束",
    "timeout": "超时中止",
    "user_stop": "用户中止",
    "recursion_limit": "步骤超限",
    "error": "异常结束",
}
_DEFAULT_BLOCK_CHARS = 600


# ── 显示宽度（与 log_view.py 一致）──


def _char_width(ch: str) -> int:
    if unicodedata.category(ch) in ("Mn", "Me", "Cf"):
        return 0
    return 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1


def display_width(text: str) -> int:
    return sum(_char_width(ch) for ch in text)


def _pad(text: str, width: int) -> str:
    return text + " " * max(width - display_width(text), 0)


def _cut(text: str, columns: int) -> str:
    used = 0
    out: list[str] = []
    for ch in text:
        used += _char_width(ch)
        if used > columns:
            break
        out.append(ch)
    return "".join(out)


def _one_line(text: Any) -> str:
    return " ".join(str(text if text is not None else "").split())


def _clip_chars(text: str, limit: int, *, full: bool) -> str:
    if full or limit <= 0 or len(text) <= limit:
        return text
    return f"{text[:limit]}\n…（共 {len(text)} 字符，加 --full 查看全文）"


def _fence(text: str, lang: str = "") -> str:
    ticks = "```"
    while ticks in text:
        ticks += "`"
    return f"{ticks}{lang}\n{text}\n{ticks}"


# ── 时间解析（与 log_view.py 一致）──


def parse_when(spec: str, now: datetime) -> str:
    """转成 'YYYY-MM-DD HH:MM:SS.mmm'，可直接按字典序比较。"""
    spec = spec.strip()
    relative = _RELATIVE.match(spec)
    if relative:
        unit = {"s": "seconds", "m": "minutes", "h": "hours", "d": "days"}[relative[2]]
        moment = now - timedelta(**{unit: int(relative[1])})
    elif re.fullmatch(r"\d{1,2}:\d{2}(:\d{2})?", spec):
        parts = [int(p) for p in spec.split(":")]
        moment = datetime.combine(now.date(), time(*parts))
    elif re.fullmatch(r"\d{4}-\d{2}-\d{2}", spec):
        moment = datetime.combine(date.fromisoformat(spec), time.min)
    else:
        moment = datetime.fromisoformat(spec.replace("T", " "))
    return moment.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]


# ── 读取与汇总 ──


class Trace:
    def __init__(self, path: Path, events: list[dict[str, Any]], bad_lines: int) -> None:
        self.path = path
        self.events = events
        self.bad_lines = bad_lines
        self.start = next((e for e in events if e.get("event") == "turn_start"), {})
        self.end = next((e for e in reversed(events) if e.get("event") == "turn_end"), {})
        match = _TRACE_FILE.match(path.name)
        fallback_turn = match["turn"] if match else path.stem
        self.turn = str(self.start.get("turn") or self.end.get("turn") or fallback_turn)
        self.time = str(self.start.get("time") or (events[0].get("time") if events else "") or "")
        self.sid = str(self.end.get("sid") or self.start.get("sid") or "-") or "-"
        self.uid = str(self.start.get("uid") or "-") or "-"
        self.channel = str(self.start.get("channel") or "-") or "-"
        self.deploy_mode = str(self.start.get("deploy_mode") or "")
        self.git = str(self.start.get("git") or "")
        self.user_text = str(self.start.get("user_text") or "")
        self.image_count = int(self.start.get("image_count") or 0)
        self.has_end = bool(self.end)
        self.awaiting_approval = bool(self.end.get("awaiting_approval"))
        self.outcome = str(self.end.get("outcome") or ("ok" if self.has_end else "incomplete"))
        self.dur = self.end.get("dur")
        self.reply_text = str(self.end.get("reply_text") or "")
        self.unended: list[dict[str, Any]] = list(self.end.get("unended") or [])

        self.llm_count = sum(1 for e in events if e.get("event") == "llm_start")
        self.tool_count = sum(1 for e in events if e.get("event") == "tool_start")
        self.started_call_ids = {str(e.get("tool_call_id") or "") for e in events if e.get("event") == "tool_start"}
        self.started_call_ids.discard("")
        self.unended_run_ids = {str(u.get("run_id") or "") for u in self.unended if u.get("run_id")}

        # 检测撞额度：ToolMessage 错误文本或 ModelCallLimitMiddleware 回复
        self.limit_call_ids: set[str] = set()
        self.hit_limit = False
        for e in events:
            if e.get("event") == "llm_start":
                for m in e.get("new_messages") or []:
                    if isinstance(m, dict) and m.get("type") == "tool":
                        content = _content_text(m.get("content", ""))
                        if "Tool call limit exceeded" in content:
                            self.hit_limit = True
                            cid = str(m.get("tool_call_id") or "")
                            if cid:
                                self.limit_call_ids.add(cid)
            elif e.get("event") == "llm_end":
                if "Model call limits exceeded" in str(e.get("content") or ""):
                    self.hit_limit = True
            elif e.get("event") == "tool_end":
                if "Tool call limit exceeded" in _content_text(e.get("result", "")):
                    self.hit_limit = True
            elif e.get("event") == "turn_end":
                if "Model call limits exceeded" in str(e.get("reply_text") or ""):
                    self.hit_limit = True

        self.has_error = self.outcome in ("error", "timeout", "recursion_limit") or any(
            (e.get("event") in ("llm_error", "tool_error") and not e.get("is_interrupt"))
            or (e.get("event") == "tool_end" and e.get("status") == "error")
            for e in events
        )
        self.has_unended = bool(self.unended) or not self.has_end

        flags: list[str] = []
        if self.has_unended:
            flags.append("未结束")
        if self.has_error:
            flags.append("出错")
        if self.hit_limit:
            flags.append("撞额度")
        if self.bad_lines:
            flags.append(f"坏行x{self.bad_lines}")
        self.flags = flags

    def outcome_display(self) -> str:
        if not self.has_end:
            return "未收尾"
        if self.awaiting_approval:
            return "等待授权"
        return _OUTCOME_LABELS.get(self.outcome, self.outcome)

    def unexecuted_calls(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for e in self.events:
            if e.get("event") != "llm_end":
                continue
            agent = str(e.get("agent") or "主管")
            for tc in e.get("tool_calls") or []:
                if not isinstance(tc, dict):
                    continue
                cid = str(tc.get("id") or "")
                if cid and cid not in self.started_call_ids:
                    reason = "撞额度" if cid in self.limit_call_ids else "未执行"
                    out.append({"id": cid, "name": str(tc.get("name") or ""), "agent": agent, "reason": reason})
        return out

    def is_trivial_command(self) -> bool:
        return self.has_end and self.outcome == "ok" and not self.awaiting_approval and self.llm_count == 0

    def search_blob(self) -> str:
        parts = [self.turn, self.sid, self.uid, self.user_text, self.reply_text]
        for e in self.events:
            ev = e.get("event")
            if ev == "llm_end":
                parts.append(str(e.get("content") or ""))
                for th in e.get("thinking") or []:
                    parts.append(str(th))
            elif ev == "tool_start":
                parts.append(str(e.get("name") or ""))
                parts.append(json.dumps(e.get("args", ""), ensure_ascii=False, default=str))
            elif ev == "tool_end":
                parts.append(_content_text(e.get("result", "")))
            elif ev in ("llm_error", "tool_error"):
                parts.append(str(e.get("error") or ""))
            elif ev == "llm_start":
                for m in e.get("new_messages") or []:
                    if isinstance(m, dict) and not m.get("ref"):
                        parts.append(_content_text(m.get("content", "")))
        return "\n".join(parts)


def _content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        pieces: list[str] = []
        for item in content:
            if isinstance(item, str):
                pieces.append(item)
            elif isinstance(item, dict):
                if item.get("type") == "image_url":
                    pieces.append("[图片]")
                elif "text" in item:
                    pieces.append(str(item["text"]))
                else:
                    pieces.append(json.dumps(item, ensure_ascii=False, default=str))
            else:
                pieces.append(str(item))
        return "\n".join(pieces)
    if content is None:
        return ""
    return json.dumps(content, ensure_ascii=False, default=str) if isinstance(content, dict) else str(content)


def load_trace(path: Path) -> Trace:
    events: list[dict[str, Any]] = []
    bad = 0
    with open(path, encoding="utf-8", errors="replace") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                bad += 1
                continue
            if isinstance(obj, dict):
                events.append(obj)
            else:
                bad += 1
    return Trace(path, events, bad)


def discover_trace_files(traces_dir: Path) -> list[Path]:
    if not traces_dir.exists():
        raise FileNotFoundError(str(traces_dir))
    if not traces_dir.is_dir():
        raise NotADirectoryError(str(traces_dir))
    files: list[Path] = []
    for entry in sorted(traces_dir.iterdir(), key=lambda p: p.name):
        if entry.is_dir() and _DATE_DIR.match(entry.name):
            for child in sorted(entry.glob("*.jsonl"), key=lambda p: p.name):
                if child.is_file():
                    files.append(child)
        elif entry.is_file() and entry.suffix == ".jsonl":
            files.append(entry)
    return files


def load_all_traces(traces_dir: Path) -> list[Trace]:
    return [load_trace(p) for p in discover_trace_files(traces_dir)]


# ── list 命令 ──


def cmd_list(args: argparse.Namespace, traces_dir: Path) -> int:
    traces = load_all_traces(traces_dir)
    since = parse_when(args.since, datetime.now()) if args.since else None
    outcome_filter = args.outcome.strip().lower() if args.outcome else None
    pattern = re.compile(args.grep, re.IGNORECASE) if args.grep else None

    matched: list[Trace] = []
    for tr in traces:
        if not args.all and tr.is_trivial_command():
            continue
        if since and tr.time and tr.time < since:
            continue
        if outcome_filter and tr.outcome.lower() != outcome_filter:
            continue
        if pattern and not pattern.search(tr.search_blob()):
            continue
        matched.append(tr)

    if not matched:
        sys.stderr.write("没有匹配的轨迹\n")
        return 1

    rows: list[tuple[str, ...]] = [
        ("时间", "TURN", "SID", "UID", "渠道", "结局", "耗时", "模型/工具", "异常", "用户原话")
    ]
    for tr in matched:
        when = tr.time[5:19] if len(tr.time) >= 19 else (tr.time or "-")
        sid = tr.sid[:8] if tr.sid != "-" else "-"
        dur = f"{float(tr.dur):.2f}s" if isinstance(tr.dur, (int, float)) else "-"
        counts = f"{tr.llm_count}/{tr.tool_count}"
        flags = ",".join(tr.flags) if tr.flags else "-"
        preview = _one_line(tr.user_text)
        if len(preview) > 40:
            preview = preview[:40] + "…"
        rows.append((when, tr.turn, sid, tr.uid, tr.channel, tr.outcome_display(), dur, counts, flags, preview))

    widths = [max(display_width(row[i]) for row in rows) for i in range(len(rows[0]))]
    for row in rows:
        line = "  ".join(_pad(cell, widths[i]) for i, cell in enumerate(row)).rstrip()
        sys.stdout.write(line + "\n")
    return 0


# ── show 命令 ──


def _indent_level(agent: str, ns: str) -> int:
    if agent in ("主管", "MemoryExtractor"):
        return 0
    if ns:
        tools_depth = sum(1 for seg in ns.split("|") if seg.startswith("tools:"))
        if tools_depth >= 2:
            return 2
        if tools_depth == 1:
            return 1
    return 1


def _extract_injection_blocks(text: str) -> tuple[list[str], str]:
    blocks: list[str] = []
    pos = 0
    while True:
        leading = text[pos:].lstrip("\r\n")
        skipped = len(text[pos:]) - len(leading)
        m = _INJECT_TAG_RE.match(leading)
        if not m:
            break
        blocks.append(m.group(0))
        pos += skipped + m.end()
    return blocks, text[pos:].lstrip("\r\n")


def _render_supervisor_context(trace: Trace) -> list[str]:
    first_llm = next(
        (e for e in trace.events if e.get("event") == "llm_start" and e.get("agent") == "主管"),
        None,
    )
    if first_llm is None:
        first_llm = next((e for e in trace.events if e.get("event") == "llm_start"), None)
    if first_llm is None:
        return ["（本轮未调用模型）"]

    msgs = [m for m in (first_llm.get("new_messages") or []) if isinstance(m, dict)]
    sys_count = 0
    history_count = 0
    tool_msgs: list[dict[str, Any]] = []
    inject_blocks: list[str] = []

    for idx, m in enumerate(msgs):
        m_type = str(m.get("type") or "")
        if m.get("ref"):
            history_count += 1
            continue
        if m_type == "system":
            sys_count += 1
        elif m_type == "tool":
            tool_msgs.append(m)
        else:
            raw_text = _content_text(m.get("content", ""))
            blocks, _rest = _extract_injection_blocks(raw_text)
            if blocks:
                inject_blocks.extend(blocks)
            elif idx < len(msgs) - 1:
                history_count += 1

    lines = [f"- 系统提示：{sys_count} 条；旧历史：{history_count} 条（只计条数，不展开）"]
    if inject_blocks:
        lines.append("")
        lines.append("### 注入块（全文）")
        for block in inject_blocks:
            lines.append(_fence(block, "xml"))
    if tool_msgs:
        lines.append("")
        lines.append("### 上下文中已带入的工具结果（全文）")
        for tm in tool_msgs:
            name = str(tm.get("name") or "")
            cid = str(tm.get("tool_call_id") or "")
            status = str(tm.get("status") or "")
            head = f"- `{name}`" if name else "- `tool`"
            if cid:
                head += f" (id=`{cid}`)"
            if status:
                head += f" status=`{status}`"
            lines.append(head)
            lines.append(_fence(_content_text(tm.get("content", ""))))
    return lines


def _format_usage(usage: Any) -> str:
    if not isinstance(usage, dict):
        return ""
    inp = int(usage.get("input_tokens") or 0)
    out = int(usage.get("output_tokens") or 0)
    cr = int(usage.get("cache_read") or 0)
    cc = int(usage.get("cache_creation") or 0)
    if not (inp or out or cr or cc):
        return ""
    parts = [f"in={inp}", f"out={out}"]
    if cr:
        parts.append(f"cache_read={cr}")
    if cc:
        parts.append(f"cache_creation={cc}")
    return "tokens: " + ", ".join(parts)


def render_trace_markdown(trace: Trace, *, full: bool = False) -> str:
    dur_str = f"{float(trace.dur):.2f}s" if isinstance(trace.dur, (int, float)) else "-"
    flag_str = "、".join(trace.flags) if trace.flags else "无"
    unexec = trace.unexecuted_calls()
    unexec_by_id = {u["id"]: u for u in unexec}

    lines = [
        f"# 回合 `{trace.turn}`",
        "",
        f"- 时间：{trace.time or '-'}",
        f"- 会话 ID：`{trace.sid}`",
        f"- 用户：`{trace.uid}` | 渠道：`{trace.channel}` | 部署：`{trace.deploy_mode or '-'}` | git：`{trace.git or '-'}`",
        f"- 结局：**{trace.outcome_display()}**（`{trace.outcome}`）| 耗时：{dur_str} | 模型：{trace.llm_count} 次 | 工具：{trace.tool_count} 次",
        f"- 异常标记：{flag_str}",
        "",
        "## 用户原话",
        "",
    ]
    user_body = trace.user_text if trace.user_text else "（空）"
    lines.append(_fence(_clip_chars(user_body, _DEFAULT_BLOCK_CHARS, full=full)))
    if trace.image_count > 0:
        lines.append(f"- 附带图片：{trace.image_count} 张")

    lines.extend(["", "## 主管上下文", ""])
    lines.extend(_render_supervisor_context(trace))

    lines.extend(["", "## 时间线", ""])
    step_events = [e for e in trace.events if e.get("event") not in ("turn_start", "turn_end")]
    if not step_events:
        lines.append("（无模型或工具事件）")
    else:
        for e in step_events:
            ev = e.get("event")
            agent = str(e.get("agent") or "主管")
            ns = str(e.get("ns") or "")
            pad = "  " * _indent_level(agent, ns)
            sub = pad + "  "
            when = str(e.get("time") or "")
            ts_short = when[11:] if len(when) >= 19 else when
            rid = str(e.get("run_id") or "")
            unended_mark = " **[未结束]**" if rid and rid in trace.unended_run_ids else ""

            if ev == "llm_start":
                new_msgs = e.get("new_messages") or []
                lines.append(
                    f"{pad}- `[{ts_short}]` **{agent}** LLM 开始 `{e.get('model', '')}`（新增 {len(new_msgs)} 条）{unended_mark}"
                )
                for m in new_msgs:
                    if isinstance(m, dict) and not m.get("ref") and m.get("type") == "tool":
                        cid = str(m.get("tool_call_id") or "")
                        content = _content_text(m.get("content", ""))
                        if cid in trace.limit_call_ids or "Tool call limit exceeded" in content:
                            lines.append(
                                f"{sub}- **[撞额度拦截]** tool_call_id=`{cid}` status=`{m.get('status', '')}`：{_clip_chars(content, _DEFAULT_BLOCK_CHARS, full=full)}"
                            )
            elif ev == "llm_end":
                dur = e.get("dur")
                meta_parts = [f"{float(dur):.2f}s"] if isinstance(dur, (int, float)) else []
                if e.get("stop_reason"):
                    meta_parts.append(f"stop=`{e['stop_reason']}`")
                usage_str = _format_usage(e.get("usage"))
                if usage_str:
                    meta_parts.append(usage_str)
                meta = " · ".join(meta_parts)
                lines.append(
                    f"{pad}- `[{ts_short}]` **{agent}** LLM 结束 `{e.get('model', '')}`"
                    + (f" · {meta}" if meta else "")
                )
                for th in e.get("thinking") or []:
                    lines.append(f"{sub}- 思考：{_clip_chars(str(th), _DEFAULT_BLOCK_CHARS, full=full)}")
                content = str(e.get("content") or "").strip()
                if content:
                    lines.append(f"{sub}- 正文：{_clip_chars(content, _DEFAULT_BLOCK_CHARS, full=full)}")
                for tc in e.get("tool_calls") or []:
                    if not isinstance(tc, dict):
                        continue
                    cid = str(tc.get("id") or "")
                    name = str(tc.get("name") or "")
                    args_str = _clip_chars(
                        json.dumps(tc.get("args", {}), ensure_ascii=False, default=str),
                        _DEFAULT_BLOCK_CHARS,
                        full=full,
                    )
                    unexec_mark = ""
                    if cid in unexec_by_id:
                        unexec_mark = f" **[{unexec_by_id[cid]['reason']}]**"
                    lines.append(f"{sub}- 请求调用：`{name}` (id=`{cid}`){unexec_mark} → `{args_str}`")
            elif ev == "llm_error":
                label = "LLM 挂起（HITL）" if e.get("is_interrupt") else "LLM 异常"
                err = _clip_chars(str(e.get("error") or ""), _DEFAULT_BLOCK_CHARS, full=full)
                lines.append(f"{pad}- `[{ts_short}]` **{agent}** {label} `{e.get('error_type', '')}`：{err}")
            elif ev == "tool_start":
                name = str(e.get("name") or "")
                cid = str(e.get("tool_call_id") or "")
                target = str(e.get("target_agent") or "")
                arrow = f" → **{target}**" if target else ""
                lines.append(f"{pad}- `[{ts_short}]` **{agent}** 工具开始 `{name}`{arrow} (id=`{cid}`){unended_mark}")
                args_str = _clip_chars(
                    json.dumps(e.get("args", {}), ensure_ascii=False, default=str),
                    _DEFAULT_BLOCK_CHARS,
                    full=full,
                )
                lines.append(f"{sub}- 参数：`{args_str}`")
            elif ev == "tool_end":
                name = str(e.get("name") or "")
                cid = str(e.get("tool_call_id") or "")
                status = str(e.get("status") or "success")
                dur = e.get("dur")
                dur_part = f" · {float(dur):.2f}s" if isinstance(dur, (int, float)) else ""
                lines.append(
                    f"{pad}- `[{ts_short}]` **{agent}** 工具结束 `{name}` (id=`{cid}`) status=`{status}`{dur_part}"
                )
                res_str = _clip_chars(_content_text(e.get("result", "")), _DEFAULT_BLOCK_CHARS, full=full)
                lines.append(f"{sub}- 结果：{res_str}")
            elif ev == "tool_error":
                name = str(e.get("name") or "")
                label = "工具挂起（HITL）" if e.get("is_interrupt") else "工具异常"
                err = _clip_chars(str(e.get("error") or ""), _DEFAULT_BLOCK_CHARS, full=full)
                lines.append(f"{pad}- `[{ts_short}]` **{agent}** {label} `{name}` `{e.get('error_type', '')}`：{err}")

    lines.extend(["", "## 结局", ""])
    if not trace.has_end:
        lines.append("- **未收到 `turn_end` 事件**（进程可能在中途崩溃或被强杀）。")
    else:
        lines.append(f"- 状态：**{trace.outcome_display()}**（`{trace.outcome}`），耗时 {dur_str}")
        if trace.awaiting_approval:
            lines.append("- 正在等待人工授权（Y/N）。")
        if trace.reply_text:
            lines.append("- 回复正文：")
            lines.append(_fence(_clip_chars(trace.reply_text, _DEFAULT_BLOCK_CHARS, full=full)))

    if trace.unended:
        lines.append("")
        lines.append("### 未结束的调用")
        for item in trace.unended:
            lines.append(
                f"- `{item.get('kind', '')}` `{item.get('name', '')}`（agent=**{item.get('agent', '')}**，"
                f"已耗时 {item.get('elapsed', '-')}s）"
            )
    if unexec:
        lines.append("")
        lines.append("### 模型请求了但未执行的调用")
        for item in unexec:
            lines.append(f"- `{item['name']}` (id=`{item['id']}`, agent=**{item['agent']}**) — {item['reason']}")
    if trace.bad_lines:
        lines.append("")
        lines.append(f"- 警告：文件中跳过 {trace.bad_lines} 行损坏 JSON。")
    return "\n".join(lines) + "\n"


def _find_trace(traces: list[Trace], query: str) -> Trace:
    exact = [t for t in traces if t.turn == query]
    if len(exact) == 1:
        return exact[0]
    if len(exact) > 1:
        return exact[-1]
    prefix = [t for t in traces if t.turn.startswith(query)]
    if len(prefix) == 1:
        return prefix[0]
    if len(prefix) > 1:
        names = ", ".join(t.turn for t in prefix[:10])
        raise ValueError(f"turn 前缀 '{query}' 匹配到多个回合：{names}")
    raise KeyError(f"找不到回合：{query}")


def cmd_show(args: argparse.Namespace, traces_dir: Path) -> int:
    traces = load_all_traces(traces_dir)
    blocks: list[str] = []
    for query in args.turns:
        try:
            tr = _find_trace(traces, query)
        except KeyError as e:
            sys.stderr.write(f"{e}\n")
            return 1
        except ValueError as e:
            sys.stderr.write(f"{e}\n")
            return 2
        blocks.append(render_trace_markdown(tr, full=args.full))
    output = "\n---\n\n".join(blocks)
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(output, encoding="utf-8")
        sys.stderr.write(f"已写入 {out_path}\n")
    else:
        sys.stdout.write(output)
    return 0


# ── 入口 ──


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--dir",
        default=argparse.SUPPRESS,
        help="轨迹根目录（默认 <仓库根>/logs/traces；可指向从服务器拷回的目录）",
    )

    parser = argparse.ArgumentParser(
        description="列出并导出 {APP_LOG_DIR}/traces/YYYY-MM-DD/HHMMSS-<turn>.jsonl。",
        parents=[common],
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_list = sub.add_parser("list", help="列出轨迹回合", parents=[common])
    p_list.add_argument("--since", help="起始时间：30m / 2h / 1d、HH:MM、YYYY-MM-DD [HH:MM[:SS]]")
    p_list.add_argument("--outcome", help="按结局过滤（如 ok / timeout / user_stop / recursion_limit / error）")
    p_list.add_argument("--grep", help="正则，忽略大小写，匹配用户原话 / 正文 / 工具参数与结果")
    p_list.add_argument("--all", action="store_true", help="同时显示“正常结束且没调过模型”的斜杠命令")

    p_show = sub.add_parser("show", help="导出单轮或多轮 Markdown 时间线", parents=[common])
    p_show.add_argument("turns", nargs="+", metavar="TURN", help="回合 turn 号（精确或唯一前缀）")
    p_show.add_argument("-o", "--output", metavar="FILE", help="写入指定 Markdown 文件")
    p_show.add_argument("--full", action="store_true", help="不截断长文本字段")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    traces_dir = Path(getattr(args, "dir", None) or DEFAULT_TRACES_DIR)
    try:
        if args.command == "list":
            return cmd_list(args, traces_dir)
        return cmd_show(args, traces_dir)
    except (FileNotFoundError, NotADirectoryError) as e:
        sys.stderr.write(f"找不到轨迹目录：{e}（用 --dir 指定）\n")
        return 2
    except (re.error, ValueError) as e:
        sys.stderr.write(f"参数有误：{e}\n")
        return 2


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    try:
        sys.exit(main())
    except BrokenPipeError:
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        sys.exit(0)
