"""会话事件日志镜像与命令输出格式化 (所在层: L5)

纯函数，便于离线测试：
- mirror_messages：把图状态（checkpoint）里的消息按 event_key 幂等地镜像进事件日志
- format_*：/sessions 等斜杠命令用的相对时间与会话行
- collect_export_events / render_session_markdown / make_export_filename：/export 导出对话记录。纯代码从事件日志渲染成
  精简 Markdown（只含用户与 bot 的对话主线），不调用任何 LLM，只读
"""

import json
import re
import time
from datetime import datetime
from typing import Any, Optional

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from app import config
from app.utils import schedule_time
from app.utils.files import format_file_size, sanitize_filename
from app.utils.text import URL_REGEX, extract_text

# 回溯工具自己的结果不镜像：否则“查到的历史”会被当成新事实再次入库，污染搜索
_MIRROR_SKIP_TOOLS = {"get_session_events", "search_session_history", "write_todos"}
_TASK_TOOL = "task"
_ARGS_MAX_CHARS = 2000

_DATA_URI_RE = re.compile(r"data:image/[A-Za-z0-9.+-]+;base64,[A-Za-z0-9+/=_-]+")
_IMAGE_OMITTED = "[图片已省略]"


def _clean_text(text: str) -> tuple[str, bool]:
    """去掉 data:image URI，并按单段上限截断。返回 (文本, 是否被截断)。"""
    text = _DATA_URI_RE.sub(_IMAGE_OMITTED, text or "")
    limit = config.SESSION_EVENT_TEXT_MAX_CHARS
    if len(text) > limit:
        return text[:limit] + f"…[已截断，原文共 {len(text)} 字]", True
    return text, False


def _clean_args(args: Any) -> str:
    try:
        raw = json.dumps(args, ensure_ascii=False, default=str)
    except Exception:
        raw = str(args)
    raw = _DATA_URI_RE.sub(_IMAGE_OMITTED, raw)
    if len(raw) > _ARGS_MAX_CHARS:
        raw = raw[:_ARGS_MAX_CHARS] + f"…[已截断，原文共 {len(raw)} 字]"
    return raw


def _msg_key(msg: Any, fallback: str) -> str:
    mid = getattr(msg, "id", None)
    return f"msg:{mid}" if mid else fallback


def mirror_messages(store, session_id: str, messages: list) -> int:
    """把图状态里的消息镜像进事件日志，返回新写入的事件数。

    每轮收尾和启动恢复时都对“全部消息”整体重放：靠 key 幂等去重，
    所以摘要压缩、重试都不会造成重复或丢失。事件 ts 是写入时间，不是原始发生时间。
    不镜像：HumanMessage / SystemMessage（用户输入已由 user_message 事件记录，且含 <long_term_memory> 块）、
    不带 tool_calls 的 AIMessage（最终回复由 assistant_message 记录）。
    """
    # tool_call_id -> 发起它的 tool_call，用于给 ToolMessage 补全 name / task 信息
    calls_by_id: dict[str, dict] = {}
    for m in messages:
        if isinstance(m, AIMessage):
            for tc in getattr(m, "tool_calls", None) or []:
                if tc.get("id"):
                    calls_by_id[tc["id"]] = tc

    written = 0
    for m in messages:
        if isinstance(m, (HumanMessage, SystemMessage)):
            continue

        if isinstance(m, AIMessage):
            tcs = getattr(m, "tool_calls", None) or []
            if not tcs:
                continue
            kept = [tc for tc in tcs if tc.get("name") != _TASK_TOOL and tc.get("name") not in _MIRROR_SKIP_TOOLS]
            if not kept:
                continue
            fallback = "calls:" + ",".join(str(tc.get("id") or tc.get("name")) for tc in kept)
            payload = {"calls": [{"name": tc.get("name", ""), "args": _clean_args(tc.get("args"))} for tc in kept]}
            if store.emit_event(session_id, "tool_call", payload, key=_msg_key(m, fallback)) is not None:
                written += 1
            continue

        if isinstance(m, ToolMessage):
            call = calls_by_id.get(getattr(m, "tool_call_id", "") or "", {})
            name = getattr(m, "name", None) or call.get("name") or ""
            if name in _MIRROR_SKIP_TOOLS:
                continue
            text, truncated = _clean_text(extract_text(getattr(m, "content", "")))
            status = getattr(m, "status", None) or "success"
            key = _msg_key(m, f"tool:{getattr(m, 'tool_call_id', '')}")
            if name == _TASK_TOOL:
                args = call.get("args") or {}
                payload = {
                    "expert": str(args.get("subagent_type", "")),
                    "task": _clean_text(str(args.get("description", "")))[0],
                    "text": text,
                    "status": status,
                }
                etype = "expert_report"
            else:
                payload = {"name": name, "status": status, "text": text}
                etype = "tool_result"
            if truncated:
                payload["truncated"] = True
            if store.emit_event(session_id, etype, payload, key=key) is not None:
                written += 1
    return written


# ── 斜杠命令输出用的格式化小函数 ───────────────────────────────


def format_relative_time(ts: float, now: Optional[float] = None) -> str:
    """刚刚 / N分钟前 / N小时前 / 昨天 HH:MM / MM-DD HH:MM"""
    now = time.time() if now is None else now
    delta = now - ts
    if delta < 60:
        return "刚刚"
    if delta < 3600:
        return f"{int(delta // 60)}分钟前"
    t, n = time.localtime(ts), time.localtime(now)
    if (t.tm_year, t.tm_yday) == (n.tm_year, n.tm_yday):
        return f"{int(delta // 3600)}小时前"
    yesterday = time.localtime(now - 86400)
    if (t.tm_year, t.tm_yday) == (yesterday.tm_year, yesterday.tm_yday):
        return time.strftime("昨天 %H:%M", t)
    return time.strftime("%m-%d %H:%M", t)


def format_session_line(
    index: int,
    info,
    *,
    is_active: bool = False,
    is_pending: bool = False,
    now: Optional[float] = None,
) -> str:
    marks = ""
    if is_active:
        marks += "[当前]"
    if is_pending:
        marks += "[待授权]"
    title = info.title or "（无标题）"
    head = f"{index}. {marks} " if marks else f"{index}. "
    return f"{head}{info.id[:8]} {title} · {info.turns}轮 · {format_relative_time(info.updated_at, now)}"


# ── /export：把事件日志渲染成精简 Markdown ─────────────────────

# 导出只取“对话主线”：工具调用 / 专家汇报 / 授权问答都不导出。file_uploaded 只留文件名与大小（payload 里的 path 是宿主机或沙箱路径，绝不能出现在导出里）
EXPORT_EVENT_TYPES = ("user_message", "assistant_message", "file_uploaded", "scheduled_push", "session_reset")
_EXPORT_PAGE_SIZE = 500
_CONTENT_TYPES = ("user_message", "assistant_message", "scheduled_push")      # 至少有一条才值得导出
_FENCE = "```"
_TITLE_IN_FILENAME_MAX = 16


def collect_export_events(store, session_id: str) -> list:
    """按 seq 升序取全该会话的可导出事件（分页，起点用上一页最后一条的 seq + 1）。同步函数：调用方放进 asyncio.to_thread。"""
    events: list = []
    start_seq = 1
    while True:
        page = store.get_events(session_id, start_seq=start_seq, limit=_EXPORT_PAGE_SIZE, types=EXPORT_EVENT_TYPES)
        events.extend(page)
        if len(page) < _EXPORT_PAGE_SIZE:
            return events
        start_seq = page[-1].seq + 1


def has_exportable_content(events) -> bool:
    """只有上传文件记录 / 上下文重置标记、没有任何一句对话的会话不值得导出。"""
    return any(ev.type in _CONTENT_TYPES for ev in events)


def _fmt_ts(ts: float, tz_name: Optional[str]) -> str:
    """业务时区（config.DEFAULT_TIMEZONE）下的 YYYY-MM-DD HH:MM:SS，不是服务器本地时区。"""
    return datetime.fromtimestamp(ts, schedule_time.get_tz(tz_name)).strftime("%Y-%m-%d %H:%M:%S")


def _md_body(value: Any) -> str:
    """正文原样保留（含 URL），换行统一成 \\n；某段里 ``` 围栏出现奇数次就在段末补一个闭合围栏，免得后面的内容全被渲染成代码块。"""
    text = str(value if value is not None else "").replace("\r\n", "\n").replace("\r", "\n").strip("\n")
    if text.count(_FENCE) % 2 == 1:
        text += "\n" + _FENCE
    return text


def _one_line(value: Any) -> str:
    return " ".join(str(value if value is not None else "").split())


def render_session_markdown(info, events, *, exported_at: Optional[float] = None, tz_name: Optional[str] = None) -> str:
    """把会话与它的可导出事件渲染成 Markdown 文本（纯函数）。events 应已按 seq 升序且只含 EXPORT_EVENT_TYPES。"""
    tz_label = tz_name or config.DEFAULT_TIMEZONE
    exported_at = time.time() if exported_at is None else exported_at
    parts = [
        f"# 会话记录：{_one_line(info.title) or '（无标题）'}",
        "",
        f"- 会话 ID：{info.id}（简写 {info.id[:8]}）",
        f"- 创建时间：{_fmt_ts(info.created_at, tz_name)}（{tz_label}）",
        f"- 最后活跃：{_fmt_ts(info.updated_at, tz_name)}（{tz_label}）",
        f"- 导出时间：{_fmt_ts(exported_at, tz_name)}（{tz_label}）",
        f"- 对话轮数：{info.turns}",
        "",
        "---",
    ]
    for ev in events:
        p = ev.payload if isinstance(ev.payload, dict) else {}
        when = _fmt_ts(ev.ts, tz_name)
        if ev.type == "user_message":
            body = _md_body(p.get("text", ""))
            if p.get("has_image"):
                try:
                    n_images = max(1, int(p.get("image_count") or 1))      # 旧事件只有 has_image，按 1 张
                except (TypeError, ValueError):
                    n_images = 1
                mark = "[附图片]" if n_images == 1 else f"[附图片 {n_images} 张]"      # 1 张的输出与旧版逐字节相同
                body = (body + "\n" if body else "") + mark
            parts += ["", f"## 用户 · {when}", "", body]
        elif ev.type == "assistant_message":
            body = _md_body(p.get("text", ""))
            try:
                images = int(p.get("image_count") or 0)
            except (TypeError, ValueError):
                images = 0
            if images > 0:
                body = (body + "\n" if body else "") + f"[随回复发出图片 {images} 张]"
            parts += ["", f"## 助手 · {when}", "", body]
        elif ev.type == "scheduled_push":
            title = _one_line(p.get("title", ""))
            body = _md_body(p.get("text", ""))
            if title:
                body = f"**{title}**" + ("\n\n" + body if body else "")
            parts += ["", f"## 定时推送 · {when}", "", body]
        elif ev.type == "file_uploaded":
            # 只输出 name 与 size：path 等其他字段一律不进导出
            parts += ["", f"> [上传文件] {_one_line(p.get('name', ''))}（{format_file_size(p.get('size', 0))}）"]
        elif ev.type == "session_reset":
            parts += ["", f"> --- 上下文已重置（{when}） ---"]
    return "\n".join(parts) + "\n"


def make_export_filename(info) -> str:
    """会话_<8位简写>[_<标题前16字>].md。

    标题里的 URL 先去掉，再把 . 与空白（以及 sanitize_filename 认为非法的字符）换成 _，使整个文件名只有结尾一个 .：
    文件名会随“已导出”之外的渠道出现在 QQ 里，.md 本身就是合法顶级域名，标题里再带 . 会拼出更像域名的片段。空标题省略标题段。
    """
    title = re.sub(r"[.\s]+", "_", URL_REGEX.sub("", _one_line(info.title)))
    if title.strip("_"):
        title = re.sub(r"_+", "_", sanitize_filename(title, max_stem=200))     # 非法字符也换成 _；此时已没有 . 可被当成后缀
    title = title[:_TITLE_IN_FILENAME_MAX].strip("_")
    stem = f"会话_{info.id[:8]}" + (f"_{title}" if title else "")
    return sanitize_filename(stem + ".md")
