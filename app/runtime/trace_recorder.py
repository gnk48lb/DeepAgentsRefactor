"""按回合落盘的结构化轨迹记录器 (所在层: L1)

文件：{APP_LOG_DIR}/traces/YYYY-MM-DD/HHMMSS-<turn>.jsonl，一回合一个，逐事件追加并 flush。
- 与 CLIDebugCallbackHandler 并列挂在 RunnableConfig.callbacks 上，不改现有 handler 行为，也不往 metadata 加键。
- 回合起止由 cli_logger.log_turn_start / log_turn_end 通知；run_scheduled_turn 单独通知。
- 新增输入消息按 message id 去重（写过的只记 id），没有 id 的系统提示按内容 sha256 去重。
- 专家归属严格按 LangGraph checkpoint_ns 前缀（task 的 tools:<x> -> 内部 tools:<x>|...）。
- 脱敏与截断作用在每个单独的字符串值上（在 json.dumps 之前），确保每行都是合法 JSON。
- 任何异常都不会影响回合，只在第一次出错时 WARNING 一行。
"""

import contextvars
import hashlib
import json
import logging
import os
import re
import shutil
import threading
import time
from datetime import date, timedelta
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import BaseMessage, ToolMessage
from langgraph.types import Command

from app import config
from app.utils import logctx, redact
from app.utils.text import extract_text

logger = logging.getLogger(__name__)

_DATE_DIR_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_THINKING_TYPES = ("thinking", "reasoning", "thought")
_THINKING_KEYS = ("thinking", "thought", "reasoning_content", "thoughts")

_global_lock = threading.Lock()
_active_traces: dict[str, "_TurnTrace"] = {}
_current_trace: contextvars.ContextVar["_TurnTrace | None"] = contextvars.ContextVar(
    "trace_recorder_current", default=None
)
_warned: bool = False
_last_pruned_date: str = ""


def _warn_once(exc: BaseException) -> None:
    global _warned
    with _global_lock:
        if _warned:
            return
        _warned = True
    try:
        logger.warning("⚠️ [trace] 轨迹记录失败（%s），后续不再提示", type(exc).__name__)
    except Exception:
        pass


def _reset_for_tests() -> None:
    """清理进程内状态（仅给测试用）。"""
    global _warned, _last_pruned_date
    with _global_lock:
        _active_traces.clear()
        _warned = False
        _last_pruned_date = ""
    _current_trace.set(None)


def _trace_enabled() -> bool:
    return bool(getattr(config, "APP_TRACE", True))


def _field_max_chars() -> int:
    try:
        val = int(getattr(config, "APP_TRACE_FIELD_MAX_CHARS", 20000))
    except Exception:
        return 20000
    return val if val > 0 else 20000


def _short_uid(value: str | None) -> str:
    if not value:
        return "-"
    return value if value == "owner" or value.startswith("cli") else value[:8]


def _normalize_channel(channel: str | None) -> str:
    c = (channel or "").strip().lower()
    if c == "web":
        return "web"
    if c == "scheduled":
        return "scheduled"
    return "chat"


def _now_stamp() -> tuple[float, str]:
    ts = time.time()
    sec = int(ts)
    ms = int((ts - sec) * 1000)
    return ts, f"{time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(sec))}.{ms:03d}"


def _truncate_head_tail(text: str, max_chars: int) -> str:
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    orig_len = len(text)
    marker = f"\n...[已截断，原长 {orig_len} 字符]...\n"
    if max_chars <= len(marker) + 2:
        return text[:max_chars]
    avail = max_chars - len(marker)
    head = avail * 2 // 3
    tail = avail - head
    return text[:head] + marker + (text[-tail:] if tail > 0 else "")


def _sanitize_str(value: str, max_chars: int) -> str:
    redacted = redact.redact(value)
    return _truncate_head_tail(redacted, max_chars)


def _sanitize_value(obj: Any, max_chars: int, *, _depth: int = 0) -> Any:
    """递归对每个字符串值单独脱敏并按头尾截断，绝不对序列化后的 JSON 整行脱敏。"""
    if obj is None or isinstance(obj, (bool, int, float)):
        return obj
    if isinstance(obj, str):
        return _sanitize_str(obj, max_chars)
    if _depth >= 12:
        return _sanitize_str(str(obj), max_chars)
    if isinstance(obj, dict):
        return {
            _sanitize_str(str(k), max_chars): _sanitize_value(v, max_chars, _depth=_depth + 1) for k, v in obj.items()
        }
    if isinstance(obj, (list, tuple)):
        return [_sanitize_value(item, max_chars, _depth=_depth + 1) for item in obj]
    return _sanitize_str(str(obj), max_chars)


def _ns_of(metadata: dict[str, Any] | None) -> str:
    md = metadata if isinstance(metadata, dict) else {}
    return str(md.get("langgraph_checkpoint_ns") or md.get("checkpoint_ns") or "")


def _model_name_of(serialized: Any, kwargs: dict[str, Any] | None = None) -> str:
    model_name: str | None = None
    if isinstance(serialized, dict):
        raw_kwargs = serialized.get("kwargs")
        if isinstance(raw_kwargs, dict) and raw_kwargs.get("model"):
            model_name = str(raw_kwargs["model"])
        elif serialized.get("name"):
            model_name = str(serialized["name"])
        elif isinstance(serialized.get("id"), (list, tuple)) and serialized["id"]:
            model_name = str(serialized["id"][-1])
    if (not model_name or model_name == "unknown-model") and isinstance(kwargs, dict):
        inv = kwargs.get("invocation_params")
        if isinstance(inv, dict) and inv.get("model"):
            model_name = str(inv["model"])
    return model_name or "unknown-model"


def _usage_numbers(usage: Any) -> dict[str, int]:
    def _pick(obj: Any, key: str) -> Any:
        if isinstance(obj, dict):
            return obj.get(key)
        return getattr(obj, key, None)

    out = {"input_tokens": 0, "output_tokens": 0, "cache_read": 0, "cache_creation": 0}
    try:
        if not usage:
            return out
        details = _pick(usage, "input_token_details") or {}
        out["input_tokens"] = int(_pick(usage, "input_tokens") or 0)
        out["output_tokens"] = int(_pick(usage, "output_tokens") or 0)
        out["cache_read"] = int(_pick(details, "cache_read") or 0)
        out["cache_creation"] = int(_pick(details, "cache_creation") or 0)
    except Exception:
        pass
    return out


def _is_interrupt(error: BaseException) -> bool:
    err_type = type(error).__name__
    return err_type in ("GraphInterrupt", "NodeInterrupt") or "Interrupt" in err_type


def _extract_thinking(message: Any, max_chars: int) -> list[str]:
    """提取模型思考/推理文本，不受 APP_LOG_THINKING 影响。"""
    if message is None:
        return []
    found: list[str] = []

    def _add(val: Any) -> None:
        if val is None:
            return
        text = str(val).strip()
        if text:
            cleaned = _sanitize_str(text, max_chars)
            if cleaned not in found:
                found.append(cleaned)

    content = getattr(message, "content", None)
    if isinstance(content, list):
        for block in content:
            if not isinstance(block, dict):
                continue
            b_type = str(block.get("type", "") or "")
            if b_type in _THINKING_TYPES:
                _add(block.get("thinking") or block.get("thought") or block.get("text"))
            else:
                for key in _THINKING_KEYS:
                    if block.get(key):
                        _add(block[key])
    add_kwargs = getattr(message, "additional_kwargs", None)
    if isinstance(add_kwargs, dict):
        for key in _THINKING_KEYS:
            val = add_kwargs.get(key)
            if isinstance(val, str):
                _add(val)
    return found


def _extract_tool_calls(message: Any, max_chars: int) -> list[dict[str, Any]]:
    raw = getattr(message, "tool_calls", None) if message is not None else None
    if not raw:
        return []
    out: list[dict[str, Any]] = []
    for tc in raw:
        if not isinstance(tc, dict):
            continue
        out.append(
            {
                "id": str(tc.get("id") or ""),
                "name": str(tc.get("name") or ""),
                "args": _sanitize_value(tc.get("args", {}), max_chars),
            }
        )
    return out


def _extract_stop_reason(gen: Any, message: Any) -> str:
    gen_info = getattr(gen, "generation_info", None)
    resp_meta = getattr(message, "response_metadata", None)
    if isinstance(gen_info, dict):
        val = gen_info.get("finish_reason") or gen_info.get("stop_reason")
        if val:
            return str(val)
    if isinstance(resp_meta, dict):
        val = resp_meta.get("stop_reason") or resp_meta.get("finish_reason")
        if val:
            return str(val)
    return ""


def _unwrap_tool_output(output: Any) -> tuple[Any, str]:
    if isinstance(output, Command) and isinstance(output.update, dict):
        messages = output.update.get("messages")
        if isinstance(messages, (list, tuple)):
            for msg in reversed(messages):
                if isinstance(msg, ToolMessage):
                    status = str(getattr(msg, "status", None) or "success")
                    return msg.content, status
    if isinstance(output, ToolMessage):
        status = str(getattr(output, "status", None) or "success")
        return output.content, status
    status = str(getattr(output, "status", None) or "success")
    return output, status


def _hash_digest(payload: Any) -> str:
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(raw.encode("utf-8", errors="replace")).hexdigest()[:16]


def _is_memory_extractor_corpus(messages: list[BaseMessage] | list[str]) -> bool:
    for item in messages[:3]:
        text = item if isinstance(item, str) else extract_text(getattr(item, "content", ""))
        if "个人隐私与偏好提取官" in text:
            return True
    return False


def _dir_size(path: str) -> int:
    total = 0
    for root, _dirs, files in os.walk(path, followlinks=False):
        for name in files:
            fp = os.path.join(root, name)
            try:
                if not os.path.islink(fp):
                    total += os.stat(fp, follow_symlinks=False).st_size
            except OSError:
                continue
    return total


def prune_traces(
    traces_dir: str | None = None,
    *,
    retention_days: int | None = None,
    max_total_mb: int | None = None,
    today: str | None = None,
) -> list[str]:
    """清理过期或超量的轨迹日期目录（YYYY-MM-DD），从最旧的删起，永不删当天。任何异常都吞掉。"""
    removed: list[str] = []
    try:
        base = traces_dir or os.path.join(config.APP_LOG_DIR, "traces")
        if not os.path.isdir(base):
            return removed
        days = int(config.APP_TRACE_RETENTION_DAYS if retention_days is None else retention_days)
        limit_mb = int(config.APP_TRACE_MAX_TOTAL_MB if max_total_mb is None else max_total_mb)
        today_str = today or time.strftime("%Y-%m-%d")
        today_date = date.fromisoformat(today_str)
        cutoff = today_date - timedelta(days=days)

        entries: list[tuple[str, str]] = []
        with os.scandir(base) as it:
            for entry in it:
                if entry.is_symlink() or not entry.is_dir(follow_symlinks=False):
                    continue
                if _DATE_DIR_RE.match(entry.name):
                    entries.append((entry.name, entry.path))
        entries.sort(key=lambda item: item[0])

        remaining: list[tuple[str, str, int]] = []
        total_bytes = 0
        for name, path in entries:
            try:
                dir_date = date.fromisoformat(name)
            except ValueError:
                continue
            if name != today_str and dir_date < cutoff:
                try:
                    shutil.rmtree(path)
                    removed.append(name)
                    continue
                except OSError:
                    pass
            size = _dir_size(path)
            total_bytes += size
            remaining.append((name, path, size))

        limit_bytes = limit_mb * 1024 * 1024
        for name, path, size in remaining:
            if total_bytes <= limit_bytes:
                break
            if name == today_str:
                continue
            try:
                shutil.rmtree(path)
            except OSError:
                continue
            total_bytes -= size
            removed.append(name)
    except Exception:
        pass
    return removed


def _maybe_prune_on_rollover(date_str: str) -> None:
    global _last_pruned_date
    with _global_lock:
        if _last_pruned_date == date_str:
            return
        _last_pruned_date = date_str
    prune_traces(today=date_str)


class _TurnTrace:
    """单个回合的轨迹状态与写入器（线程安全：并行委派的回调来自多个线程）。"""

    def __init__(self, *, turn: str, sid: str, uid: str, channel: str, path: str) -> None:
        self.turn = turn
        self.sid = sid
        self.uid = uid
        self.channel = channel
        self.path = path
        self._lock = threading.Lock()
        self._seen_ids: set[str] = set()
        self._seen_hashes: set[str] = set()
        self._ns_agents: dict[str, str] = {}
        self._delegation_seq: int = 0
        self._active_calls: dict[str, dict[str, Any]] = {}
        self._ended: bool = False

    def write(self, record: dict[str, Any]) -> None:
        ts, stamp = _now_stamp()
        payload = {"ts": ts, "time": stamp, **record}
        line = json.dumps(payload, ensure_ascii=False, default=str)
        with self._lock:
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(line + "\n")
                f.flush()

    def _agent_for_ns_locked(self, ns: str, *, is_memory: bool = False) -> str:
        if not ns and is_memory:
            return "MemoryExtractor"
        if ns:
            best_prefix = ""
            best_agent = ""
            for prefix, label in self._ns_agents.items():
                if ns.startswith(prefix) and len(prefix) > len(best_prefix):
                    best_prefix = prefix
                    best_agent = label
            if best_agent:
                return best_agent
            if "|" in ns:
                return "子专家"
        return "主管"

    def resolve_agent(self, ns: str, *, is_memory: bool = False) -> str:
        with self._lock:
            return self._agent_for_ns_locked(ns, is_memory=is_memory)

    def register_delegation(self, ns: str, subagent_type: str) -> tuple[str, str]:
        with self._lock:
            caller = self._agent_for_ns_locked(ns)
            self._delegation_seq += 1
            target = f"{subagent_type}#{self._delegation_seq}"
            if ns:
                self._ns_agents[ns + "|"] = target
            return caller, target

    def serialize_new_messages(self, messages: list[BaseMessage], max_chars: int) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        with self._lock:
            for msg in messages:
                m_type = str(getattr(msg, "type", "") or type(msg).__name__.lower())
                raw_id = getattr(msg, "id", None)
                msg_id = str(raw_id) if raw_id else ""
                if msg_id:
                    if msg_id in self._seen_ids:
                        out.append({"type": m_type, "id": msg_id, "ref": True})
                        continue
                    self._seen_ids.add(msg_id)
                else:
                    raw_content = getattr(msg, "content", "")
                    digest = _hash_digest({"type": m_type, "content": raw_content})
                    if digest in self._seen_hashes:
                        out.append({"type": m_type, "hash": digest, "ref": True})
                        continue
                    self._seen_hashes.add(digest)
                    entry_hash = digest
                entry: dict[str, Any] = {"type": m_type}
                if msg_id:
                    entry["id"] = msg_id
                else:
                    entry["hash"] = entry_hash
                entry["content"] = _sanitize_value(getattr(msg, "content", ""), max_chars)
                tool_calls = _extract_tool_calls(msg, max_chars)
                if tool_calls:
                    entry["tool_calls"] = tool_calls
                tool_call_id = getattr(msg, "tool_call_id", None)
                if tool_call_id:
                    entry["tool_call_id"] = str(tool_call_id)
                status = getattr(msg, "status", None)
                if status:
                    entry["status"] = str(status)
                name = getattr(msg, "name", None)
                if name:
                    entry["name"] = str(name)
                out.append(entry)
        return out

    def serialize_new_prompts(self, prompts: list[str], max_chars: int) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        with self._lock:
            for prompt in prompts:
                digest = _hash_digest({"type": "prompt", "content": prompt})
                if digest in self._seen_hashes:
                    out.append({"type": "prompt", "hash": digest, "ref": True})
                    continue
                self._seen_hashes.add(digest)
                out.append({"type": "prompt", "hash": digest, "content": _sanitize_str(str(prompt), max_chars)})
        return out

    def start_call(self, run_id: str, info: dict[str, Any]) -> None:
        with self._lock:
            self._active_calls[run_id] = info

    def pop_call(self, run_id: str) -> dict[str, Any]:
        with self._lock:
            return self._active_calls.pop(run_id, {})

    def finish(
        self,
        *,
        sid: str,
        reply_text: str,
        image_count: int,
        awaiting_approval: bool,
        elapsed: float,
        outcome: str,
    ) -> bool:
        """标记回合结束并写入 turn_end；幂等（已结束返回 False）。"""
        now_mono = time.perf_counter()
        with self._lock:
            if self._ended:
                return False
            self._ended = True
            if sid:
                self.sid = sid
            unended = [
                {
                    "kind": str(c.get("kind", "")),
                    "run_id": str(c.get("run_id", "")),
                    "name": str(c.get("name", "")),
                    "agent": str(c.get("agent", "")),
                    "elapsed": round(max(0.0, now_mono - float(c.get("start", now_mono))), 3),
                }
                for c in self._active_calls.values()
            ]
        max_chars = _field_max_chars()
        self.write(
            {
                "event": "turn_end",
                "turn": self.turn,
                "sid": self.sid,
                "outcome": outcome,
                "awaiting_approval": bool(awaiting_approval),
                "dur": round(float(elapsed), 3),
                "reply_text": _sanitize_str(str(reply_text or ""), max_chars),
                "image_count": int(image_count or 0),
                "unended": unended,
            }
        )
        return True


def _resolve_trace() -> _TurnTrace | None:
    turn = logctx.current_turn()
    if turn:
        with _global_lock:
            trace = _active_traces.get(turn)
        if trace is not None:
            return trace
    ctx_trace = _current_trace.get()
    if ctx_trace is not None and (not turn or ctx_trace.turn == turn):
        return ctx_trace
    return None


def start_turn(user_text: str, *, image_count: int = 0, channel: str = "chat") -> None:
    """记录回合开始事件并激活本回合的轨迹上下文。任何异常都只 WARNING 一次。"""
    if not _trace_enabled():
        return
    try:
        fields = logctx.current_fields()
        turn = fields.turn or logctx.new_turn_id()
        date_str = time.strftime("%Y-%m-%d")
        _maybe_prune_on_rollover(date_str)
        filename = f"{time.strftime('%H%M%S')}-{turn}.jsonl"
        path = os.path.join(config.APP_LOG_DIR, "traces", date_str, filename)
        sid = fields.session_id or ""
        uid = _short_uid(fields.user_id)
        norm_channel = _normalize_channel(channel)
        trace = _TurnTrace(turn=turn, sid=sid, uid=uid, channel=norm_channel, path=path)
        with _global_lock:
            _active_traces[turn] = trace
        _current_trace.set(trace)
        max_chars = _field_max_chars()
        trace.write(
            {
                "event": "turn_start",
                "turn": turn,
                "sid": sid,
                "uid": uid,
                "channel": norm_channel,
                "deploy_mode": str(getattr(config, "DEPLOY_MODE", "")),
                "git": redact.git_short_sha() or "",
                "user_text": _sanitize_str(str(user_text or ""), max_chars),
                "image_count": int(image_count or 0),
            }
        )
    except Exception as e:
        _warn_once(e)


def end_turn(
    *,
    reply_text: str,
    image_count: int = 0,
    awaiting_approval: bool = False,
    elapsed: float = 0.0,
    outcome: str = "ok",
) -> None:
    """记录回合结束事件（幂等）。任何异常都只 WARNING 一次。"""
    try:
        fields = logctx.current_fields()
        trace: _TurnTrace | None = None
        if fields.turn:
            with _global_lock:
                trace = _active_traces.pop(fields.turn, None)
        if trace is None:
            ctx_trace = _current_trace.get()
            if ctx_trace is not None and (not fields.turn or ctx_trace.turn == fields.turn):
                trace = ctx_trace
                with _global_lock:
                    _active_traces.pop(trace.turn, None)
        if trace is None:
            return
        trace.finish(
            sid=fields.session_id or "",
            reply_text=reply_text,
            image_count=image_count,
            awaiting_approval=awaiting_approval,
            elapsed=elapsed,
            outcome=outcome,
        )
        if _current_trace.get() is trace:
            _current_trace.set(None)
    except Exception as e:
        _warn_once(e)


class TraceCallbackHandler(BaseCallbackHandler):
    """独立的结构化轨迹回调处理器；只写当前活跃回合的 JSONL 文件，绝不抛异常。"""

    def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[BaseMessage]],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> Any:
        try:
            trace = _resolve_trace()
            if trace is None:
                return
            flat: list[BaseMessage] = []
            for batch in messages or []:
                if isinstance(batch, (list, tuple)):
                    flat.extend(batch)
                elif isinstance(batch, BaseMessage):
                    flat.append(batch)
            ns = _ns_of(metadata)
            agent = trace.resolve_agent(ns, is_memory=_is_memory_extractor_corpus(flat))
            model = _model_name_of(serialized, kwargs)
            rid = str(run_id)
            prid = str(parent_run_id) if parent_run_id else ""
            trace.start_call(
                rid,
                {
                    "kind": "llm",
                    "run_id": rid,
                    "name": model,
                    "agent": agent,
                    "ns": ns,
                    "model": model,
                    "start": time.perf_counter(),
                },
            )
            new_messages = trace.serialize_new_messages(flat, _field_max_chars())
            trace.write(
                {
                    "event": "llm_start",
                    "run_id": rid,
                    "parent_run_id": prid,
                    "ns": ns,
                    "agent": agent,
                    "model": model,
                    "new_messages": new_messages,
                }
            )
        except Exception as e:
            _warn_once(e)

    def on_llm_start(
        self,
        serialized: dict[str, Any],
        prompts: list[str],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> Any:
        try:
            trace = _resolve_trace()
            if trace is None:
                return
            prompt_list = list(prompts or [])
            ns = _ns_of(metadata)
            agent = trace.resolve_agent(ns, is_memory=_is_memory_extractor_corpus(prompt_list))
            model = _model_name_of(serialized, kwargs)
            rid = str(run_id)
            prid = str(parent_run_id) if parent_run_id else ""
            trace.start_call(
                rid,
                {
                    "kind": "llm",
                    "run_id": rid,
                    "name": model,
                    "agent": agent,
                    "ns": ns,
                    "model": model,
                    "start": time.perf_counter(),
                },
            )
            new_messages = trace.serialize_new_prompts(prompt_list, _field_max_chars())
            trace.write(
                {
                    "event": "llm_start",
                    "run_id": rid,
                    "parent_run_id": prid,
                    "ns": ns,
                    "agent": agent,
                    "model": model,
                    "new_messages": new_messages,
                }
            )
        except Exception as e:
            _warn_once(e)

    def on_llm_end(
        self,
        response: Any,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        **kwargs: Any,
    ) -> Any:
        try:
            trace = _resolve_trace()
            if trace is None:
                return
            rid = str(run_id)
            info = trace.pop_call(rid)
            elapsed = time.perf_counter() - float(info.get("start", time.perf_counter()))
            gen = None
            message = None
            if response and getattr(response, "generations", None):
                for sublist in response.generations:
                    if isinstance(sublist, (list, tuple)):
                        if not sublist:
                            continue
                        gen = sublist[0]
                    else:
                        gen = sublist
                    message = getattr(gen, "message", None)
                    break
            max_chars = _field_max_chars()
            content = ""
            if message is not None:
                content = _sanitize_str(extract_text(getattr(message, "content", "")), max_chars)
            elif gen is not None and getattr(gen, "text", None):
                content = _sanitize_str(str(gen.text), max_chars)
            usage = getattr(message, "usage_metadata", None)
            if not usage and isinstance(getattr(response, "llm_output", None), dict):
                usage = response.llm_output.get("token_usage") or response.llm_output.get("usage_metadata")
            trace.write(
                {
                    "event": "llm_end",
                    "run_id": rid,
                    "parent_run_id": str(parent_run_id) if parent_run_id else "",
                    "ns": str(info.get("ns", "")),
                    "agent": str(info.get("agent", "主管")),
                    "model": str(info.get("model", "unknown-model")),
                    "content": content,
                    "thinking": _extract_thinking(message, max_chars),
                    "tool_calls": _extract_tool_calls(message, max_chars),
                    "stop_reason": _extract_stop_reason(gen, message),
                    "usage": _usage_numbers(usage),
                    "dur": round(max(0.0, elapsed), 3),
                }
            )
        except Exception as e:
            _warn_once(e)

    def on_llm_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        **kwargs: Any,
    ) -> Any:
        try:
            trace = _resolve_trace()
            if trace is None:
                return
            rid = str(run_id)
            info = trace.pop_call(rid)
            elapsed = time.perf_counter() - float(info.get("start", time.perf_counter()))
            trace.write(
                {
                    "event": "llm_error",
                    "run_id": rid,
                    "parent_run_id": str(parent_run_id) if parent_run_id else "",
                    "ns": str(info.get("ns", "")),
                    "agent": str(info.get("agent", "主管")),
                    "model": str(info.get("model", "unknown-model")),
                    "error_type": type(error).__name__,
                    "error": _sanitize_str(str(error), _field_max_chars()),
                    "is_interrupt": _is_interrupt(error),
                    "dur": round(max(0.0, elapsed), 3),
                }
            )
        except Exception as e:
            _warn_once(e)

    def on_tool_start(
        self,
        serialized: dict[str, Any],
        input_str: str,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        inputs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> Any:
        try:
            trace = _resolve_trace()
            if trace is None:
                return
            tool_name = str(
                (serialized.get("name") if isinstance(serialized, dict) else None) or kwargs.get("name") or "Tool"
            )
            params: Any = inputs if inputs is not None else input_str
            ns = _ns_of(metadata)
            tool_call_id = str(kwargs.get("tool_call_id") or "")
            subagent_type = ""
            target_agent = ""
            if tool_name == "task" and isinstance(params, dict):
                subagent_type = str(params.get("subagent_type") or "")
            if subagent_type:
                agent, target_agent = trace.register_delegation(ns, subagent_type)
            else:
                agent = trace.resolve_agent(ns)
            rid = str(run_id)
            trace.start_call(
                rid,
                {
                    "kind": "tool",
                    "run_id": rid,
                    "name": tool_name,
                    "agent": agent,
                    "ns": ns,
                    "tool_call_id": tool_call_id,
                    "subagent_type": subagent_type,
                    "target_agent": target_agent,
                    "start": time.perf_counter(),
                },
            )
            record: dict[str, Any] = {
                "event": "tool_start",
                "run_id": rid,
                "parent_run_id": str(parent_run_id) if parent_run_id else "",
                "ns": ns,
                "agent": agent,
                "name": tool_name,
                "tool_call_id": tool_call_id,
                "args": _sanitize_value(params, _field_max_chars()),
            }
            if subagent_type:
                record["subagent_type"] = subagent_type
                record["target_agent"] = target_agent
            trace.write(record)
        except Exception as e:
            _warn_once(e)

    def on_tool_end(
        self,
        output: Any,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> Any:
        try:
            trace = _resolve_trace()
            if trace is None:
                return
            rid = str(run_id)
            info = trace.pop_call(rid)
            elapsed = time.perf_counter() - float(info.get("start", time.perf_counter()))
            raw_result, status = _unwrap_tool_output(output)
            record: dict[str, Any] = {
                "event": "tool_end",
                "run_id": rid,
                "parent_run_id": str(parent_run_id) if parent_run_id else "",
                "ns": str(info.get("ns", "")),
                "agent": str(info.get("agent", "主管")),
                "name": str(info.get("name", "Tool")),
                "tool_call_id": str(info.get("tool_call_id", "")),
                "status": status,
                "result": _sanitize_value(raw_result, _field_max_chars()),
                "dur": round(max(0.0, elapsed), 3),
            }
            if info.get("target_agent"):
                record["target_agent"] = str(info["target_agent"])
            trace.write(record)
        except Exception as e:
            _warn_once(e)

    def on_tool_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> Any:
        try:
            trace = _resolve_trace()
            if trace is None:
                return
            rid = str(run_id)
            info = trace.pop_call(rid)
            elapsed = time.perf_counter() - float(info.get("start", time.perf_counter()))
            record: dict[str, Any] = {
                "event": "tool_error",
                "run_id": rid,
                "parent_run_id": str(parent_run_id) if parent_run_id else "",
                "ns": str(info.get("ns", "")),
                "agent": str(info.get("agent", "主管")),
                "name": str(info.get("name", "Tool")),
                "tool_call_id": str(info.get("tool_call_id", "")),
                "error_type": type(error).__name__,
                "error": _sanitize_str(str(error), _field_max_chars()),
                "is_interrupt": _is_interrupt(error),
                "dur": round(max(0.0, elapsed), 3),
            }
            if info.get("target_agent"):
                record["target_agent"] = str(info["target_agent"])
            trace.write(record)
        except Exception as e:
            _warn_once(e)
