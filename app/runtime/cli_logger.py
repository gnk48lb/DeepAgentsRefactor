"""
app/runtime/cli_logger.py - Agent 执行脉络的日志与回调 (L1)

LangChain 回调处理器与 log_* 函数：把 LLM 调用、工具执行、子专家委派、思考、HITL、回合起止记成日志。
每个事件一条记录，发给项目 logger（按类别分）：

    app.trace.turn      新请求 / 回合收尾
    app.trace.llm       LLM 调用开始 / 结束 / 最终回复 / 异常
    app.trace.tool      工具执行 / 返回 / 异常、子专家委派与战报
    app.trace.hitl      HITL 拦截 / 恢复 / 提醒、LLM / 工具被中断（挂起）
    app.trace.memory    长期记忆检索
    app.trace.thinking  模型思考 / 推理（DEBUG：默认不写文件，APP_LOG_THINKING=1 才写；终端照旧显示）

同一条记录两种用法：
    msg  文件用的一行纯文本：标题 + 全文（只做脱敏，不截断；单条上限 APP_LOG_RECORD_MAX_CHARS 由文件 formatter 管）
    ui   终端渲染提示（kind / 标题 / 预览 / 颜色名）：只有终端 formatter 读它，画出框线与颜色；
         CLI_DEBUG_MAX_CHARS 与 300 / 400 / 500 这几个专用上限只作用在这里的预览上

CLI_DEBUG 只管终端是否渲染（由 app.logging_config 在每次输出时读取），不影响落盘，也不影响这里的任何计算；
输入侧（发给模型的 messages / prompt）永远不写，只写条数。
"""

import json
import logging
import re
import sys
import threading
import time
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import BaseMessage, SystemMessage, ToolMessage
from langgraph.types import Command

from app import config
from app.runtime import trace_recorder
from app.utils import logctx
from app.utils.text import extract_text

# 确保 Windows 控制台启用 ANSI 与 UTF-8 编码
if sys.platform == "win32":
    try:
        import ctypes

        kernel32 = ctypes.windll.kernel32
        handle = kernel32.GetStdHandle(-11)  # STD_OUTPUT_HANDLE
        mode = ctypes.c_ulong()
        if kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            kernel32.SetConsoleMode(handle, mode.value | 0x0004)
    except Exception:
        pass

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
if hasattr(sys.stderr, "reconfigure"):
    try:
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

# 正则表达式用于 Base64 图片脱敏
DATA_URI_REGEX = re.compile(r"data:image/[^;]+;base64,[A-Za-z0-9+/=\s]+")
BASE64_LONG_REGEX = re.compile(r"^[A-Za-z0-9+/=\r\n\s]{200,}$")

# logger 名按类别显式取（不用 __name__）：文件里按它筛"只看工具"之类很方便。
# thinking 的名字要与 app.logging_config.THINKING_LOGGER 一致（那边靠它挡文件、按 APP_LOG_THINKING 放开；tests 断言相等）
_turn_log = logging.getLogger("app.trace.turn")
_llm_log = logging.getLogger("app.trace.llm")
_tool_log = logging.getLogger("app.trace.tool")
_hitl_log = logging.getLogger("app.trace.hitl")
_memory_log = logging.getLogger("app.trace.memory")
_thinking_log = logging.getLogger("app.trace.thinking")

_INFO = logging.INFO


def is_debug_enabled() -> bool:
    """CLI_DEBUG 是否开启（环境变量 CLI_DEBUG，默认开启）。

    现在只有终端渲染受它控制，由 app.logging_config 的 _ConsoleSwitch 在每次输出时读取；本模块的日志记录不看它。
    """
    val = str(getattr(config, "CLI_DEBUG", "1")).strip().lower()
    return val not in ("0", "false", "no", "off")


def get_max_chars() -> int:
    """获取单条输出截断字符数上限（默认 600）；只用于终端预览，文件里是全文"""
    try:
        return int(getattr(config, "CLI_DEBUG_MAX_CHARS", "600"))
    except Exception:
        return 600


def is_metrics_enabled() -> bool:
    """检查是否把 LLM / 回合指标落盘到 storage/llm_metrics.jsonl（环境变量 CLI_METRICS，默认开启）

    故意与 CLI_DEBUG 分开：终端彩色输出关掉后，真实数据仍要继续积累。
    """
    val = str(getattr(config, "CLI_METRICS", "1")).strip().lower()
    return val not in ("0", "false", "no", "off")


# 并行的 task 委派会在不同线程里同时回调，追加写需要一把锁
# （Windows 上多个句柄并发 open-append 可能直接抛错，丢一行也比串成坏 JSON 好）
_metrics_lock = threading.Lock()


def _append_metric(record: dict[str, Any]) -> None:
    """追加一行 JSON 指标到 config.LLM_METRICS_PATH；任何异常静默吞掉，绝不影响主流程"""
    if not is_metrics_enabled():
        return
    try:
        path = str(getattr(config, "LLM_METRICS_PATH", "") or "")
        if not path:
            return
        line = json.dumps(record, ensure_ascii=False, default=str)
        with _metrics_lock:
            with open(path, "a", encoding="utf-8") as f:
                f.write(line + "\n")
    except Exception:
        pass


def _ns_and_thread(metadata: dict[str, Any] | None) -> tuple:
    """从回调 metadata 取 langgraph 命名空间与线程 id

    on_llm_end 的 kwargs 里没有 metadata（只有 run_id / parent_run_id / tags），
    所以这两个值必须在 *_start 阶段就存进 self._llm_runs。
    命名空间用来区分主管与子专家（实测）：主管是单层 'model:<task_id>'，
    子专家是父命名空间用 '|' 拼接的 'tools:<task_id>|model:<task_id>'，即含 '|' 即嵌套。
    """
    md = metadata if isinstance(metadata, dict) else {}
    return str(md.get("langgraph_checkpoint_ns", "") or ""), str(md.get("thread_id", "") or "")


def _user_of(metadata: dict[str, Any] | None) -> str:
    """从回调 metadata 取这次 LLM 调用属于哪个用户（chat_service 的 _run_config 把 user_id 写进了 configurable，
    LangChain 会把 configurable 里的原生类型值带进回调 metadata）。取不到记空串。
    和 _ns_and_thread 一样，必须在 *_start 阶段取：on_llm_end 的 kwargs 里没有 metadata。"""
    md = metadata if isinstance(metadata, dict) else {}
    return str(md.get("user_id", "") or "")


def _usage_numbers(usage: Any) -> dict[str, int]:
    """从 usage_metadata 取四个数值（含缓存读写），拿不到一律记 0"""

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


def _model_name_of(serialized: Any, kwargs: dict[str, Any] | None = None) -> str:
    """从 serialized / invocation_params 里取模型名（取不到返回 unknown-model）"""
    model_name: str | None = "unknown-model"
    if isinstance(serialized, dict):
        model_name = (
            serialized.get("kwargs", {}).get("model")
            or serialized.get("name")
            or (serialized.get("id", [])[-1] if serialized.get("id") else None)
        )
    if (not model_name or model_name == "unknown-model") and isinstance(kwargs, dict):
        inv = kwargs.get("invocation_params", {})
        if isinstance(inv, dict) and inv.get("model"):
            model_name = inv.get("model")
    return model_name or "unknown-model"


def _desensitize_str(s: str) -> str:
    """脱敏字符串中的 Base64 内容"""
    try:
        s = DATA_URI_REGEX.sub("<Base64 Image>", s)
        # 若整串长度 > 200 且无空字符间隔，匹配纯 Base64 数据串
        if len(s) > 200 and not any(c.isspace() for c in s) and BASE64_LONG_REGEX.match(s):
            return f"<Base64 Data, len={len(s)}>"
    except Exception:
        pass
    return s


def _desensitize_obj(obj: Any) -> Any:
    """递归脱敏对象中可能内嵌的 Base64 字典与列表"""
    try:
        if isinstance(obj, str):
            return _desensitize_str(obj)
        elif isinstance(obj, dict):
            if obj.get("type") == "image_url" and "image_url" in obj:
                return {"type": "image_url", "image_url": "<Base64 Image>"}
            return {k: _desensitize_obj(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [_desensitize_obj(x) for x in obj]
    except Exception:
        pass
    return obj


def _format_full(obj: Any, indent: int | None = 2) -> str:
    """
    Base64 脱敏的全文，不截断：
    - 将 Base64 图片替换为 <Base64 Image> 或 <Base64 Data, len=...>
    - 针对多模态列表提取文本块与图片计数 🖼️ xN
    - 结构化数据按 indent 转 JSON（终端预览用缩进，文件用 None 的紧凑一行）
    """
    try:
        if obj is None:
            return "(空)"

        # 如果是带有 content 属性的消息对象
        if hasattr(obj, "content"):
            obj = getattr(obj, "content", "")

        # 多模态列表检测
        if isinstance(obj, list):
            has_image = any(isinstance(x, dict) and (x.get("type") == "image_url" or "image_url" in x) for x in obj)
            if has_image:
                img_count = sum(
                    1 for x in obj if isinstance(x, dict) and (x.get("type") == "image_url" or "image_url" in x)
                )
                text_parts = [
                    str(x.get("text", ""))
                    for x in obj
                    if isinstance(x, dict) and x.get("type") == "text" and x.get("text")
                ]
                text_summary = " ".join(text_parts).strip()
                return f"🖼️ 图片 x{img_count}" + (f" | 文本: {text_summary}" if text_summary else "")

        # 结构化数据或字符串处理
        if isinstance(obj, (dict, list)):
            return json.dumps(_desensitize_obj(obj), ensure_ascii=False, indent=indent)
        return _desensitize_str(str(obj))
    except Exception:
        try:
            return str(obj)
        except Exception:
            return "(预览失败)"


def _clip(text: str, limit: int) -> str:
    """终端预览的截断：超过 limit 时截断并提示字符数"""
    if len(text) > limit:
        return text[:limit] + f"\n... (共 {len(text)} 字符，已截断)"
    return text


def _format_preview(obj: Any, max_chars: int | None = None) -> str:
    """终端预览：脱敏后的全文按 max_chars（默认 CLI_DEBUG_MAX_CHARS）截断"""
    limit = max_chars if max_chars is not None else get_max_chars()
    return _clip(_format_full(obj), limit)


def _texts(obj: Any, max_chars: int | None = None) -> tuple[str, str]:
    """(文件用的全文, 终端用的预览)：两者都脱敏；全文是紧凑的 JSON、不截断，预览是缩进的 JSON、按上限截断。"""
    return _format_full(obj, None), _format_preview(obj, max_chars)


def _report_of(output: Any) -> Any:
    """子专家战报要记的内容：task 工具返回 Command(update={"messages": [...]}) 时只取最后一条 ToolMessage 的正文
    （整个 Command 的 repr 与前一条「输出回复」重复）；content 不是 str（如内容块列表）时用 str() 兜底。
    不是 Command、没有 ToolMessage、取值出错都原样返回。只读，不改 output。"""
    try:
        if not isinstance(output, Command) or not isinstance(output.update, dict):
            return output
        messages = output.update.get("messages")
        if not isinstance(messages, (list, tuple)):
            return output
        for msg in reversed(messages):
            if isinstance(msg, ToolMessage):
                return msg.content if isinstance(msg.content, str) else str(msg.content)
        return output
    except Exception:
        return output


# ── 发记录：msg 给文件（标题 + 全文），ui 给终端（框线 / 颜色 / 预览）──


def _emit_line(
    logger: logging.Logger,
    level: int,
    text: str,
    color: str,
    *,
    bold: str | None = None,
    gap: bool = False,
    shown: str | None = None,
) -> None:
    """一行事件。bold 是要加粗的子串（agent 名）；gap 表示终端上前面空一行；
    shown 给了就是终端上显示的文字（带 ┌── └── 这类树形符号），文件里仍是不带框线字符的 text。"""
    ui: dict[str, Any] = {"kind": "line", "color": color, "bold": bold, "gap": gap}
    if shown is not None:
        ui["text"] = shown
    logger.log(level, text, extra={"ui": ui})


def _emit_box(
    logger: logging.Logger,
    level: int,
    title: str,
    full: str,
    shown: str,
    color: str,
    *,
    exc: BaseException | None = None,
) -> None:
    """带正文的事件：文件里是 `标题 | 全文`，终端画成框，框里是 shown（预览）。exc 是真实异常时一并带栈（只进文件）。"""
    logger.log(
        level,
        f"{title} | {full}",
        exc_info=exc,
        extra={"ui": {"kind": "box", "title": title, "body": shown, "color": color}},
    )


def _emit_banner(logger: logging.Logger, level: int, full_lines: list[str], shown_lines: list[str], color: str) -> None:
    """阶段横幅：文件里是各行（全文）用换行连起来，终端画成横幅，横幅里是 shown_lines（预览）。"""
    logger.log(
        level,
        "\n".join(full_lines),
        extra={"ui": {"kind": "banner", "lines": shown_lines, "color": color}},
    )


def _identify_agent(messages: Any, metadata: dict[str, Any] | None, serialized: dict[str, Any] | None) -> str:
    """从上下文消息特征、metadata 与 serialized 中识别调用 LLM 的角色名"""
    try:
        # 1. 尝试从 messages 中提取系统提示词与首条消息特征
        sys_texts = []
        all_texts = []
        if isinstance(messages, list):
            for item in messages:
                if isinstance(item, list):
                    for m in item:
                        c = getattr(m, "content", "")
                        if isinstance(m, SystemMessage):
                            sys_texts.append(extract_text(c))
                        all_texts.append(extract_text(c))
                elif isinstance(item, BaseMessage):
                    c = getattr(item, "content", "")
                    if isinstance(item, SystemMessage):
                        sys_texts.append(extract_text(c))
                    all_texts.append(extract_text(c))

        corpus = "\n".join(sys_texts) if sys_texts else "\n".join(all_texts[:3])

        if "你是一个多智能体系统的主 Agent" in corpus:
            return "MainAgent (Orchestrator)"
        if "个人隐私与偏好提取官" in corpus:
            return "MemoryExtractor"

        # 精准匹配专家 Agent（使用否定后行断言 (?<!如果) 排除 WORKER_BASE_PROMPT 中的举例 "如果你是 MapAgent"）
        agent_match = re.search(r"(?<!如果)你是\s*([A-Za-z]+Agent)", corpus)
        if agent_match:
            candidate = agent_match.group(1)
            if candidate in (
                "KnowledgeAgent",
                "FileAgent",
                "MapAgent",
                "CodeAgent",
                "MediaAgent",
                "BrowserAgent",
                "DesktopAgent",
            ):
                return candidate
        if "KnowledgeAgent" in corpus and "知识百科专家" in corpus:
            return "KnowledgeAgent"

        # 2. 尝试从 metadata 中识别（langgraph / deepagents 命名空间）
        if metadata and isinstance(metadata, dict):
            checkpoint_ns = str(metadata.get("checkpoint_ns", ""))
            node = str(metadata.get("langgraph_node", ""))
            for role in (
                "FileAgent",
                "DesktopAgent",
                "BrowserAgent",
                "KnowledgeAgent",
                "MapAgent",
                "CodeAgent",
                "MediaAgent",
            ):
                if role in checkpoint_ns or role in node:
                    return role

            # 若 checkpoint_ns 为空，说明是顶层主图
            if not checkpoint_ns:
                return "MainAgent (Orchestrator)"

            if checkpoint_ns and not checkpoint_ns.startswith(("model:", "tools:")):
                return checkpoint_ns

        # 3. 尝试从 serialized 获取名称
        if serialized and isinstance(serialized, dict):
            s_name = serialized.get("name")
            if s_name:
                return str(s_name)

        return "MainAgent (Orchestrator)"
    except Exception:
        return "Agent"


def _is_interrupt(error: BaseException) -> bool:
    """GraphInterrupt / NodeInterrupt 是 HITL 的"挂起"，不是错误"""
    err_type = type(error).__name__
    return err_type in ("GraphInterrupt", "NodeInterrupt") or "Interrupt" in err_type


class CLIDebugCallbackHandler(BaseCallbackHandler):
    """
    Agent 执行脉络回调处理器：
    挂载到 LangChain RunnableConfig 的 callbacks 中，实时捕获 LLM 与工具执行生命周期，记成日志（终端渲染与落盘各取所需）。
    所有回调方法均包含防御性异常处理，保证主流程绝对安全。
    """

    def __init__(self):
        super().__init__()
        self._llm_runs: dict[UUID, dict[str, Any]] = {}
        self._tool_runs: dict[UUID, dict[str, Any]] = {}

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
            agent_name = _identify_agent(messages, metadata, serialized)
            model_name = _model_name_of(serialized, kwargs)
            ns, thread = _ns_and_thread(metadata)
            user = _user_of(metadata)

            # 与终端渲染解耦：begin 信息要记下，供 on_llm_end 计算耗时与落盘
            self._llm_runs[run_id] = {
                "agent": agent_name,
                "model": model_name,
                "ns": ns,
                "thread": thread,
                "user": user,
                "turn": logctx.current_turn() or "",
                "start": time.perf_counter(),
            }

            if not _llm_log.isEnabledFor(_INFO):
                return
            # 只记 agent、模型与消息条数：发给模型的 messages 内容（输入侧）不写，终端和文件都一样
            msg_count = sum(len(sub) if isinstance(sub, list) else 1 for sub in messages) if messages else 0
            _emit_line(
                _llm_log,
                _INFO,
                f"🤖 [LLM 调用开始] {agent_name} (model={model_name}, 消息数={msg_count})",
                "magenta",
                bold=agent_name,
            )
        except Exception:
            pass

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
            prompt_corpus = "\n".join(prompts) if prompts else ""
            if "个人隐私与偏好提取官" in prompt_corpus:
                agent_name = "MemoryExtractor"
            else:
                agent_name = _identify_agent(None, metadata, serialized)

            model_name = _model_name_of(serialized, kwargs)
            ns, thread = _ns_and_thread(metadata)
            user = _user_of(metadata)

            self._llm_runs[run_id] = {
                "agent": agent_name,
                "model": model_name,
                "ns": ns,
                "thread": thread,
                "user": user,
                "turn": logctx.current_turn() or "",
                "start": time.perf_counter(),
            }

            if not _llm_log.isEnabledFor(_INFO):
                return
            # 同上：只记 Prompt 条数，prompt 内容不写
            _emit_line(
                _llm_log,
                _INFO,
                f"🤖 [LLM 调用开始] {agent_name} (model={model_name}, Prompt 数={len(prompts)})",
                "magenta",
                bold=agent_name,
            )
        except Exception:
            pass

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
            info = self._llm_runs.pop(run_id, {})
            agent_name = info.get("agent", "Agent")
            start = info.get("start", time.perf_counter())
            elapsed = time.perf_counter() - start

            # 获取 Generation 与 AIMessage
            # generations 有两种形状：LLMResult 是 List[List[Generation]]（嵌套），
            # ChatResult 是 List[Generation]（扁平）。两种都要能取到 message。
            gen = None
            message = None
            if response and hasattr(response, "generations") and response.generations:
                for sublist in response.generations:
                    if isinstance(sublist, (list, tuple)):
                        if not sublist:
                            continue
                        gen = sublist[0]
                    else:
                        gen = sublist
                    message = getattr(gen, "message", None)
                    break

            # 1. 提取 Token 统计与缓存命中
            usage = getattr(message, "usage_metadata", None)
            if not usage and hasattr(response, "llm_output") and isinstance(response.llm_output, dict):
                usage = response.llm_output.get("token_usage") or response.llm_output.get("usage_metadata")

            # 1b. 落盘结构化指标（独立于终端渲染，异常在 _append_metric 内吞掉）
            numbers = _usage_numbers(usage)
            tool_calls = getattr(message, "tool_calls", None) or []
            _append_metric(
                {
                    "type": "llm",
                    "ts": time.time(),
                    "dur": round(elapsed, 3),
                    "agent": agent_name,
                    "model": info.get("model", "unknown-model"),
                    "ns": info.get("ns", ""),
                    "thread": info.get("thread", ""),
                    "user": info.get("user", ""),
                    "turn": info.get("turn", ""),
                    "run_id": str(run_id),
                    "parent_run_id": str(parent_run_id) if parent_run_id else "",
                    "has_tool_calls": bool(tool_calls),
                    "tool_names": [str(tc.get("name", "")) for tc in tool_calls if isinstance(tc, dict)],
                    **numbers,
                }
            )

            tok_str = ""
            if usage and isinstance(usage, dict):
                in_tok = usage.get("input_tokens")
                out_tok = usage.get("output_tokens")
                tot_tok = usage.get("total_tokens")
                parts = []
                if tot_tok is not None:
                    parts.append(f"in={in_tok}, out={out_tok}, total={tot_tok}")
                details = usage.get("input_token_details", {})
                if isinstance(details, dict):
                    cache_read = details.get("cache_read")
                    if cache_read:
                        parts.append(f"cache_read={cache_read}")
                if parts:
                    tok_str = f" | tokens: {', '.join(parts)}"

            if _llm_log.isEnabledFor(_INFO):
                _emit_line(
                    _llm_log,
                    _INFO,
                    f"🤖 [LLM 调用结束] {agent_name} (耗时 {elapsed:.2f}s{tok_str})",
                    "magenta",
                    bold=agent_name,
                )

            # 2. 提取模型思考与推理过程（DEBUG：server 默认不产生，也就不做提取）
            thinking_texts = []
            if message and _thinking_log.isEnabledFor(logging.DEBUG):
                content = getattr(message, "content", None)
                if isinstance(content, list):
                    for block in content:
                        if isinstance(block, dict):
                            b_type = block.get("type", "")
                            if b_type in ("thinking", "reasoning", "thought"):
                                t = block.get("thinking") or block.get("thought") or block.get("text")
                                if t and str(t).strip():
                                    thinking_texts.append(str(t).strip())
                            elif "thinking" in block and block["thinking"]:
                                thinking_texts.append(str(block["thinking"]).strip())
                            elif "thought" in block and block["thought"]:
                                thinking_texts.append(str(block["thought"]).strip())
                            elif "reasoning_content" in block and block["reasoning_content"]:
                                thinking_texts.append(str(block["reasoning_content"]).strip())

                add_kwargs = getattr(message, "additional_kwargs", {})
                if isinstance(add_kwargs, dict):
                    for k in ("thinking", "reasoning_content", "thoughts", "thought"):
                        val = add_kwargs.get(k)
                        if val and isinstance(val, str) and val.strip():
                            if val.strip() not in thinking_texts:
                                thinking_texts.append(val.strip())

                # 伴随 tool_calls 输出的推理/说明文本
                if getattr(message, "tool_calls", None):
                    text_part = extract_text(content).strip()
                    if text_part and text_part not in thinking_texts:
                        thinking_texts.append(text_part)

            if thinking_texts:
                full, shown = _texts("\n".join(thinking_texts))
                _emit_box(_thinking_log, logging.DEBUG, f"💭 [{agent_name} 思考 / 推理]", full, shown, "gray")

            # 3. 提取工具调用与委派决策
            tool_calls = getattr(message, "tool_calls", None) if message else None
            if tool_calls:
                if _tool_log.isEnabledFor(_INFO):
                    for tc in tool_calls:
                        tc_name = tc.get("name", "tool")
                        tc_args = tc.get("args", {})
                        if tc_name == "task":
                            subagent = tc_args.get("subagent_type", "未知专家")
                            desc = tc_args.get("description", "")
                            body = f"目标专家: {subagent}\n任务指令: {desc}"
                            _emit_box(_tool_log, _INFO, f"📡 [MainAgent 委派子专家] ➔ {subagent}", body, body, "cyan")
                        else:
                            full_args, shown_args = _texts(tc_args)
                            _emit_box(
                                _tool_log,
                                _INFO,
                                f"🎯 [{agent_name} 决定调用工具] {tc_name}",
                                f"工具名称: {tc_name}\n调用参数: {full_args}",
                                f"工具名称: {tc_name}\n调用参数: {shown_args}",
                                "yellow",
                            )
            elif _llm_log.isEnabledFor(_INFO):
                # 无工具调用时的正文回复或子专家阶段汇报
                reply_text = ""
                if message:
                    reply_text = extract_text(getattr(message, "content", "")).strip()
                if not reply_text and gen and hasattr(gen, "text"):
                    reply_text = str(gen.text).strip()
                if reply_text:
                    title = f"💬 [{agent_name} 输出回复] (耗时 {elapsed:.2f}s{tok_str})"
                    full, shown = _texts(reply_text)
                    _emit_box(_llm_log, _INFO, title, full, shown, "green")
                else:
                    gen_info = getattr(gen, "generation_info", {}) or {}
                    resp_meta = getattr(message, "response_metadata", {}) or {}
                    finish_reason = gen_info.get("finish_reason") or resp_meta.get("finish_reason")
                    if finish_reason:
                        _emit_line(
                            _llm_log,
                            _INFO,
                            f"⚠️  [{agent_name} 未产生文本回复 | finish_reason={finish_reason}]",
                            "yellow",
                        )
        except Exception:
            pass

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
            # 先无条件 pop，避免 _llm_runs 残留 run_id
            info = self._llm_runs.pop(run_id, {})
            agent_name = info.get("agent", "Agent")
            start = info.get("start", time.perf_counter())
            elapsed = time.perf_counter() - start

            if _is_interrupt(error):
                _emit_line(_hitl_log, _INFO, f"⏸️  [LLM 执行挂起] {agent_name}: 触发状态中断", "yellow")
                return

            body = f"错误类型: {type(error).__name__}\n错误详情: {str(error)}"
            title = f"❌ [LLM 调用异常] {agent_name} (耗时 {elapsed:.2f}s)"
            _emit_box(_llm_log, logging.ERROR, title, body, body, "red", exc=error)
        except Exception:
            pass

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
            tool_name = (
                (serialized.get("name") if isinstance(serialized, dict) else None) or kwargs.get("name") or "Tool"
            )
            params = inputs if inputs is not None else input_str
            subagent = None
            if tool_name == "task" and isinstance(params, dict):
                subagent = params.get("subagent_type")

            # 无条件登记：终端渲染关掉（CLI_DEBUG=0）时 on_tool_end 也要算得出工具耗时
            self._tool_runs[run_id] = {
                "name": tool_name,
                "subagent": subagent,
                "start": time.perf_counter(),
            }

            if not _tool_log.isEnabledFor(_INFO):
                return
            if tool_name == "task":
                target = f" -> {subagent}" if subagent else ""
                text = f"🚀 [进入子专家执行{target}] ..."
                _emit_line(_tool_log, _INFO, text, "blue", gap=True, shown=f"┌── {text}")
            else:
                full, shown = _texts(params)
                _emit_box(_tool_log, _INFO, f"🔧 [工具执行] {tool_name}", f"参数: {full}", f"参数: {shown}", "yellow")
        except Exception:
            pass

    def on_tool_end(
        self,
        output: Any,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> Any:
        try:
            info = self._tool_runs.pop(run_id, {})
            name = info.get("name", "Tool")
            subagent = info.get("subagent")
            start = info.get("start", time.perf_counter())
            elapsed = time.perf_counter() - start

            if not _tool_log.isEnabledFor(_INFO):
                return
            if name == "task":
                full, shown = _texts(_report_of(output))
                target = f" ({subagent})" if subagent else ""
                text = f"🏁 [子专家执行完毕{target}] (耗时 {elapsed:.2f}s)"
                _emit_line(_tool_log, _INFO, text, "blue", shown=f"└── {text}")
                _emit_box(_tool_log, _INFO, f"📋 [子专家战报摘要{target}]", full, shown, "blue")
            else:
                full, shown = _texts(output)
                _emit_box(_tool_log, _INFO, f"🟢 [工具返回] {name} (耗时 {elapsed:.2f}s)", full, shown, "green")
        except Exception:
            pass

    def on_tool_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> Any:
        try:
            info = self._tool_runs.pop(run_id, {})
            name = info.get("name", "Tool")
            start = info.get("start", time.perf_counter())
            elapsed = time.perf_counter() - start

            if _is_interrupt(error):
                _emit_line(_hitl_log, _INFO, f"⏸️  [工具执行挂起] {name}: 触发敏感操作人工授权拦截 (HITL)", "yellow")
                return

            body = f"错误类型: {type(error).__name__}\n错误详情: {str(error)}"
            title = f"❌ [工具异常] {name} (耗时 {elapsed:.2f}s)"
            _emit_box(_tool_log, logging.ERROR, title, body, body, "red", exc=error)
        except Exception:
            pass


def _image_count(image_url: Any) -> int:
    """日志里只显示张数：image_url 可以是一个字符串或字符串序列；链接与 base64 绝不打印。"""
    if not image_url:
        return 0
    if isinstance(image_url, str):
        return 1
    try:
        return sum(1 for item in image_url if item)
    except TypeError:
        return 1


def log_turn_start(text: str, image_url: Any = None, *, channel: str = "chat") -> None:
    """记录新一轮请求开始（含时间戳、用户原话、是否附带图片及张数）；文件里是用户原话全文，终端预览 300 字"""
    try:
        n_images = _image_count(image_url)
        trace_recorder.start_turn(text, image_count=n_images, channel=channel)
        if not _turn_log.isEnabledFor(_INFO):
            return
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
        has_img = f"是 ({n_images} 张图片)" if n_images else "否"
        head = f"📥 [新请求] {timestamp} | 附带图片: {has_img}"
        full = _format_full(text, None)
        shown = _format_preview(text, max_chars=300)
        _emit_banner(_turn_log, _INFO, [head, f"用户输入: {full}"], [head, f"用户输入: {shown}"], "cyan")
    except Exception:
        pass


def log_memory_status(hit: bool, details: str = "") -> None:
    """记录长期记忆检索结果（是否命中并注入当轮上下文）"""
    try:
        if not _memory_log.isEnabledFor(_INFO):
            return
        if hit:
            title = "🧠 [长期记忆检索] 状态: 命中并注入当轮上下文"
            full, shown = _texts(details)
            _emit_box(_memory_log, _INFO, title, full, shown, "cyan")
        else:
            _emit_line(_memory_log, _INFO, "🧠 [长期记忆检索] 状态: 未命中相关历史记忆", "gray")
    except Exception:
        pass


def log_hitl_status(event_type: str, detail: str = "") -> None:
    """记录 HITL 挂起等待授权 / 用户输入 Y 或 N 恢复执行的提示"""
    try:
        if not _hitl_log.isEnabledFor(_INFO):
            return
        if event_type in ("SUSPEND", "AWAITING_APPROVAL"):
            head = "🛡️ [HITL 敏感操作拦截] 等待人工授权 (回复 Y 允许 / N 拒绝)"
            full, shown = _format_full(detail, None), _format_preview(detail, max_chars=500)
            _emit_banner(_hitl_log, _INFO, [head, full], [head, shown], "red")
        elif event_type == "RESUMED":
            content = f"授权指令: {detail.strip().upper()} (恢复 Agent 执行流程)"
            _emit_box(_hitl_log, _INFO, "🔓 [HITL 恢复执行]", content, content, "cyan")
        elif event_type == "REMIND":
            content = f"收到输入: {detail}\n当前仍处于敏感操作授权挂起状态，提示用户回复 Y/N。"
            _emit_box(_hitl_log, _INFO, "⚠️ [HITL 授权提醒]", content, content, "yellow")
    except Exception:
        pass


_TURN_OUTCOME_STATUS: dict[str, str] = {
    "ok": "正常结束",
    "timeout": "超时中止",
    "user_stop": "用户中止",
    "recursion_limit": "步骤超限",
    "error": "异常结束",
}
_TURN_OUTCOME_COLORS: dict[str, str] = {
    "ok": "green",
    "timeout": "yellow",
    "user_stop": "yellow",
    "recursion_limit": "yellow",
    "error": "red",
}


def log_turn_end(
    reply_text: str, image_count: int, awaiting_approval: bool, elapsed: float, *, outcome: str = "ok"
) -> None:
    """记录本轮处理完毕的总耗时、发件箱图片数、结局与最终回复；文件里是回复全文，终端预览 400 字"""
    try:
        trace_recorder.end_turn(
            reply_text=reply_text,
            image_count=int(image_count or 0),
            awaiting_approval=bool(awaiting_approval),
            elapsed=float(elapsed),
            outcome=outcome,
        )
        fields = logctx.current_fields()
        _append_metric(
            {
                "type": "turn",
                "ts": time.time(),
                "dur": round(float(elapsed), 3),
                "image_count": int(image_count or 0),
                "awaiting_approval": bool(awaiting_approval),
                "reply_chars": len(reply_text or ""),
                "outcome": outcome,
                "sid": fields.session_id or "",
                "turn": fields.turn or "",
            }
        )
        if not _turn_log.isEnabledFor(_INFO):
            return
        status_str = "等待人工授权" if awaiting_approval else _TURN_OUTCOME_STATUS.get(outcome, str(outcome))
        head = f"📤 [回合收尾] 总耗时: {elapsed:.2f}s | 发件箱图片: {image_count} 张 | 状态: {status_str}"
        full = _format_full(reply_text, None)
        shown = _format_preview(reply_text, max_chars=400)
        color = "yellow" if awaiting_approval else _TURN_OUTCOME_COLORS.get(outcome, "yellow")
        _emit_banner(_turn_log, _INFO, [head, f"回复内容: {full}"], [head, f"回复内容: {shown}"], color)
    except Exception:
        pass
