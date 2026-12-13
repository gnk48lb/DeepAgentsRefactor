"""阶段性进度汇报：主管委派较慢的任务时，先给用户发一句简短进度 (所在层: L1)

只在 cloud 形态且 config.PROGRESS_ENABLED 时由 chat_service 启用（两个条件都在调用时现读，不缓存）。

三件事：
- ProgressChannel：每轮对话一个，管“什么时候发、发不发”。快任务靠“延迟发送 + 提前结束就撤销”天然 0 条；
  条数 / 间隔 / 去重 / 熔断是兜底护栏。推送一律 best-effort：sink 抛什么都不能影响这一轮的回复。
- ProgressMiddleware：只挂在 cloud 主图上，从主管每次模型调用的结果里取出“同轮 text + task 调用”里的那句话，
  交给 channel 排期。只实现 awrap_model_call，不实现 before_model / after_model：后两者会给主图每次循环多加图节点，
  吃掉 AGENT_RECURSION_LIMIT（实测每次委派 4 步 → 6 步，连续委派 9 次就会 GraphRecursionError）；awrap_model_call 不产生节点，零额外步数。
- contextvars：sink 由接入层（QQ 插件 / CLI）绑定，channel 由 chat_service.wake 创建（同 steering / outbox 的范式）。
  process_message 的签名被测试钉死，所以不能用参数传 sink。

“委派门控”：channel 只在主管**正在等 task 返回**时才会真的发。主管在想下一步或写最终回答期间（模型调用期间）到期的进度先扣着，
等这次模型调用返回——返回的是最终回答就撤销（否则用户会在答案前 1 秒收到一句过时的“我先查一下资料”），
返回的是新的 task 调用就用新文案发出去（连续几个短任务也能让用户听到一声）。
"""

import asyncio
import contextvars
import re
import time
from typing import Any, Awaitable, Callable, Optional

from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import AIMessage

from app import config
from app.utils.text import URL_REGEX, extract_text

ProgressSink = Callable[[str], Awaitable[None]]

TRIGGER_TOOL = "task"

# 模板兜底：模型没写、或写得不合格时按 subagent_type 选一句。不含点号 / 链接 / 内部名，所以不再过 sanitize。
FALLBACK_TEXTS = {
    "KnowledgeAgent": "我先查一下资料，稍等。",
    "MapAgent": "我先查一下地图和天气相关的信息，稍等。",
    "MediaAgent": "我先检索一下资料库，稍等。",
    "CodeAgent": "我在云端处理一下数据，可能要一会儿。",
}
FALLBACK_MULTI = "我分几路同时查一下，稍等。"
FALLBACK_DEFAULT = "我先处理一下，稍等。"

_MIN_CHARS = 4
_SENTENCE_END = "。！？；!?;"
_MD_PREFIX = re.compile(r"^(?:#{1,6}\s+|[-*+]\s+|\d+[.、)）]\s*|>\s*)+")
_MD_INLINE = re.compile(r"\*\*|__|`")
# 拒绝而不修补：像文件名 / 域名、沙箱路径、内部专家名 / 工具名
_FILELIKE = re.compile(r"\w\.[A-Za-z]{2,5}\b")
_PATHLIKE = re.compile(r"(?:^|[\s(（])/(?:work|skills|_artifacts|tmp|home|mnt)\b")
_INTERNAL = re.compile(r"(?:Knowledge|Map|Media|Code|File|Desktop|Browser|SQL)Agent|sub-?agent|task\s*工具|调用\s*task", re.IGNORECASE)


def sanitize(text: str, max_chars: int) -> Optional[str]:
    """把模型写的进度句整成可发的一行；不合格返回 None（调用方改用模板或不发）。纯函数。

    只做无损整形（取首行、去 Markdown 标记、压空白、截断）；含泄露内容（代码围栏、URL、像文件名的词、沙箱路径、内部专家名）
    一律判不合格而不是“修补”——修补会留下半截话。
    """
    if not text or "```" in text:
        return None
    first = next((ln.strip() for ln in text.splitlines() if ln.strip()), "")
    first = _MD_INLINE.sub("", _MD_PREFIX.sub("", first))
    first = " ".join(first.split())
    if len(first) < _MIN_CHARS:
        return None
    if URL_REGEX.search(first) or _FILELIKE.search(first) or _PATHLIKE.search(first) or _INTERNAL.search(first):
        return None
    if len(first) > max_chars * 2:
        return None
    if len(first) > max_chars:
        cut = max((first.rfind(c, 0, max_chars) for c in _SENTENCE_END), default=-1)
        first = first[: cut + 1] if cut >= 7 else first[: max_chars - 1] + "…"
    return first


def fallback_text(task_calls: list) -> str:
    """按本条回复里 task 调用的 subagent_type 选模板：两个及以上不同专家 → 并行文案；未知专家 → 通用文案。"""
    kinds = []
    for tc in task_calls:
        args = tc.get("args") if isinstance(tc, dict) else None
        kind = str((args or {}).get("subagent_type") or "")
        if kind not in kinds:
            kinds.append(kind)
    if len(kinds) >= 2:
        return FALLBACK_MULTI
    return FALLBACK_TEXTS.get(kinds[0], FALLBACK_DEFAULT) if kinds else FALLBACK_DEFAULT


class ProgressChannel:
    """一轮对话的进度通道。放在 ContextVar 里，所以每个用户（每个 wake）各有一份，互不串。

    只在 asyncio 事件循环里用。clock / sleep 可注入，测试用确定性假时钟。
    """

    def __init__(
        self,
        sink: ProgressSink,
        *,
        delay: float,
        min_interval: float,
        max_per_turn: int,
        max_chars: int,
        session_id: str = "",
        drain_timeout: float = 3.0,
        sink_timeout: float = 8.0,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ):
        self.sink = sink
        self.delay, self.min_interval = delay, min_interval
        self.max_per_turn, self.max_chars = max_per_turn, max_chars
        self.session_id = session_id
        self.drain_timeout, self.sink_timeout = drain_timeout, sink_timeout
        self.clock, self.sleep = clock, sleep
        self.sent = 0                                   # 已发（含在途 / 失败）条数，保守计数
        self.last_text = ""
        self.last_sent_at: Optional[float] = None
        self._pending: Optional[tuple[str, str]] = None  # (text, source)
        self._due = 0.0
        self._tasks: set[asyncio.Task] = set()
        self._inflight: Optional[asyncio.Task] = None
        self._closed = False
        self._broken = False
        self._lock = asyncio.Lock()
        self._delegating = asyncio.Event()              # 置位 = 主管正在等 task 返回，此时才允许真的发

    # ── 排期 ──────────────────────────────────────────────

    def offer(self, text: str, *, source: str = "model") -> bool:
        """同步、不抛异常。返回这一条是否排上了待发槽。

        每一条都要先熬过 delay（从“这次委派开始”算起）才发：后续阶段的短收尾同样不值得再打扰用户。
        待发槽里已经有内容时只换文本、不改到期时间（覆盖不续期），否则一直有新文案就永远发不出去。
        """
        if self._closed or self._broken or not text or self.sent >= self.max_per_turn:
            return False
        if text == self.last_text or (self._pending is not None and text == self._pending[0]):
            return False
        if self._pending is not None:
            self._pending = (text, source)
            return True
        due = self.clock() + self.delay
        if self.last_sent_at is not None:
            due = max(due, self.last_sent_at + self.min_interval)
        self._pending, self._due = (text, source), due
        task = asyncio.get_running_loop().create_task(self._run())
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return True

    def set_delegating(self, flag: bool) -> None:
        """主管开始（继续）调模型 → False；刚发出 task 调用 → True。"""
        if flag:
            self._delegating.set()
        else:
            self._delegating.clear()

    def cancel_pending(self) -> None:
        """撤销还没开始推送的待发进度（不关闭 channel，之后仍可再 offer）。在途的那一条不动。"""
        self._pending = None
        inflight = self._inflight
        for t in list(self._tasks):
            if t is not inflight and not t.done():
                t.cancel()

    async def _run(self) -> None:
        wait = self._due - self.clock()
        if wait > 0:
            await self.sleep(wait)
        await self._delegating.wait()                    # 门控：主管在写下一步 / 最终回答时不发，等下一次委派开始（或被撤销）
        async with self._lock:
            pending, self._pending = self._pending, None
            if pending is None or self._closed or self._broken:
                return
            text, source = pending
            self._inflight = asyncio.current_task()
            self.sent += 1
            self.last_text, self.last_sent_at = text, self.clock()
            try:
                await asyncio.wait_for(self.sink(text), timeout=self.sink_timeout)
                print(f"📣 [progress] 已发送第 {self.sent} 条进度（来源={source}，{len(text)} 字，会话 {self.session_id[:8]}）")
            except Exception as e:                       # CancelledError 是 BaseException，不吞：/stop 照常生效
                self._broken = True
                kind = getattr(e, "kind", None)           # scheduler_service.PushError.kind：permanent 多半是用户关了“允许主动发送消息”
                reason = f"{type(e).__name__}/{kind}" if kind else type(e).__name__
                print(f"⚠️ [progress] 进度推送失败（非致命，本轮不再尝试）: {reason}（会话 {self.session_id[:8]}）")
            finally:
                self._inflight = None

    # ── 收尾 ──────────────────────────────────────────────

    async def aclose(self, *, cancel: bool = False) -> None:
        """撤销没发的；在途的那条：cancel=True（/stop、超时、异常）立即取消且不等；否则最多等 drain_timeout 让它先到，
        保证进度不会晚于紧接着发出的最终回复。永不抛异常（调用方自己被取消时除外，此时在途那条也会被取消）。"""
        self._closed = True
        self._pending = None
        inflight = self._inflight
        for t in list(self._tasks):
            if t is not inflight and not t.done():
                t.cancel()
        if inflight is None or inflight.done():
            return
        if cancel:
            inflight.cancel()
            return
        try:
            done, _ = await asyncio.wait({inflight}, timeout=self.drain_timeout)
        except BaseException:                            # drain 期间调用方被 /stop 取消：别留下孤儿推送
            inflight.cancel()
            raise
        if not done:
            inflight.cancel()


# ── contextvars ───────────────────────────────────────────

_sink: contextvars.ContextVar[Optional[ProgressSink]] = contextvars.ContextVar("progress_sink", default=None)
_channel: contextvars.ContextVar[Optional[ProgressChannel]] = contextvars.ContextVar("progress_channel", default=None)


def bind_sink(sink: ProgressSink) -> contextvars.Token:
    """接入层（QQ 插件 / CLI）在调用 process_message 前绑定；返回的 token 交给 reset_sink。"""
    return _sink.set(sink)


def reset_sink(token: contextvars.Token) -> None:
    try:
        _sink.reset(token)
    except (ValueError, RuntimeError):                   # 不在创建 token 的上下文里：退而求其次，只把当前上下文清空
        _sink.set(None)


def current_sink() -> Optional[ProgressSink]:
    return _sink.get()


def begin(session_id: str = "") -> tuple[Optional[ProgressChannel], Optional[contextvars.Token]]:
    """wake 在开始处理事件前调用。没有绑定 sink（desktop、CLI 没开、定时任务、单元测试）时返回 (None, None)。
    阈值取调用当时的 config 值。必须在同一个 task 里与 end() 配对。"""
    sink = _sink.get()
    if sink is None:
        return None, None
    channel = ProgressChannel(
        sink,
        delay=float(config.PROGRESS_DELAY_SECONDS),
        min_interval=float(config.PROGRESS_MIN_INTERVAL_SECONDS),
        max_per_turn=config.PROGRESS_MAX_PER_TURN,
        max_chars=config.PROGRESS_MAX_CHARS,
        session_id=session_id,
    )
    return channel, _channel.set(channel)


def end(token: Optional[contextvars.Token]) -> None:
    if token is None:
        return
    try:
        _channel.reset(token)
    except (ValueError, RuntimeError):
        _channel.set(None)


def current() -> Optional[ProgressChannel]:
    return _channel.get()


# ── 中间件 ────────────────────────────────────────────────

def _last_ai(response: Any) -> Optional[AIMessage]:
    """awrap_model_call 的返回值可能是 ModelResponse / ExtendedModelResponse / 直接一条 AIMessage。"""
    if isinstance(response, AIMessage):
        return response
    inner = getattr(response, "model_response", response)       # ExtendedModelResponse 包了一层
    for m in reversed(getattr(inner, "result", None) or []):
        if isinstance(m, AIMessage):
            return m
    return None


def _observe(channel: ProgressChannel, response: Any) -> None:
    ai = _last_ai(response)
    if ai is None:
        return
    calls = list(getattr(ai, "tool_calls", None) or [])
    if not calls:                                         # 最终回答：这一轮要收尾了，扣着的进度没必要再发
        channel.cancel_pending()
        return
    task_calls = [tc for tc in calls if tc.get("name") == TRIGGER_TOOL]
    if not task_calls:                                    # 只调了本地快工具（时间、回溯……）：既不排期，也不改变委派状态
        return
    text, source = sanitize(extract_text(ai.content), channel.max_chars), "model"
    if text is None and config.PROGRESS_FALLBACK_ENABLED:
        text, source = fallback_text(task_calls), "fallback"
    if text:
        channel.offer(text, source=source)
    else:                                                 # 没有新文案：待发槽里的旧文案描述的是上一次委派，不能拿来冒充这一次
        channel.cancel_pending()
    channel.set_delegating(True)


class ProgressMiddleware(AgentMiddleware):
    """cloud 主图的进度中间件。只实现异步的 awrap_model_call（本项目只用 ainvoke）；永远原样返回模型的响应，不改图状态。
    没有 ProgressChannel（desktop / 没绑定 sink / 定时任务 / 没开开关的轮）时什么都不做。"""

    async def awrap_model_call(self, request, handler):
        channel = current()
        if channel is None:
            return await handler(request)
        channel.set_delegating(False)                     # 主管开始（继续）思考 / 写回答：此时不发进度
        response = await handler(request)
        try:
            _observe(channel, response)
        except Exception as e:                            # 进度永远不能影响图
            print(f"⚠️ [progress] 解析模型响应失败（非致命）: {type(e).__name__}")
        return response


def build_progress_middleware() -> ProgressMiddleware:
    return ProgressMiddleware()
