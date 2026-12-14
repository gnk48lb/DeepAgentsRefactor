"""用户图片的进程内暂存，以及发往模型前的“水合” (所在层: L1)

用户发来的图片只存在于这个模块的进程内存里：不写 sessions.db、不进 checkpoints.db、不落盘。
图状态（checkpoint）里只有纯文字的占位消息，外加 additional_kwargs={"image_refs": [引用 id, ...]}；
真正的图片字节只在 VisionHydrationMiddleware 发请求给模型的那一瞬间，才按引用 id 取回并临时展开成多模态 content。

不变量：
- 图片字节只存在于本模块的进程内存。repr / 日志 / stats() 绝不输出内容。
- 引用 id 永远不进事件 payload：session_store 会把 payload 里所有字符串叶子拼成 search_text 做 LIKE 检索，
  32 位十六进制的 id 会让“12”“a1”“2026”这类短关键词误命中。绑定关系只在这里的内存里存（bind_event）。
- bind_event 必须在 emit_event 之后、下一个 await 之前同步调用：在途那一轮的 steering 中间件随时可能来拉这个事件。
- 水合从不改动图状态里的消息对象：复制消息、用 request.override(messages=...) 临时替换。

窗口规则（见 hydrate_messages）：只还原最近几条带图的 HumanMessage，其余保留文字占位并注明“当前不可见”，
免得模型凭占位编造图片内容。模型对图片返回 400 / 413 / 422 时，把这次发出去的图片踢出暂存，否则滑动 TTL
会让坏图一直留在窗口里，之后每一轮（包括纯文字追问）都被拒一次。
"""

import threading
import time
import uuid
from collections import OrderedDict
from collections.abc import Awaitable, Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

from langchain.agents.middleware import AgentMiddleware, ModelRequest, ModelResponse
from langchain_core.messages import HumanMessage

from app import config
from app.utils.context import get_request_context

# 发给模型的历史消息里，取不回图片时追加的说明
UNAVAILABLE_NOTE = "[该图片当前不可见（已过期或超出保留范围）]"
# 事件已入队但暂存里已经没有图（例如入队后被 /reset 清掉）时，追加在正文后面的说明
GONE_NOTE = "[用户发送的图片已失效，当前看不到]"

_REJECT_CODES = frozenset({400, 413, 422})


@dataclass
class _Item:
    user_id: str
    session_id: str
    data_uri: str = field(repr=False)
    expires_at: float = 0.0


_lock = threading.Lock()
_items: "OrderedDict[str, _Item]" = OrderedDict()          # 引用 id -> 图片；顺序 = 最近使用（尾部最新）
_events: dict[tuple[str, int], tuple[str, ...]] = {}        # (会话, 事件 seq) -> 引用 id 们


def _now() -> float:
    """测试注入点（单调时钟）。"""
    return time.monotonic()


def placeholder_text(count: int, user_text: str = "") -> str:
    """进入图状态的纯文字占位。injector 与 steering 共用它，防止措辞漂移（steering 是 L1，不能 import 属于 L2 的 injector）。
    占位里不得有引导模型猜用户意图的词。"""
    if (user_text or "").strip():
        return f"[附 {count} 张图片]\n{user_text}"
    return f"[用户发送了 {count} 张图片]"


# ══════════════════════════════════════════════════════════════════════════════
# 暂存
# ══════════════════════════════════════════════════════════════════════════════

def _purge_locked(now: float) -> None:
    for ref in [r for r, it in _items.items() if it.expires_at <= now]:
        del _items[ref]


def _prune_events_locked() -> None:
    """事件绑定只在对应的图片还有一张活着时才保留：它的条数因此不会超过暂存的条数。"""
    for key in [k for k, refs in _events.items() if not any(r in _items for r in refs)]:
        del _events[key]


def put(user_id: str, session_id: str, data_uris: Sequence[str]) -> tuple[str, ...]:
    """存入一批 data URI，返回不透明的引用 id（uuid4 hex，与图片内容无关）。超出 VISION_STASH_MAX_ITEMS 时淘汰最久没用的。"""
    refs: list[str] = []
    with _lock:
        now = _now()
        _purge_locked(now)
        expires_at = now + config.VISION_STASH_TTL_SECONDS
        for uri in data_uris:
            ref = uuid.uuid4().hex
            _items[ref] = _Item(user_id=user_id, session_id=session_id, data_uri=uri, expires_at=expires_at)
            refs.append(ref)
        while len(_items) > config.VISION_STASH_MAX_ITEMS:
            _items.popitem(last=False)
        _prune_events_locked()
    return tuple(refs)


def bind_event(session_id: str, seq: int, refs: Sequence[str]) -> None:
    """把一批引用绑定到 (会话, 事件 seq)。必须在 emit_event 之后、下一个 await 之前同步调用。"""
    with _lock:
        _events[(session_id, int(seq))] = tuple(refs)


def refs_for_event(session_id: str, seq: int) -> tuple[str, ...]:
    """事件绑定的引用 id；没绑过、或已被 /reset、/archive 清掉时是空元组。"""
    with _lock:
        return _events.get((session_id, int(seq)), ())


def resolve(ref: str, *, user_id: str | None = None, session_id: str | None = None) -> str | None:
    """取回 data URI；过期、被淘汰、或不属于给定用户 / 会话时返回 None。命中即续期（空闲滑动 TTL）并移到 LRU 尾部。"""
    with _lock:
        item = _items.get(ref)
        if item is None:
            return None
        now = _now()
        if item.expires_at <= now:
            del _items[ref]
            return None
        if (user_id is not None and item.user_id != user_id) or (session_id is not None and item.session_id != session_id):
            return None
        item.expires_at = now + config.VISION_STASH_TTL_SECONDS
        _items.move_to_end(ref)
        return item.data_uri


def evict(refs: Iterable[str]) -> None:
    with _lock:
        for ref in refs:
            _items.pop(ref, None)


def clear_session(session_id: str) -> None:
    """/reset 与归档用：该会话的图片和事件绑定一并清掉。"""
    with _lock:
        for ref in [r for r, it in _items.items() if it.session_id == session_id]:
            del _items[ref]
        for key in [k for k in _events if k[0] == session_id]:
            del _events[key]


def reset_runtime_state() -> None:
    """shutdown 与测试共用：清空全部暂存。"""
    with _lock:
        _items.clear()
        _events.clear()


def stats() -> dict[str, int]:
    """只返回条数，绝不返回内容。"""
    with _lock:
        return {"items": len(_items), "events": len(_events)}


# ══════════════════════════════════════════════════════════════════════════════
# 模型拒图
# ══════════════════════════════════════════════════════════════════════════════

def is_image_rejection(exc: BaseException) -> bool:
    """异常自身或 __cause__ 的 status_code / code 属于 400 / 413 / 422。只看状态码，不依赖具体 SDK 的异常类。"""
    for e in (exc, getattr(exc, "__cause__", None)):
        if e is None:
            continue
        for attr in ("status_code", "code"):
            value = getattr(e, attr, None)
            if isinstance(value, int) and not isinstance(value, bool) and value in _REJECT_CODES:
                return True
    return False


# ══════════════════════════════════════════════════════════════════════════════
# 水合
# ══════════════════════════════════════════════════════════════════════════════

def _refs_of(msg: Any) -> tuple[str, ...]:
    if not isinstance(msg, HumanMessage):
        return ()
    raw = (msg.additional_kwargs or {}).get("image_refs")
    if not isinstance(raw, (list, tuple)):
        return ()
    return tuple(r for r in raw if isinstance(r, str) and r)


def _with_note(content: Any) -> Any:
    """在原 content 末尾追加“图片当前不可见”：字符串追加到末尾，list 追加一个 text 块。"""
    if isinstance(content, list):
        return [*content, {"type": "text", "text": UNAVAILABLE_NOTE}]
    text = content if isinstance(content, str) else ("" if content is None else str(content))
    return f"{text}\n{UNAVAILABLE_NOTE}" if text else UNAVAILABLE_NOTE


def _expand(content: Any, images: list[tuple[int, str]], total: int, partial: bool) -> Any:
    """展开成 [图片块..., 文字块]：先图后文。多张时每张图前加一个 [图N] 文字块；content 已是 list 时图片块放最前、原有块顺序不变。
    图片块必须是 OpenAI 风格的 image_url：cli_logger 的脱敏只认它，换成 LangChain 标准 image 块会把 base64 打到终端。"""
    base = _with_note(content) if partial else content
    blocks: list[dict] = []
    for index, uri in images:
        if total >= 2:
            blocks.append({"type": "text", "text": f"[图{index}]"})
        blocks.append({"type": "image_url", "image_url": {"url": uri}})
    if isinstance(base, list):
        return [*blocks, *base]
    if base:
        blocks.append({"type": "text", "text": base if isinstance(base, str) else str(base)})
    return blocks


def hydrate_messages(
    messages: Sequence[Any],
    *,
    user_id: str | None = None,
    session_id: str | None = None,
    recent: int | None = None,
    max_images: int | None = None,
    sent_refs: set | None = None,
) -> list:
    """纯函数：返回新列表，未改动的消息保持同一个对象；带图的 HumanMessage 用 model_copy 复制，绝不原地改。

    窗口：从后往前，最近 recent 条“至少有一张还能取回”的带图消息，图片总数 ≤ max_images（新的优先）；窗口外的消息不会去取图，
    也就不会为它们续期。取不回的（过期 / 被淘汰 / 窗口之外 / 不属于当前用户或会话）保留文字占位并追加 UNAVAILABLE_NOTE。
    sent_refs 不为 None 时，把这次真的放进请求的引用 id 记在里面（模型拒图时据此踢出暂存）。
    """
    recent = config.VISION_HYDRATE_RECENT_MESSAGES if recent is None else recent
    budget = config.VISION_HYDRATE_MAX_IMAGES if max_images is None else max_images
    out = list(messages)
    shown = 0
    for i in range(len(out) - 1, -1, -1):
        msg = out[i]
        refs = _refs_of(msg)
        if not refs:
            continue
        got: list[tuple[int, str, str]] = []                     # (原序号, data URI, 引用 id)
        if shown < recent and budget > 0:
            for n, ref in enumerate(refs, 1):
                if len(got) >= budget:
                    break
                uri = resolve(ref, user_id=user_id, session_id=session_id)
                if uri is not None:
                    got.append((n, uri, ref))
        if got:
            shown += 1
            budget -= len(got)
            if sent_refs is not None:
                sent_refs.update(ref for _n, _uri, ref in got)
            content = _expand(msg.content, [(n, uri) for n, uri, _ref in got], len(refs), partial=len(got) < len(refs))
        else:
            content = _with_note(msg.content)
        out[i] = msg.model_copy(update={"content": content})
    return out


# ══════════════════════════════════════════════════════════════════════════════
# 中间件
# ══════════════════════════════════════════════════════════════════════════════

def _hydrate_request(request: ModelRequest) -> tuple[ModelRequest, set]:
    ctx = get_request_context()          # 纵深防御：生产里 wake 一定会设置；有上下文时只还原属于当前用户 / 会话的图片
    sent: set = set()
    messages = hydrate_messages(
        request.messages,
        user_id=ctx.user_id if ctx is not None else None,
        session_id=ctx.session_id if ctx is not None else None,
        sent_refs=sent,
    )
    if len(messages) == len(request.messages) and all(a is b for a, b in zip(messages, request.messages, strict=True)):
        return request, sent             # 没有带图的消息：原样放行
    return request.override(messages=messages), sent


def _on_model_error(exc: BaseException, sent: set) -> None:
    """请求里带了图片、模型又返回 400 / 413 / 422：把这次发出去的图片踢出暂存，并在异常上打 vision_rejected 标记（原样抛出）。"""
    if not sent or not is_image_rejection(exc):
        return
    evict(sent)
    try:
        exc.vision_rejected = True       # type: ignore[attr-defined]
    except Exception:                    # 带 __slots__ 的异常对象：标记打不上就算了，图片已经踢掉
        pass


class VisionHydrationMiddleware(AgentMiddleware):
    """仅在发往 LLM 的瞬间，把窗口内带图的 HumanMessage 展开成多模态 content。图状态里的对象一个字节都不改。
    同时实现同步与异步钩子，共用 hydrate_messages。"""

    def wrap_model_call(
        self, request: ModelRequest, handler: Callable[[ModelRequest], ModelResponse]
    ) -> ModelResponse:
        request, sent = _hydrate_request(request)
        try:
            return handler(request)
        except Exception as e:
            _on_model_error(e, sent)
            raise

    async def awrap_model_call(
        self, request: ModelRequest, handler: Callable[[ModelRequest], Awaitable[ModelResponse]]
    ) -> ModelResponse:
        request, sent = _hydrate_request(request)
        try:
            return await handler(request)
        except Exception as e:
            _on_model_error(e, sent)
            raise


def build_vision_hydration_middleware() -> VisionHydrationMiddleware:
    return VisionHydrationMiddleware()
