"""运行中插话（steering）：把用户在上一条还没回复时发来的补充并入正在跑的那一轮 (所在层: L1)

语义等同 Claude Code 默认的“排队”：在当前步骤边界并入，不打断在跑的工具；轮次结束前才到的按顺序继续处理。
只在 cloud 形态且 config.STEERING_ENABLED 时由 chat_service 启用（两个条件都在调用时现读，不缓存）。

三个机制里，这个模块只负责前两个共用的“拉取”这一步：
- before_model 中间件（SteeringMiddleware）：工具 / 子专家执行期间到达的补充，在主管下一次调模型前并入；
- 发前复查：chat_service 在 agent.ainvoke 返回后调用 pull_pending，有补充就撤掉草稿、带补充补跑。
会话存储与“文件清单注入”都由 chat_service 在 begin() 时作为参数注入（鸭子类型）：runtime 与 infra 是同层平级包，互相不得 import。

并入模型的消息只能是 HumanMessage(name="user")，绝不能是 SystemMessage：历史里出现 SystemMessage 会让 Gemini 的前缀缓存失效
（见 app/memory/injector.py 的“前缀静态原则”）。

带图的补充：事件 payload 只有 {"text", "has_image", "image_count"}，图片在 runtime/image_stash 里按 (会话, 事件 seq) 绑定。
并入时消息正文是占位 + 原话（占位措辞与 injector 共用 image_stash.placeholder_text），引用 id 放在 additional_kwargs["image_refs"]；
真正的图片由主管图里的 VisionHydrationMiddleware 在发给模型的瞬间还原，所以并入的补充与第一条消息一样“占位 + 真图片”。
取不到暂存时（已被 /reset 清掉等）正文追加“图片已失效”。
"""

import contextvars
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import HumanMessage

from app.runtime import image_stash

# 整轮剩余时间不足这个数（秒）就不再补跑：补跑与首跑共用 AGENT_TURN_TIMEOUT_SECONDS，不放大总超时
MIN_FOLLOWUP_BUDGET_SECONDS = 10

_FOLLOWUP_NOTICE = (
    "<user_followup>\n"
    "这是用户在你处理上一条消息的过程中又发来的补充，此前还没有发出最终回复（至多发过简短的进度提示）。"
    "请把它和前面的请求合并考虑（方向有变化以补充为准），最终只给出一条完整的回复；"
    "回复里不要提“补充”“草稿”或处理过程。用户的原话在本块之后。\n"
    "</user_followup>"
)


@dataclass
class SteerSession:
    """一轮对话的插话状态。放在 ContextVar 里，所以每个用户（每个 wake）各有一份，互不串。"""
    session_id: str
    store: Any                                   # 只用 get_pending_events(session_id)
    consumed_seq: int = 0                        # 本轮已送入模型的最大 user_message seq
    # L5 注入：async (messages, event) -> messages，给并入的消息补上它前面上传的文件清单；不得抛异常
    enrich: Callable[[list, Any], Awaitable[list]] | None = None
    injected_texts: list[str] = field(default_factory=list)      # 被并入消息的原话（不含带图的），供记忆提取


_current: contextvars.ContextVar[SteerSession | None] = contextvars.ContextVar("steer_session", default=None)


def begin(
    session_id: str,
    store: Any,
    *,
    initial_seq: int = 0,
    enrich: Callable[[list, Any], Awaitable[list]] | None = None,
) -> tuple[SteerSession, contextvars.Token]:
    """wake 在开始处理事件前调用；返回的 token 交给 end()。必须在同一个 task 里配对调用。"""
    steer = SteerSession(session_id=session_id, store=store, consumed_seq=initial_seq, enrich=enrich)
    return steer, _current.set(steer)


def end(token: contextvars.Token) -> None:
    try:
        _current.reset(token)
    except (ValueError, RuntimeError):           # 不在创建 token 的上下文里：退而求其次，只把当前上下文清空
        _current.set(None)


def current() -> SteerSession | None:
    """没有调用过 begin() 的上下文（desktop、定时任务、单元测试）里是 None。"""
    return _current.get()


def _wrap(text: str) -> str:
    return f"{_FOLLOWUP_NOTICE}\n{text}"


async def pull_pending(steer: SteerSession | None = None) -> list[HumanMessage]:
    """取出 seq 大于 consumed_seq 的待处理 user_message，包成 HumanMessage 返回（中间件与发前复查共用）。

    必须“先 await 后推进游标”：enrich 期间被取消 / 超时，补充仍是未消费状态，能由它自己接管，不会被悄悄吞掉。
    所以游标与 injected_texts 在所有 await 做完之后、return 之前同步推进。
    """
    if steer is None:
        steer = current()
    if steer is None:
        return []
    events = [
        e for e in steer.store.get_pending_events(steer.session_id)
        if e.type == "user_message" and e.seq > steer.consumed_seq
    ]
    if not events:
        return []

    messages: list[HumanMessage] = []
    for ev in events:
        payload = ev.payload if isinstance(ev.payload, dict) else {}
        body = str(payload.get("text") or "")
        extra: dict = {}
        if payload.get("has_image"):
            refs = image_stash.refs_for_event(steer.session_id, ev.seq)
            if refs:
                body = image_stash.placeholder_text(len(refs), body)
                extra = {"additional_kwargs": {"image_refs": list(refs)}}
            else:                                # 暂存里已经没有这些图（已过期 / 被清掉）：别让模型对着空消息瞎答
                body = f"{body}\n{image_stash.GONE_NOTE}" if body else image_stash.GONE_NOTE
        msg = HumanMessage(content=_wrap(body), name="user", **extra)
        if steer.enrich is not None:
            try:
                enriched = await steer.enrich([msg], ev)
                if enriched and isinstance(enriched[-1], HumanMessage):
                    msg = enriched[-1]
            except Exception as e:               # CancelledError 是 BaseException，不会被吞：/stop 照常生效
                print(f"⚠️ [steering] 补全并入消息失败，用原消息（非致命）: {type(e).__name__}")
        messages.append(msg)

    steer.consumed_seq = max(steer.consumed_seq, max(e.seq for e in events))
    for ev in events:
        payload = ev.payload if isinstance(ev.payload, dict) else {}
        if payload.get("has_image"):
            continue
        original = str(payload.get("text", "")).strip()
        if original:
            steer.injected_texts.append(original)
    print(f"💬 [steering] 并入 {len(messages)} 条补充（会话 {steer.session_id[:8]}，seq {steer.consumed_seq}）")
    return messages


class SteeringMiddleware(AgentMiddleware):
    """主管每次调模型前，把这期间到达的补充并入。只实现异步钩子：本项目只用 ainvoke。
    没有 SteerSession（desktop / 定时任务 / 没开 steering 的轮）时什么都不做。"""

    async def abefore_model(self, state, runtime):
        steer = current()
        if steer is None:
            return None
        msgs = await pull_pending(steer)
        return {"messages": msgs} if msgs else None


def build_steering_middleware() -> SteeringMiddleware:
    return SteeringMiddleware()
