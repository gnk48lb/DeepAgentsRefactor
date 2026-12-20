"""网页渠道格式覆盖块（_attach_channel_context）原生 pytest 单测（共享道）。"""

import asyncio
import time
from types import SimpleNamespace
from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from app import config
from app.infra import session_store
from app.infra.session_store import SessionStore
from app.memory import extractor, injector
from app.runtime import image_stash
from app.services import chat_round, chat_scheduled, chat_service, chat_state
from app.utils.identity import OWNER_USER_ID

_SAMPLE_IMAGE_DATA_URI = (
    "data:image/png;base64,"
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
)


class _FakeAgent:
    """记录每次 ainvoke 输入消息并给出一条最终 AIMessage 的最小假图。"""

    def __init__(self, reply_text: str = "好的，已收到。") -> None:
        self.reply_text = reply_text
        self.invoked_messages: list[list[Any]] = []

    async def aget_state(self, cfg: dict[str, Any]) -> Any:
        return SimpleNamespace(
            values={"messages": [AIMessage(content=self.reply_text)]},
            tasks=(),
            next=(),
        )

    async def ainvoke(self, payload: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
        msgs = list(payload.get("messages", []))
        self.invoked_messages.append(msgs)
        return {"messages": [AIMessage(content=self.reply_text)]}


@pytest.fixture
def round_env(tmp_path, monkeypatch):
    store = SessionStore(str(tmp_path / "sessions.db"))
    session_store.set_store(store)
    monkeypatch.setattr(config, "DEPLOY_MODE", "cloud")
    monkeypatch.setattr(config, "STEERING_ENABLED", False)
    monkeypatch.setattr(config, "PROGRESS_ENABLED", False)
    monkeypatch.setattr(config, "QQ_FILE_ENABLED", False)
    monkeypatch.setattr(config, "SCHEDULER_ENABLED", False)
    monkeypatch.setattr(config, "CHECKPOINT_PRUNE_NESTED", False)

    saved_agents = dict(chat_state._agents)
    saved_cp = chat_state._checkpointer
    saved_tasks = set(chat_state._background_tasks)
    chat_state._agents.clear()
    chat_state._checkpointer = None
    chat_state._background_tasks.clear()

    mem_calls: list[tuple[str, str]] = []

    async def _fake_extract(text: str, *, user_id: str) -> None:
        mem_calls.append((user_id, text))

    monkeypatch.setattr(extractor, "extract_and_store_memory", _fake_extract)

    try:
        yield store, mem_calls
    finally:
        # 回收本用例调度的记忆提取任务，避免跨用例残留
        new_tasks = list(chat_state._background_tasks)
        chat_state._background_tasks.clear()
        chat_state._background_tasks.update(saved_tasks)
        for task in new_tasks:
            task.cancel()
        chat_state._agents.clear()
        chat_state._agents.update(saved_agents)
        chat_state._checkpointer = saved_cp
        image_stash.reset_runtime_state()
        session_store.set_store(None)
        store.close()


async def _drain_background_tasks() -> None:
    pending = list(chat_state._background_tasks)
    if pending:
        await asyncio.gather(*pending, return_exceptions=True)


def test_attach_channel_context_web_str_and_list():
    plain_msg = HumanMessage(content="请用表格比较两份报告")
    plain_in = [plain_msg]
    token = chat_state._turn_source.set("web")
    try:
        out = chat_round._attach_channel_context(plain_in)
    finally:
        chat_state._turn_source.reset(token)

    assert out is not plain_in
    assert plain_in[0].content == "请用表格比较两份报告"
    assert isinstance(out[-1].content, str)
    assert out[-1].content == f"{chat_round._WEB_CHANNEL_CONTEXT}\n\n请用表格比较两份报告"
    for phrase in (
        "<channel_context>",
        "</channel_context>",
        "网页端",
        "Markdown",
        "加粗",
        "标题",
        "列表",
        "表格",
        "代码围栏",
        "完整网址",
        "带后缀的完整名字",
        "专家汇报里的 Markdown 无需去掉",
        "不要自己生成图片链接",
        "Base64",
        "Markdown 图片语法",
        "系统自动发送",
        "仅针对本轮网页输出",
        "覆盖上文系统提示中关于纯文本、网址与文件名的格式限制",
    ):
        assert phrase in out[-1].content

    parts = [
        {"type": "text", "text": "看看这张图"},
        {"type": "image_url", "image_url": {"url": _SAMPLE_IMAGE_DATA_URI}},
    ]
    multi_msg = HumanMessage(content=parts)
    multi_in = [multi_msg]
    token = chat_state._turn_source.set("web")
    try:
        out_multi = chat_round._attach_channel_context(multi_in)
    finally:
        chat_state._turn_source.reset(token)

    assert isinstance(out_multi[-1].content, list)
    assert out_multi[-1].content[0] == {"type": "text", "text": chat_round._WEB_CHANNEL_CONTEXT}
    assert out_multi[-1].content[1:] == parts
    assert multi_in[0].content == parts


@pytest.mark.parametrize("source", ["chat", "scheduled"])
def test_attach_channel_context_noop_for_non_web_sources(source: str):
    msgs = [HumanMessage(content="普通消息")]
    token = chat_state._turn_source.set(source)
    try:
        out = chat_round._attach_channel_context(msgs)
    finally:
        chat_state._turn_source.reset(token)

    assert out is msgs
    assert "<channel_context>" not in out[-1].content


async def test_web_plain_round_attaches_context_without_polluting_event_or_memory(round_env, monkeypatch):
    store, mem_calls = round_env
    fake_agent = _FakeAgent()
    chat_state._agents["owner"] = fake_agent
    sid = store.get_active_session_id(user_id=OWNER_USER_ID)
    raw_text = "我喜欢用 Markdown 表格看结果"

    monkeypatch.setattr(
        injector,
        "build_initial_messages",
        lambda q, **kw: [HumanMessage(content=q, name="user")],
    )

    token = chat_service.bind_turn_source("web")
    try:
        reply = await chat_round._run_turn(OWNER_USER_ID, sid, raw_text, None, time.perf_counter(), raw_id="web")
        await _drain_background_tasks()
    finally:
        chat_service.reset_turn_source(token)

    assert reply is not None and reply.persisted is True
    last_msg = fake_agent.invoked_messages[-1][-1]
    assert isinstance(last_msg.content, str)
    assert last_msg.content.startswith(chat_round._WEB_CHANNEL_CONTEXT + "\n\n")
    assert last_msg.content.endswith(raw_text)

    user_events = store.get_last_events(sid, limit=10, types=("user_message",))
    assert len(user_events) == 1
    assert user_events[0].payload["text"] == raw_text
    assert "<channel_context>" not in user_events[0].payload["text"]
    assert mem_calls == [(OWNER_USER_ID, raw_text)]
    assert "<channel_context>" not in mem_calls[0][1]


async def test_web_image_round_list_content_attaches_context_cleanly(round_env, monkeypatch):
    store, mem_calls = round_env
    fake_agent = _FakeAgent()
    chat_state._agents["owner"] = fake_agent
    sid = store.get_active_session_id(user_id=OWNER_USER_ID)
    raw_text = "分析这张截图"
    expected_blocks = [
        {"type": "text", "text": raw_text},
        {"type": "image_url", "image_url": {"url": _SAMPLE_IMAGE_DATA_URI}},
    ]

    async def _fake_load_images(sources):
        return [_SAMPLE_IMAGE_DATA_URI]

    monkeypatch.setattr(chat_round.image_intake, "load_images", _fake_load_images)
    monkeypatch.setattr(
        injector,
        "build_initial_messages",
        lambda q, **kw: [HumanMessage(content=list(expected_blocks), name="user")],
    )

    token = chat_service.bind_turn_source("web")
    try:
        reply = await chat_round._run_turn(
            OWNER_USER_ID, sid, raw_text, [_SAMPLE_IMAGE_DATA_URI], time.perf_counter(), raw_id="web"
        )
        await _drain_background_tasks()
    finally:
        chat_service.reset_turn_source(token)

    assert reply is not None and reply.persisted is True
    last_msg = fake_agent.invoked_messages[-1][-1]
    assert isinstance(last_msg.content, list)
    assert last_msg.content[0] == {"type": "text", "text": chat_round._WEB_CHANNEL_CONTEXT}
    assert last_msg.content[1:] == expected_blocks

    user_events = store.get_last_events(sid, limit=10, types=("user_message",))
    assert len(user_events) == 1
    assert user_events[0].payload["text"] == raw_text
    assert "<channel_context>" not in user_events[0].payload["text"]
    assert mem_calls == []


async def test_qq_and_scheduled_rounds_do_not_attach_channel_context(round_env, monkeypatch):
    store, _ = round_env
    fake_qq_agent = _FakeAgent()
    fake_sched_agent = _FakeAgent()
    chat_state._agents["owner"] = fake_qq_agent
    sid = store.get_active_session_id(user_id=OWNER_USER_ID)
    raw_text = "今天天气怎么样"

    monkeypatch.setattr(
        injector,
        "build_initial_messages",
        lambda q, **kw: [HumanMessage(content=q, name="user")],
    )

    assert chat_state._turn_source.get() == "chat"
    await chat_round._run_turn(OWNER_USER_ID, sid, raw_text, None, time.perf_counter(), raw_id="qq_oid")
    await _drain_background_tasks()

    qq_last = fake_qq_agent.invoked_messages[-1][-1]
    assert qq_last.content == raw_text
    assert "<channel_context>" not in qq_last.content

    sched_token = chat_state._turn_source.set("scheduled")
    try:
        sched_result = await chat_scheduled._scheduled_body(
            fake_sched_agent, OWNER_USER_ID, "qq_oid", "sched-test-1", "<scheduled_task>提醒喝水</scheduled_task>"
        )
    finally:
        chat_state._turn_source.reset(sched_token)

    assert sched_result.ok is True
    sched_last = fake_sched_agent.invoked_messages[-1][-1]
    assert "<channel_context>" not in sched_last.content
