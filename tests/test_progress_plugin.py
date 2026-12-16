"""QQ 插件对进度通道的接线（plugins/chat.py::handle_chat / _progress_push）。共享道：不启动 NoneBot，加载方式同 smoke_multiuser。

只测接线：cloud 且开关为真时，process_message 期间 contextvars 里有一个以该用户 openid 调 _qq_push 的 sink，返回后已解绑；
desktop / 开关关闭时不绑定。通道本身的语义见 test_progress_runtime.py，与 chat_service 的接线见 test_progress_chat.py。
另外核对日志上下文的接线：handle_chat 为每条入站消息绑定 uid 与新的 turn，回复发送与失败兜底都在这个 scope 里。
"""

import importlib.util
from pathlib import Path

import pytest
from nonebot.adapters.qq.event import C2CMessageCreateEvent
from nonebot.adapters.qq.message import Message, MessageSegment
from nonebot.adapters.qq.models import FriendAuthor
from nonebot.exception import FinishedException

from app import config
from app.runtime import progress
from app.services.chat_service import ChatReply
from app.utils import logctx

ROOT = Path(__file__).resolve().parent.parent
OPENID = "MEMBERAAA0001"


def _load_chat_plugin():
    """不启动 NoneBot：把 on_message / get_driver 换成桩后，按文件路径加载 plugins/chat.py，拿到真实的 handle_chat。"""
    import nonebot

    class _Driver:
        def on_startup(self, func):
            return func

        def on_shutdown(self, func):
            return func

    class _MatcherFactory:
        def handle(self):
            return lambda func: func

    orig = (nonebot.on_message, nonebot.get_driver)
    nonebot.on_message = lambda *a, **k: _MatcherFactory()
    nonebot.get_driver = lambda: _Driver()
    try:
        spec = importlib.util.spec_from_file_location("chat_plugin_progress_under_test", ROOT / "plugins" / "chat.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        nonebot.on_message, nonebot.get_driver = orig
    return mod


class FakeMatcher:
    def __init__(self):
        self.sent = []

    async def finish(self, message=None):
        self.sent.append(message)
        raise FinishedException()


def c2c_event(openid, text="帮我查X"):
    sub = type(
        "C2CMessageCreateEvent",
        (C2CMessageCreateEvent,),
        {"get_message": lambda self: Message([MessageSegment.text(text)])},
    )
    return sub.model_construct(author=FriendAuthor.model_construct(id="x", user_openid=openid))


async def _drive(monkeypatch, *, cloud: bool, enabled: bool):
    mod = _load_chat_plugin()
    seen = {}
    pushed = []

    async def fake_process(text, image_url=None, *, identity, **kw):
        sink = progress.current_sink()
        seen["sink"] = sink
        if sink is not None:
            await sink("我先查一下资料，稍等。")
        return ChatReply("最终回答。", [])

    async def fake_push(openid, text):
        pushed.append((openid, text))

    monkeypatch.setattr(mod.chat_service, "process_message", fake_process)
    monkeypatch.setattr(mod.chat_service, "is_initialized", lambda: True)
    monkeypatch.setattr(mod, "_qq_push", fake_push)
    monkeypatch.setattr(config, "DEPLOY_MODE", "cloud" if cloud else "desktop")
    monkeypatch.setattr(config, "PROGRESS_ENABLED", enabled)
    matcher = FakeMatcher()
    with pytest.raises(FinishedException):
        await mod.handle_chat(matcher, c2c_event(OPENID))
    return seen, pushed, matcher


async def test_cloud_binds_a_sink_that_pushes_to_the_users_openid(monkeypatch):
    seen, pushed, matcher = await _drive(monkeypatch, cloud=True, enabled=True)
    assert seen["sink"] is not None
    assert pushed == [(OPENID, "我先查一下资料，稍等。")]
    assert "最终回答。" in str(matcher.sent[0])
    assert progress.current_sink() is None  # process_message 一返回就解绑，不会漏给后面的消息


@pytest.mark.parametrize("cloud, enabled", [(False, True), (True, False)])
async def test_no_sink_when_desktop_or_switched_off(monkeypatch, cloud, enabled):
    seen, pushed, matcher = await _drive(monkeypatch, cloud=cloud, enabled=enabled)
    assert seen["sink"] is None and pushed == []
    assert "最终回答。" in str(matcher.sent[0])


async def test_progress_push_failure_surfaces_only_to_the_channel(monkeypatch):
    """_progress_push 本身不吞异常（由 ProgressChannel 统一吞并熔断）；插件里不应再包一层，避免吞掉 CancelledError 之外的诊断信息。"""
    mod = _load_chat_plugin()

    class Boom(Exception):
        kind = "permanent"

    async def bad_push(openid, text):
        raise Boom("no permission")

    monkeypatch.setattr(mod, "_qq_push", bad_push)
    with pytest.raises(Boom):
        await mod._progress_push(OPENID, "我先查一下资料，稍等。")


class ScopedMatcher(FakeMatcher):
    """finish 被调用时记下当时的日志字段：回复发送与失败兜底都应当还在 handle_chat 的 log_scope 里。"""

    def __init__(self):
        super().__init__()
        self.fields_at_finish = None

    async def finish(self, message=None):
        self.fields_at_finish = logctx.current_fields()
        await super().finish(message)


async def _handle(monkeypatch, mod, process):
    seen: dict = {}

    async def wrapped(text, image_url=None, *, identity, **kw):
        seen["fields"] = logctx.current_fields()
        return await process(identity)

    monkeypatch.setattr(mod.chat_service, "process_message", wrapped)
    matcher = ScopedMatcher()
    with pytest.raises(FinishedException):
        await mod.handle_chat(matcher, c2c_event(OPENID))
    return seen["fields"], matcher


async def test_handle_chat_binds_user_and_a_fresh_turn_per_message(monkeypatch):
    mod = _load_chat_plugin()
    monkeypatch.setattr(mod.chat_service, "is_initialized", lambda: True)

    async def ok(identity):
        return ChatReply("最终回答。", [])

    first, matcher = await _handle(monkeypatch, mod, ok)
    second, _ = await _handle(monkeypatch, mod, ok)
    assert first.user_id == OPENID and second.user_id == OPENID
    assert first.session_id is None  # sid 在 process_message 里的 _process_unblocked 才绑定
    assert len(first.turn) == 6 and len(second.turn) == 6 and first.turn != second.turn
    assert matcher.fields_at_finish == first  # 回复发送在同一个 scope 里
    assert logctx.current_fields() == (None, None, None)


async def test_handle_chat_failure_fallback_runs_inside_the_scope(monkeypatch):
    mod = _load_chat_plugin()
    monkeypatch.setattr(mod.chat_service, "is_initialized", lambda: True)

    async def boom(identity):
        raise RuntimeError("boom")

    fields, matcher = await _handle(monkeypatch, mod, boom)
    assert "出了点问题" in str(matcher.sent[0])
    assert matcher.fields_at_finish == fields and fields.user_id == OPENID and fields.turn is not None
    assert logctx.current_fields() == (None, None, None)
