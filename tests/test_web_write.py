"""网页聊天写接口、公开门面、ChatReply.persisted 与 WebHub 单测（原生 pytest，共享道）。"""

import ast
import asyncio
import inspect
import time
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI

from app import config
from app.infra import session_store, web_store
from app.infra.session_store import SessionStore
from app.infra.web_store import WebStore
from app.runtime import progress
from app.services import chat_commands, chat_round, chat_service, web_auth, web_chat, web_hub
from app.services.chat_types import ChatReply, _TurnHandle
from app.services.web_contract import (
    ActivateSessionResponse,
    BusyErrorResponse,
    CreateSessionResponse,
    NoticeEvent,
    SendMessageResponse,
    SessionChangedErrorResponse,
    StopResponse,
    TurnEndEvent,
)
from plugins import _web_app

ROOT = Path(__file__).resolve().parent.parent
OWNER_OID = "OWNEROPENID00001"
MEMBER_A_OID = "MEMBEROPENID0001"
MEMBER_B_OID = "MEMBEROPENID0002"
HOST = "bot.example.test"
HTTPS_ORIGIN = f"https://{HOST}"


@pytest.fixture
def web_env(tmp_path, monkeypatch):
    w = WebStore(str(tmp_path / "web.db"))
    s = SessionStore(str(tmp_path / "sessions.db"))
    web_store.set_web_store(w)
    session_store.set_store(s)
    web_chat.reset_runtime_state()
    monkeypatch.setattr(config, "OWNER_USER_IDS", frozenset({OWNER_OID}))
    monkeypatch.setattr(config, "DEPLOY_MODE", "cloud")
    monkeypatch.setattr(config, "WEB_ENABLED", True)
    monkeypatch.setattr(config, "WEB_COOKIE_SECURE", True)
    monkeypatch.setattr(config, "WEB_TRUST_PROXY", False)
    monkeypatch.setattr(chat_service.chat_state, "_initialized", True)
    saved_locks = dict(chat_service.chat_state._user_locks)
    saved_turns = dict(chat_service.chat_state._current_turns)
    chat_service.chat_state._user_locks.clear()
    chat_service.chat_state._current_turns.clear()
    try:
        yield w, s
    finally:
        web_chat.reset_runtime_state()
        chat_service.chat_state._user_locks.clear()
        chat_service.chat_state._user_locks.update(saved_locks)
        chat_service.chat_state._current_turns.clear()
        chat_service.chat_state._current_turns.update(saved_turns)
        web_store.set_web_store(None)
        session_store.set_store(None)
        w.close()
        s.close()


def _client(app: FastAPI, *, token: str | None = None) -> httpx.AsyncClient:
    c = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app, client=("127.0.0.1", 50000)),
        base_url=HTTPS_ORIGIN,
    )
    if token is not None:
        c.cookies.set("__Host-gnk48_web", token)
    return c


def _issue_token(raw_id: str) -> str:
    login = web_auth.redeem_login_code(web_auth.issue_login_code(raw_id))
    assert login is not None
    return login.token


def _headers(origin: str = HTTPS_ORIGIN, content_type: str = "application/json") -> dict[str, str]:
    return {"Origin": origin, "Content-Type": content_type}


def _drain_queue(sub: web_hub.Subscription) -> list[web_hub.HubEvent | None]:
    items: list[web_hub.HubEvent | None] = []
    while not sub.queue.empty():
        items.append(sub.queue.get_nowait())
    return items


async def _flush_background_tasks() -> None:
    pending = list(web_chat._background_tasks)
    if pending:
        await asyncio.gather(*pending, return_exceptions=True)


def test_no_private_imports_and_process_message_signature():
    tree = ast.parse((ROOT / "plugins" / "_web_app.py").read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("app"):
            for alias in node.names:
                assert not alias.name.startswith("_"), (node.module, alias.name)
    assert list(inspect.signature(chat_service.process_message).parameters) == [
        "text",
        "image_url",
        "identity",
        "files",
    ]


def test_is_slash_command_matches_registered_commands():
    for cmd in ("/new", "/new 标题", "/switch 1", "/stop", "/reset", "/archive abc", "/export", "/web off", "/tasks"):
        assert chat_commands.is_slash_command(cmd) is True, cmd
    for text in ("你好", "/etc/passwd", "/tmp/a.txt", "/unknown cmd", ""):
        assert chat_commands.is_slash_command(text) is False, text


async def test_write_endpoints_auth_csrf_and_not_ready_order(web_env, monkeypatch):
    _w, s = web_env
    app = _web_app.build_app()
    sess = s.create_session("会话", user_id=MEMBER_A_OID)
    token = _issue_token(MEMBER_A_OID)
    cases = (
        ("/api/sessions", {"title": "新"}),
        (f"/api/sessions/{sess.id}/activate", {}),
        ("/api/stop", {"session_id": sess.id}),
        ("/api/messages", {"session_id": sess.id, "client_msg_id": "cm-auth-1", "text": "hi"}),
    )

    monkeypatch.setattr(chat_service.chat_state, "_initialized", False)
    # 1. 未登录 + 未就绪 -> 先返回 401
    async with _client(app) as client:
        for path, body in cases:
            r = await client.post(path, json=body, headers=_headers(origin="https://evil.example"))
            assert r.status_code == 401 and r.headers.get("cache-control") == "no-store", path

    # 2. 已登录但缺/错 CSRF + 未就绪 -> 403 / 415 优先于 503
    async with _client(app, token=token) as client:
        for path, body in cases:
            r_origin = await client.post(path, json=body, headers=_headers(origin="https://evil.example"))
            assert r_origin.status_code == 403 and r_origin.headers.get("cache-control") == "no-store", path
            r_ct = await client.post(path, content="x=1", headers=_headers(content_type="text/plain"))
            assert r_ct.status_code == 415 and r_ct.headers.get("cache-control") == "no-store", path
            r_nr = await client.post(path, json=body, headers=_headers())
            assert r_nr.status_code == 503 and r_nr.json() == {"error": "not_ready"}, path
            assert r_nr.headers.get("cache-control") == "no-store"

    # 3. 被封禁 -> 403
    monkeypatch.setattr(chat_service.chat_state, "_initialized", True)
    s.touch_user(MEMBER_A_OID)
    s.set_user_blocked(MEMBER_A_OID, True)
    async with _client(app, token=token) as client:
        for path, body in cases:
            r = await client.post(path, json=body, headers=_headers())
            assert r.status_code == 403 and r.headers.get("cache-control") == "no-store", path


async def test_create_and_activate_session_locking_and_broadcast(web_env):
    _w, s = web_env
    app = _web_app.build_app()
    token_a = _issue_token(MEMBER_A_OID)
    hub = web_hub.get_hub()
    sub1 = hub.subscribe(MEMBER_A_OID, "s-old-1")
    sub2 = hub.subscribe(MEMBER_A_OID, "s-old-2")
    sub_b = hub.subscribe(MEMBER_B_OID, "s-other")
    other_sess = s.create_session("B 会话", user_id=MEMBER_B_OID)
    archived = s.create_session("已归档", user_id=MEMBER_A_OID)
    assert s.archive_session(archived.id, user_id=MEMBER_A_OID)

    async with _client(app, token=token_a) as client:
        # 1. 新建（201）+ 广播给该用户全部连接，不泄露给别人
        r1 = await client.post("/api/sessions", content="", headers=_headers())
        assert r1.status_code == 201 and r1.headers.get("cache-control") == "no-store"
        c1 = CreateSessionResponse.model_validate(r1.json())
        assert c1.active_session_id == c1.session.id and c1.session.is_active is True
        assert MEMBER_A_OID not in r1.text

        r2 = await client.post("/api/sessions", json={"title": "第二个"}, headers=_headers())
        assert r2.status_code == 201
        c2 = CreateSessionResponse.model_validate(r2.json())
        assert c2.session.title == "第二个"

        ev1 = _drain_queue(sub1)
        ev2 = _drain_queue(sub2)
        assert [e.event for e in ev1 if e] == ["active_session", "active_session"]
        assert [e.data["active_session_id"] for e in ev1 if e] == [c1.active_session_id, c2.active_session_id]
        assert len(ev2) == 2
        assert _drain_queue(sub_b) == []

        # 2. 切换（200）/ 跨用户与归档（404）
        r_act = await client.post(f"/api/sessions/{c1.active_session_id}/activate", headers=_headers())
        assert r_act.status_code == 200 and r_act.headers.get("cache-control") == "no-store"
        assert ActivateSessionResponse.model_validate(r_act.json()).active_session_id == c1.active_session_id
        assert _drain_queue(sub1)[-1].data == {"active_session_id": c1.active_session_id}  # type: ignore[union-attr]

        for bad_sid in (other_sess.id, archived.id, "missing-sid"):
            r404 = await client.post(f"/api/sessions/{bad_sid}/activate", headers=_headers())
            assert r404.status_code == 404 and r404.headers.get("cache-control") == "no-store"

        # 3. 用户锁占用 -> 立即 409 busy
        lock = chat_service.chat_state._user_lock(MEMBER_A_OID)
        await lock.acquire()
        try:
            rb1 = await client.post("/api/sessions", json={"title": "忙"}, headers=_headers())
            assert rb1.status_code == 409 and rb1.headers.get("cache-control") == "no-store"
            assert BusyErrorResponse.model_validate(rb1.json()).error == "busy"
            rb2 = await client.post(f"/api/sessions/{c2.active_session_id}/activate", headers=_headers())
            assert rb2.status_code == 409
            assert BusyErrorResponse.model_validate(rb2.json()).error == "busy"
        finally:
            lock.release()


async def test_stop_turn_scoped_to_session_id(web_env):
    _w, s = web_env
    app = _web_app.build_app()
    token_a = _issue_token(MEMBER_A_OID)
    s1 = s.create_session("会话1", user_id=MEMBER_A_OID)
    s2 = s.create_session("会话2", user_id=MEMBER_A_OID)

    cancelled = asyncio.Event()

    async def _slow_turn() -> None:
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            cancelled.set()
            raise

    task = asyncio.create_task(_slow_turn())
    chat_service.chat_state._current_turns[MEMBER_A_OID] = _TurnHandle(
        task=task, session_id=s1.id, user_id=MEMBER_A_OID, started_at=time.monotonic(), source="web"
    )
    try:
        async with _client(app, token=token_a) as client:
            # session_id 不匹配 -> 不误停
            r_miss = await client.post("/api/stop", json={"session_id": s2.id}, headers=_headers())
            assert r_miss.status_code == 200
            assert StopResponse.model_validate(r_miss.json()).status == "idle"
            assert not task.done() and not cancelled.is_set()

            # session_id 匹配 -> 中止成功
            r_hit = await client.post("/api/stop", json={"session_id": s1.id}, headers=_headers())
            assert r_hit.status_code == 200 and r_hit.headers.get("cache-control") == "no-store"
            assert StopResponse.model_validate(r_hit.json()).status == "stopped"
            assert task.done() and cancelled.is_set()
    finally:
        chat_service.chat_state._current_turns.pop(MEMBER_A_OID, None)
        if not task.done():
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task


async def test_submit_message_dedup_order_validation_and_source(web_env, monkeypatch):
    _w, s = web_env
    app = _web_app.build_app()
    token_a = _issue_token(MEMBER_A_OID)
    s1 = s.create_session("活动", user_id=MEMBER_A_OID)
    base_seq = s.emit_event(s1.id, "user_message", {"text": "历史"})
    assert base_seq is not None

    seen_calls: list[tuple[str, str | None]] = []
    seen_running_source: list[str] = []
    reset_calls: list[object] = []
    real_reset_sink = chat_service.reset_progress_sink

    def _spy_reset_sink(tok) -> None:
        reset_calls.append(tok)
        real_reset_sink(tok)

    async def _fake_process(text, image_url=None, *, identity, files=None):
        seen_calls.append((text, image_url))
        # 验证 _run_cancellable 读取到了绑定的 "web" 来源
        seen_running_source.append(chat_service.chat_state._turn_source.get())
        sink = progress.current_sink()
        assert sink is not None
        await sink("正在检索资料…")
        return ChatReply("未落盘提示", [], persisted=False)

    monkeypatch.setattr(chat_service, "process_message", _fake_process)
    monkeypatch.setattr(chat_service, "reset_progress_sink", _spy_reset_sink)
    sub = web_hub.get_hub().subscribe(MEMBER_A_OID, s1.id)

    async with _client(app, token=token_a) as client:
        # 1. 缺 client_msg_id / 斜杠命令（含 /stop） / 空白文本 -> 422
        r_no_id = await client.post("/api/messages", json={"session_id": s1.id, "text": "hi"}, headers=_headers())
        assert r_no_id.status_code == 422
        for cmd in ("/new", "/stop", "/reset"):
            r_cmd = await client.post(
                "/api/messages",
                json={"session_id": s1.id, "client_msg_id": f"cmd-{cmd}", "text": cmd},
                headers=_headers(),
            )
            assert r_cmd.status_code == 422
            assert r_cmd.json() == {"error": "command_not_allowed", "message": "该命令请在 QQ 使用"}
        r_blank = await client.post(
            "/api/messages", json={"session_id": s1.id, "client_msg_id": "blank-1", "text": "   "}, headers=_headers()
        )
        assert r_blank.status_code == 422

        # 2. 正常受理 -> 202 + progress + non-persisted notice + reset_progress_sink
        r_ok = await client.post(
            "/api/messages",
            json={"session_id": s1.id, "client_msg_id": "cm-1", "text": "/etc/passwd 是什么"},
            headers=_headers(),
        )
        assert r_ok.status_code == 202 and r_ok.headers.get("cache-control") == "no-store"
        p_ok = SendMessageResponse.model_validate(r_ok.json())
        assert p_ok.duplicate is False and p_ok.base_seq == base_seq and p_ok.session_id == s1.id

        await _flush_background_tasks()
        assert seen_calls == [("/etc/passwd 是什么", None)]
        assert seen_running_source == ["web"]
        assert len(reset_calls) == 1
        assert progress.current_sink() is None
        assert chat_service.chat_state._turn_source.get() == "chat"

        events = _drain_queue(sub)
        assert [e.event for e in events if e] == ["progress", "notice"]
        notice_ev = events[1]
        assert notice_ev is not None
        assert "level" not in notice_ev.data
        assert NoticeEvent.model_validate(notice_ev.data).text == "未落盘提示"

        # 3. 即使会话已归档且锁占用，同 client_msg_id 重复请求仍先命中去重返回原 202 duplicate=True
        assert s.archive_session(s1.id, user_id=MEMBER_A_OID)
        lock = chat_service.chat_state._user_lock(MEMBER_A_OID)
        await lock.acquire()
        try:
            r_dup = await client.post(
                "/api/messages",
                json={"session_id": s1.id, "client_msg_id": "cm-1", "text": "/etc/passwd 是什么"},
                headers=_headers(),
            )
            assert r_dup.status_code == 202
            p_dup = SendMessageResponse.model_validate(r_dup.json())
            assert p_dup.duplicate is True and p_dup.base_seq == base_seq and p_dup.session_id == s1.id
        finally:
            lock.release()
        assert len(seen_calls) == 1

        # 4. 去重超过 10 分钟后不再命中（此时会话已归档 -> 返回 404）
        web_chat._dedup_entries[(MEMBER_A_OID, "cm-1")] = web_chat._DedupEntry(
            session_id=s1.id,
            client_msg_id="cm-1",
            base_seq=base_seq,
            expires_at=time.monotonic() - 1.0,
        )
        r_exp = await client.post(
            "/api/messages",
            json={"session_id": s1.id, "client_msg_id": "cm-1", "text": "retry"},
            headers=_headers(),
        )
        assert r_exp.status_code == 404

        # 5. 非活动会话 -> 409 session_changed
        s2 = s.create_session("s2", user_id=MEMBER_A_OID)
        s3 = s.create_session("s3", user_id=MEMBER_A_OID)
        r_chg = await client.post(
            "/api/messages",
            json={"session_id": s2.id, "client_msg_id": "cm-chg", "text": "hi"},
            headers=_headers(),
        )
        assert r_chg.status_code == 409
        assert SessionChangedErrorResponse.model_validate(r_chg.json()).active_session_id == s3.id


async def test_submit_message_secondary_peek_clears_dedup_and_resets_sink_on_error(web_env, monkeypatch):
    _w, s = web_env
    app = _web_app.build_app()
    token_a = _issue_token(MEMBER_A_OID)
    s1 = s.create_session("s1", user_id=MEMBER_A_OID)
    s2 = s.create_session("s2", activate=False, user_id=MEMBER_A_OID)
    called = []
    reset_calls = []
    real_reset_sink = chat_service.reset_progress_sink

    def _spy_reset_sink(tok) -> None:
        reset_calls.append(tok)
        real_reset_sink(tok)

    async def _boom(text, image_url=None, *, identity, files=None):
        called.append(text)
        raise RuntimeError("boom")

    monkeypatch.setattr(chat_service, "process_message", _boom)
    monkeypatch.setattr(chat_service, "reset_progress_sink", _spy_reset_sink)
    sub = web_hub.get_hub().subscribe(MEMBER_A_OID, s1.id)

    async with _client(app, token=token_a) as client:
        # 1. 返回 202 后、后台任务运行前切换活动会话 -> 二次 peek 发现不一致，清去重 + 推 notice + 不调 process_message
        r1 = await client.post(
            "/api/messages",
            json={"session_id": s1.id, "client_msg_id": "cm-race", "text": "hello"},
            headers=_headers(),
        )
        assert r1.status_code == 202
        s.set_active_session(s2.id, user_id=MEMBER_A_OID)
        await _flush_background_tasks()
        assert called == []
        assert (MEMBER_A_OID, "cm-race") not in web_chat._dedup_entries
        evs = _drain_queue(sub)
        assert len(evs) == 1 and evs[0] is not None and evs[0].event == "notice"
        assert evs[0].data["client_msg_id"] == "cm-race"
        assert "level" not in evs[0].data

        # 2. process_message 抛异常 -> 仍必调 reset_progress_sink，并推兜底 notice
        s.set_active_session(s1.id, user_id=MEMBER_A_OID)
        r2 = await client.post(
            "/api/messages",
            json={"session_id": s1.id, "client_msg_id": "cm-err", "text": "boom"},
            headers=_headers(),
        )
        assert r2.status_code == 202
        await _flush_background_tasks()
        assert called == ["boom"]
        assert len(reset_calls) == 1
        assert progress.current_sink() is None
        assert chat_service.chat_state._turn_source.get() == "chat"
        evs2 = _drain_queue(sub)
        assert len(evs2) == 1 and evs2[0] is not None and evs2[0].event == "notice"
        assert evs2[0].data["client_msg_id"] == "cm-err"


async def test_finalize_round_all_three_returns_set_persisted_true(web_env, monkeypatch):
    _w, s = web_env
    sess = s.create_session("finalize", user_id="owner")
    from langchain_core.messages import AIMessage

    from app.runtime import hitl, outbox

    monkeypatch.setattr(chat_round.session_log, "mirror_messages", lambda *a, **k: 0)
    monkeypatch.setattr(chat_round.cli_logger, "log_hitl_status", lambda *a, **k: None)
    monkeypatch.setattr(chat_round.cli_logger, "log_turn_end", lambda *a, **k: None)
    monkeypatch.setattr(config, "CHECKPOINT_PRUNE_NESTED", False)

    class _FakeAgent:
        def __init__(self, msgs):
            self._msgs = msgs

        async def aget_state(self, cfg):
            return SimpleNamespace(values={"messages": self._msgs}, tasks=())

    # 1. HITL 挂起路径
    monkeypatch.setattr(hitl, "has_pending_interrupts", lambda st: True)
    monkeypatch.setattr(hitl, "format_hitl_warning", lambda st: "待授权")
    outbox.begin()
    r_hitl = await chat_round._finalize_round(sess.id, "owner", _FakeAgent([]), {}, time.perf_counter(), None)
    assert r_hitl.persisted is True and r_hitl.awaiting_approval is True

    # 2. 有成品文件路径
    monkeypatch.setattr(hitl, "has_pending_interrupts", lambda st: False)
    outbox.begin()
    outbox.push_file({"name": "out.txt", "data": b"data", "mime": "text/plain"})
    r_files = await chat_round._finalize_round(
        sess.id, "owner", _FakeAgent([AIMessage(content="生成完毕")]), {}, time.perf_counter(), None
    )
    assert r_files.persisted is True and len(r_files.files) == 1

    # 3. 普通回复路径
    outbox.begin()
    r_plain = await chat_round._finalize_round(
        sess.id, "owner", _FakeAgent([AIMessage(content="普通答复")]), {}, time.perf_counter(), None
    )
    assert r_plain.persisted is True and r_plain.text == "普通答复"

    # ChatReply 默认 persisted=False 且 compare=False
    assert ChatReply("x", []).persisted is False
    assert ChatReply("x", [], persisted=True) == ChatReply("x", [], persisted=False)


async def test_web_hub_eviction_bounded_queue_and_payload_shapes():
    hub = web_hub.WebHub(max_connections_per_user=4, max_queue_size=2)
    subs = [hub.subscribe("u1", f"s{i}") for i in range(5)]
    # 第 5 条连入驱逐最早的连接
    assert subs[0].evicted is True and subs[0].closed is True
    assert subs[0].queue.get_nowait() is None
    assert hub.connection_count("u1") == 4

    # 有界队列满时丢弃最旧元素
    hub.emit_progress("u1", "s1", "p1")
    hub.emit_progress("u1", "s1", "p2")
    hub.emit_progress("u1", "s1", "p3")
    items = _drain_queue(subs[1])
    assert [e.data["text"] for e in items if e] == ["p2", "p3"]

    # 广播隔离 + turn_end 无 outcome、notice 无 level
    hub.emit_turn_end("u1", "s2", 42)
    hub.emit_notice("u1", "s2", "提示", client_msg_id="c1")
    s2_items = _drain_queue(subs[2])
    assert [e.event for e in s2_items if e] == ["turn_end", "notice"]
    assert "outcome" not in s2_items[0].data  # type: ignore[union-attr]
    assert "level" not in s2_items[1].data  # type: ignore[union-attr]
    assert TurnEndEvent.model_validate(s2_items[0].data).latest_seq == 42  # type: ignore[union-attr]
    assert NoticeEvent.model_validate(s2_items[1].data).client_msg_id == "c1"  # type: ignore[union-attr]
    assert _drain_queue(subs[3]) == []

    # active_session 发给该用户所有连接
    hub.emit_active_session("u1", "s4")
    for sub in subs[1:]:
        evs = _drain_queue(sub)
        assert len(evs) == 1 and evs[0] is not None and evs[0].event == "active_session"
        hub.unsubscribe(sub)
    assert hub.connection_count("u1") == 0


async def test_steering_followup_merged_no_notice_and_qq_turn(web_env, monkeypatch):
    _w, s = web_env
    app = _web_app.build_app()
    token_a = _issue_token(MEMBER_A_OID)
    sess = s.create_session("steering-chat", user_id=MEMBER_A_OID)
    sub = web_hub.get_hub().subscribe(MEMBER_A_OID, sess.id)
    monkeypatch.setattr(config, "DEPLOY_MODE", "cloud")
    monkeypatch.setattr(config, "STEERING_ENABLED", True)
    monkeypatch.setattr(config, "STEERING_MAX_QUEUED", 2)

    # 1. 网页回合运行中：并入后 process_message 返回 None -> 202 且不发 notice
    merged_calls: list[str] = []

    async def _fake_merged(text, image_url=None, *, identity, files=None):
        merged_calls.append(text)
        return None

    lock = chat_service.chat_state._user_lock(MEMBER_A_OID)
    await lock.acquire()
    dummy_task = asyncio.create_task(asyncio.sleep(60))
    chat_service.chat_state._current_turns[MEMBER_A_OID] = _TurnHandle(
        task=dummy_task, session_id=sess.id, user_id=MEMBER_A_OID, started_at=time.monotonic(), source="web"
    )
    with monkeypatch.context() as m:
        m.setattr(chat_service, "process_message", _fake_merged)
        try:
            async with _client(app, token=token_a) as client:
                r = await client.post(
                    "/api/messages",
                    json={"session_id": sess.id, "client_msg_id": "steer-web-1", "text": "补充一下"},
                    headers=_headers(),
                )
                assert r.status_code == 202 and r.json()["duplicate"] is False
                await _flush_background_tasks()
            assert merged_calls == ["补充一下"]
            assert _drain_queue(sub) == []
        finally:
            chat_service.chat_state._current_turns.pop(MEMBER_A_OID, None)
            dummy_task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await dummy_task
            lock.release()

    # 2. QQ 回合运行中（source="chat"）：走真实 process_message -> _queue_followup，落盘 origin="web" 且并入无 notice
    lock = chat_service.chat_state._user_lock(MEMBER_A_OID)
    await lock.acquire()
    qq_task = asyncio.create_task(asyncio.sleep(60))
    chat_service.chat_state._current_turns[MEMBER_A_OID] = _TurnHandle(
        task=qq_task, session_id=sess.id, user_id=MEMBER_A_OID, started_at=time.monotonic(), source="chat"
    )
    try:
        async with _client(app, token=token_a) as client:
            r = await client.post(
                "/api/messages",
                json={"session_id": sess.id, "client_msg_id": "steer-qq-1", "text": "从网页补充"},
                headers=_headers(),
            )
            assert r.status_code == 202
            # 等待补充写入事件日志并站在锁外等待，随后模拟在途 QQ 回合并入（推进 processed_seq）再放锁
            for _ in range(50):
                events_now = s.get_events(sess.id, start_seq=1, limit=10, types=("user_message",))
                if events_now:
                    break
                await asyncio.sleep(0.01)
            events_now = s.get_events(sess.id, start_seq=1, limit=10, types=("user_message",))
            assert len(events_now) == 1
            assert events_now[0].payload.get("text") == "从网页补充"
            assert events_now[0].payload.get("origin") == "web"
            s.mark_processed(sess.id, up_to_seq=events_now[0].seq)
            lock.release()
            await _flush_background_tasks()
        assert _drain_queue(sub) == []
        assert MEMBER_A_OID not in chat_service.chat_state._waiting_followups
    finally:
        chat_service.chat_state._current_turns.pop(MEMBER_A_OID, None)
        qq_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await qq_task
        if lock.locked():
            lock.release()


async def test_steering_disabled_queue_full_and_scheduled_emit_notice(web_env, monkeypatch):
    _w, s = web_env
    app = _web_app.build_app()
    token_a = _issue_token(MEMBER_A_OID)
    sess = s.create_session("steering-notice", user_id=MEMBER_A_OID)
    sub = web_hub.get_hub().subscribe(MEMBER_A_OID, sess.id)
    lock = chat_service.chat_state._user_lock(MEMBER_A_OID)
    await lock.acquire()
    dummy_task = asyncio.create_task(asyncio.sleep(60))
    try:
        async with _client(app, token=token_a) as client:
            # 1. STEERING_ENABLED=False -> 202 + notice（忙提示，无 level）
            monkeypatch.setattr(config, "STEERING_ENABLED", False)
            chat_service.chat_state._current_turns[MEMBER_A_OID] = _TurnHandle(
                task=dummy_task, session_id=sess.id, user_id=MEMBER_A_OID, started_at=time.monotonic(), source="web"
            )
            r_off = await client.post(
                "/api/messages",
                json={"session_id": sess.id, "client_msg_id": "steer-off-1", "text": "忙时消息"},
                headers=_headers(),
            )
            assert r_off.status_code == 202
            await _flush_background_tasks()

            # 2. 队满 -> 202 + notice（忙提示）
            monkeypatch.setattr(config, "STEERING_ENABLED", True)
            monkeypatch.setattr(config, "STEERING_MAX_QUEUED", 1)
            chat_service.chat_state._waiting_followups[MEMBER_A_OID] = 1
            r_full = await client.post(
                "/api/messages",
                json={"session_id": sess.id, "client_msg_id": "steer-full-1", "text": "队满消息"},
                headers=_headers(),
            )
            assert r_full.status_code == 202
            await _flush_background_tasks()
            chat_service.chat_state._waiting_followups.pop(MEMBER_A_OID, None)

            # 3. 定时任务占锁 -> 202 + notice（定时任务提示）
            chat_service.chat_state._current_turns[MEMBER_A_OID] = _TurnHandle(
                task=dummy_task,
                session_id=sess.id,
                user_id=MEMBER_A_OID,
                started_at=time.monotonic(),
                source="scheduled",
            )
            r_sched = await client.post(
                "/api/messages",
                json={"session_id": sess.id, "client_msg_id": "steer-sched-1", "text": "定时忙消息"},
                headers=_headers(),
            )
            assert r_sched.status_code == 202
            await _flush_background_tasks()

        evs = [e for e in _drain_queue(sub) if e is not None]
        assert [e.event for e in evs] == ["notice", "notice", "notice"]
        assert [e.data["client_msg_id"] for e in evs] == ["steer-off-1", "steer-full-1", "steer-sched-1"]
        for ev in evs:
            assert "level" not in ev.data
            NoticeEvent.model_validate(ev.data)
        assert "处理中" in evs[0].data["text"]
        assert "处理中" in evs[1].data["text"]
        assert "定时任务" in evs[2].data["text"]
    finally:
        chat_service.chat_state._waiting_followups.pop(MEMBER_A_OID, None)
        chat_service.chat_state._current_turns.pop(MEMBER_A_OID, None)
        dummy_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await dummy_task
        lock.release()
