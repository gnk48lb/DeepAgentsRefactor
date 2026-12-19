"""网页聊天真实 SSE 会话流单元测试（原生 pytest，共享道，直驱 ASGI 避免缓冲无限流）。"""

import asyncio
import json
import time
from collections.abc import Callable
from typing import Any

import httpx
import pytest
from fastapi import FastAPI

from app import config
from app.infra import session_store, web_store
from app.infra.session_store import SessionStore
from app.infra.web_store import WebStore
from app.services import chat_service, web_auth, web_chat, web_hub
from app.services.chat_types import _TurnHandle
from app.services.web_contract import AuthRevokedEvent, HelloEvent, SessionGoneEvent, TurnEndEvent, TurnStartEvent
from plugins import _web_app

OWNER_OID = "OWNEROPENID00001"
MEMBER_A_OID = "MEMBEROPENID0001"
MEMBER_B_OID = "MEMBEROPENID0002"
HOST = "bot.example.test"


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
    saved_turns = dict(chat_service.chat_state._current_turns)
    chat_service.chat_state._current_turns.clear()
    try:
        yield w, s
    finally:
        web_chat.reset_runtime_state()
        chat_service.chat_state._current_turns.clear()
        chat_service.chat_state._current_turns.update(saved_turns)
        web_store.set_web_store(None)
        session_store.set_store(None)
        w.close()
        s.close()


def _issue_token(raw_id: str) -> str:
    login = web_auth.redeem_login_code(web_auth.issue_login_code(raw_id))
    assert login is not None
    return login.token


def _parse_sse_frames(raw_text: str) -> list[dict[str, Any]]:
    frames: list[dict[str, Any]] = []
    for block in raw_text.split("\n\n"):
        if not block.strip():
            continue
        frame: dict[str, Any] = {}
        data_lines: list[str] = []
        for line in block.splitlines():
            if line.startswith(":"):
                frame["comment"] = line[1:].strip()
            elif line.startswith("retry:"):
                frame["retry"] = int(line.split(":", 1)[1].strip())
            elif line.startswith("id:"):
                frame["id"] = int(line.split(":", 1)[1].strip())
            elif line.startswith("event:"):
                frame["event"] = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                data_lines.append(line.split(":", 1)[1].strip())
        if data_lines:
            frame["data"] = json.loads("\n".join(data_lines))
        frames.append(frame)
    return frames


async def _run_sse(
    app: FastAPI,
    path: str,
    *,
    query_string: str = "",
    token: str | None = None,
    extra_headers: dict[str, str] | None = None,
    stop_when: Callable[[list[dict[str, Any]]], bool] | None = None,
    on_frames: Callable[[list[dict[str, Any]]], None] | None = None,
    timeout: float = 2.0,
) -> tuple[int, dict[str, str], str, list[dict[str, Any]]]:
    headers: list[tuple[bytes, bytes]] = [(b"host", HOST.encode("latin-1"))]
    if token is not None:
        headers.append((b"cookie", f"__Host-gnk48_web={token}".encode("latin-1")))
    for k, v in (extra_headers or {}).items():
        headers.append((k.lower().encode("latin-1"), v.encode("latin-1")))

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "GET",
        "scheme": "https",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": query_string.encode("ascii"),
        "headers": headers,
        "client": ("127.0.0.1", 50000),
        "server": (HOST, 443),
    }

    status_code = 0
    resp_headers: dict[str, str] = {}
    chunks: list[str] = []
    disconnect = asyncio.Event()
    finished = asyncio.Event()

    async def receive() -> dict[str, Any]:
        if disconnect.is_set():
            return {"type": "http.disconnect"}
        await disconnect.wait()
        return {"type": "http.disconnect"}

    async def send(message: dict[str, Any]) -> None:
        nonlocal status_code
        if message["type"] == "http.response.start":
            status_code = int(message["status"])
            for k, v in message.get("headers", []):
                resp_headers[k.decode("latin-1").lower()] = v.decode("latin-1")
        elif message["type"] == "http.response.body":
            body = message.get("body", b"")
            if body:
                chunks.append(body.decode("utf-8"))
                parsed = _parse_sse_frames("".join(chunks))
                if on_frames is not None:
                    on_frames(parsed)
                if stop_when is not None and stop_when(parsed):
                    disconnect.set()
            if not message.get("more_body", False):
                finished.set()

    task = asyncio.create_task(app(scope, receive, send))
    try:
        await asyncio.wait_for(finished.wait(), timeout=timeout)
    except TimeoutError:
        disconnect.set()
    finally:
        if not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
    raw_text = "".join(chunks)
    return status_code, resp_headers, raw_text, _parse_sse_frames(raw_text)


async def test_sse_auth_ready_and_404_guards(web_env, monkeypatch):
    _w, s = web_env
    app = _web_app.build_app(sse_poll_interval=0.02, sse_ping_interval=0.08)
    sess = s.create_session("s1", user_id=MEMBER_A_OID)
    other = s.create_session("s2", user_id=MEMBER_B_OID)
    archived = s.create_session("s3", user_id=MEMBER_A_OID)
    assert s.archive_session(archived.id, user_id=MEMBER_A_OID)
    token = _issue_token(MEMBER_A_OID)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app, client=("127.0.0.1", 50000)),
        base_url=f"https://{HOST}",
    ) as client:
        monkeypatch.setattr(chat_service.chat_state, "_initialized", False)
        assert (await client.get(f"/api/sessions/{sess.id}/stream")).status_code == 401
        client.cookies.set("__Host-gnk48_web", token)
        r503 = await client.get(f"/api/sessions/{sess.id}/stream")
        assert r503.status_code == 503 and r503.json() == {"error": "not_ready"}

        monkeypatch.setattr(chat_service.chat_state, "_initialized", True)
        for bad_sid in (other.id, archived.id, "missing"):
            r404 = await client.get(f"/api/sessions/{bad_sid}/stream")
            assert r404.status_code == 404 and r404.headers.get("cache-control") == "no-store"

        s.touch_user(MEMBER_A_OID)
        s.set_user_blocked(MEMBER_A_OID, True)
        assert (await client.get(f"/api/sessions/{sess.id}/stream")).status_code == 403


async def test_sse_headers_hello_replay_and_last_event_id_precedence(web_env):
    _w, s = web_env
    app = _web_app.build_app(sse_poll_interval=0.05, sse_ping_interval=10.0)
    token = _issue_token(MEMBER_A_OID)
    sess = s.create_session("replay", user_id=MEMBER_A_OID)
    seq1 = s.emit_event(sess.id, "user_message", {"text": "q1"})
    s.emit_event(sess.id, "tool_call", {"calls": [{"name": "t", "args": "{}"}]})
    seq2 = s.emit_event(sess.id, "assistant_message", {"text": "a1", "image_count": 0})
    s.emit_event(sess.id, "turn_abandoned", {"reason": "process_restart", "event_seq": seq1})
    seq3 = s.emit_event(sess.id, "user_message", {"text": "q2"})
    assert seq1 is not None and seq2 is not None and seq3 is not None

    async def _hold() -> None:
        await asyncio.sleep(60)

    task = asyncio.create_task(_hold())
    chat_service.chat_state._current_turns[MEMBER_A_OID] = _TurnHandle(
        task=task, session_id=sess.id, user_id=MEMBER_A_OID, started_at=time.monotonic() - 1.0, source="web"
    )
    try:
        # 1. after_seq 补推（过滤 tool_call 与 turn_abandoned，带 id: <seq>）
        status, headers, raw_text, frames = await _run_sse(
            app,
            f"/api/sessions/{sess.id}/stream",
            query_string=f"after_seq={seq1}",
            token=token,
            stop_when=lambda fs: sum(1 for f in fs if f.get("event") == "message") >= 2,
        )
        assert status == 200
        assert "text/event-stream" in headers.get("content-type", "")
        cc = headers.get("cache-control", "")
        assert "no-cache" in cc and "no-store" in cc and "no-transform" in cc
        assert headers.get("x-accel-buffering") == "no"
        assert "content-encoding" not in headers
        assert "started_at" not in raw_text and MEMBER_A_OID not in raw_text
        assert frames[0].get("retry") == 3000
        hello = HelloEvent.model_validate(frames[1]["data"])
        assert hello.session_id == sess.id and hello.running is not None and hello.running.source == "web"
        assert hello.running.elapsed_seconds >= 0.5
        msgs = [f for f in frames if f.get("event") == "message"]
        assert [m["id"] for m in msgs] == [seq2, seq3]

        # 2. Last-Event-ID 优先于 after_seq
        _st, _hd, _raw, frames2 = await _run_sse(
            app,
            f"/api/sessions/{sess.id}/stream",
            query_string="after_seq=0",
            token=token,
            extra_headers={"Last-Event-ID": str(seq2)},
            stop_when=lambda fs: any(f.get("event") == "message" for f in fs),
        )
        msgs2 = [f for f in frames2 if f.get("event") == "message"]
        assert [m["id"] for m in msgs2] == [seq3]
    finally:
        chat_service.chat_state._current_turns.pop(MEMBER_A_OID, None)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task


async def test_sse_persisted_events_emitted_before_turn_end(web_env):
    _w, s = web_env
    app = _web_app.build_app(sse_poll_interval=0.02, sse_ping_interval=10.0)
    token = _issue_token(MEMBER_A_OID)
    sess = s.create_session("order", user_id=MEMBER_A_OID)
    seq_in = s.emit_event(sess.id, "user_message", {"text": "在跑"})
    assert seq_in is not None

    async def _hold() -> None:
        await asyncio.sleep(60)

    task = asyncio.create_task(_hold())
    chat_service.chat_state._current_turns[MEMBER_A_OID] = _TurnHandle(
        task=task, session_id=sess.id, user_id=MEMBER_A_OID, started_at=time.monotonic(), source="chat"
    )
    final_seq_holder: list[int] = []

    async def _finish_turn() -> None:
        await asyncio.sleep(0.05)
        seq_out = s.emit_event(sess.id, "assistant_message", {"text": "最终回复", "image_count": 0})
        assert seq_out is not None
        final_seq_holder.append(seq_out)
        chat_service.chat_state._current_turns.pop(MEMBER_A_OID, None)

    finisher = asyncio.create_task(_finish_turn())
    try:
        _st, _hd, _raw, frames = await _run_sse(
            app,
            f"/api/sessions/{sess.id}/stream",
            token=token,
            stop_when=lambda fs: any(f.get("event") == "turn_end" for f in fs),
        )
        await finisher
        names = [f.get("event") for f in frames if "event" in f]
        assert names == ["hello", "message", "turn_end"], frames
        msg_frame, end_frame = frames[2], frames[3]
        assert msg_frame["id"] == final_seq_holder[0]
        assert "outcome" not in end_frame["data"]
        end_model = TurnEndEvent.model_validate(end_frame["data"])
        assert end_model.latest_seq == final_seq_holder[0]
    finally:
        chat_service.chat_state._current_turns.pop(MEMBER_A_OID, None)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task


async def test_sse_turn_start_and_hub_events(web_env):
    _w, s = web_env
    app = _web_app.build_app(sse_poll_interval=0.02, sse_ping_interval=10.0)
    token = _issue_token(MEMBER_A_OID)
    sess = s.create_session("live", user_id=MEMBER_A_OID)

    async def _hold() -> None:
        await asyncio.sleep(60)

    task = asyncio.create_task(_hold())

    async def _trigger() -> None:
        await asyncio.sleep(0.04)
        chat_service.chat_state._current_turns[MEMBER_A_OID] = _TurnHandle(
            task=task, session_id=sess.id, user_id=MEMBER_A_OID, started_at=time.monotonic(), source="web"
        )
        hub = web_hub.get_hub()
        hub.emit_progress(MEMBER_A_OID, sess.id, "处理中…")
        hub.emit_notice(MEMBER_A_OID, sess.id, "提醒", client_msg_id="c-1")
        hub.emit_active_session(MEMBER_A_OID, sess.id)

    trigger = asyncio.create_task(_trigger())
    try:
        _st, _hd, _raw, frames = await _run_sse(
            app,
            f"/api/sessions/{sess.id}/stream",
            token=token,
            stop_when=lambda fs: all(
                any(f.get("event") == ev for f in fs) for ev in ("turn_start", "progress", "notice", "active_session")
            ),
        )
        await trigger
        ts_frame = next(f for f in frames if f.get("event") == "turn_start")
        assert TurnStartEvent.model_validate(ts_frame["data"]).source == "web"
        notice_frame = next(f for f in frames if f.get("event") == "notice")
        assert "level" not in notice_frame["data"]
    finally:
        chat_service.chat_state._current_turns.pop(MEMBER_A_OID, None)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task


async def test_sse_heartbeat_rechecks_auth_and_archive(web_env):
    _w, s = web_env
    app = _web_app.build_app(sse_poll_interval=0.5, sse_ping_interval=0.04)

    def _after_first_ping(action: Callable[[], None]) -> Callable[[list[dict[str, Any]]], None]:
        fired = False

        def _hook(frames: list[dict[str, Any]]) -> None:
            nonlocal fired
            if not fired and any(f.get("comment") == "ping" for f in frames):
                fired = True
                action()

        return _hook

    # 1. 心跳正常发 : ping，随后退出登录 -> auth_revoked(unauthorized) 断流
    tok1 = _issue_token(MEMBER_A_OID)
    s1 = s.create_session("ping-auth", user_id=MEMBER_A_OID)
    _st, _hd, _raw, frames1 = await _run_sse(
        app,
        f"/api/sessions/{s1.id}/stream",
        token=tok1,
        on_frames=_after_first_ping(lambda: web_auth.logout_session(tok1)),
        timeout=2.0,
    )
    assert any(f.get("comment") == "ping" for f in frames1)
    rev1 = next(f for f in frames1 if f.get("event") == "auth_revoked")
    assert AuthRevokedEvent.model_validate(rev1["data"]).reason == "unauthorized"

    # 2. 会话被归档 -> session_gone(archived) 断流
    tok2 = _issue_token(MEMBER_A_OID)
    s2 = s.create_session("ping-arch", user_id=MEMBER_A_OID)
    _st, _hd, _raw, frames2 = await _run_sse(
        app,
        f"/api/sessions/{s2.id}/stream",
        token=tok2,
        on_frames=_after_first_ping(lambda: s.archive_session(s2.id, user_id=MEMBER_A_OID)),
        timeout=2.0,
    )
    gone = next(f for f in frames2 if f.get("event") == "session_gone")
    assert SessionGoneEvent.model_validate(gone["data"]).reason == "archived"

    # 3. 账号被封禁 -> auth_revoked(forbidden) 断流
    tok3 = _issue_token(MEMBER_A_OID)
    s3 = s.create_session("ping-block", user_id=MEMBER_A_OID)

    def _block_member() -> None:
        s.touch_user(MEMBER_A_OID)
        s.set_user_blocked(MEMBER_A_OID, True)

    _st, _hd, _raw, frames3 = await _run_sse(
        app,
        f"/api/sessions/{s3.id}/stream",
        token=tok3,
        on_frames=_after_first_ping(_block_member),
        timeout=2.0,
    )
    rev3 = next(f for f in frames3 if f.get("event") == "auth_revoked")
    assert AuthRevokedEvent.model_validate(rev3["data"]).reason == "forbidden"


async def test_sse_fifth_connection_evicts_oldest(web_env):
    _w, s = web_env
    app = _web_app.build_app(sse_poll_interval=0.5, sse_ping_interval=10.0)
    token = _issue_token(MEMBER_A_OID)
    sess = s.create_session("evict", user_id=MEMBER_A_OID)

    # 先通过 Hub 占 4 条，再连入真实 SSE 作为第 5 条，最旧订阅须立即收到 None 并被驱逐
    hub = web_hub.get_hub()
    oldest = hub.subscribe(MEMBER_A_OID, sess.id)
    others = [hub.subscribe(MEMBER_A_OID, sess.id) for _ in range(3)]
    assert hub.connection_count(MEMBER_A_OID) == 4

    _st, _hd, _raw, frames = await _run_sse(
        app,
        f"/api/sessions/{sess.id}/stream",
        token=token,
        stop_when=lambda fs: any(f.get("event") == "hello" for f in fs),
    )
    assert any(f.get("event") == "hello" for f in frames)
    assert oldest.evicted is True and oldest.closed is True
    assert oldest.queue.get_nowait() is None
    assert all(not sub.evicted for sub in others)
    assert hub.connection_count(MEMBER_A_OID) == 3  # 第 5 条退出后已 unsubscribe
