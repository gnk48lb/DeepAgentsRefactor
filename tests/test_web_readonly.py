"""网页聊天只读接口、历史分页与事件映射单测（原生 pytest，共享道）。"""

import ast
import asyncio
import time
from pathlib import Path
from typing import Any
from urllib.parse import unquote

import httpx
import pytest
from fastapi import FastAPI

from app import config
from app.infra import session_store, web_store
from app.infra.session_store import SessionStore
from app.infra.web_store import WebStore
from app.services import chat_service, session_log, web_auth
from app.services.chat_types import _TurnHandle
from app.services.web_contract import (
    TURN_FAILED_FALLBACK_TEXT,
    TURN_FAILED_REASONS,
    TURN_FAILED_TEXT_MAP,
    MessageListResponse,
    SessionListResponse,
    WebStateResponse,
)
from plugins import _web_app

ROOT = Path(__file__).resolve().parent.parent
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
        chat_service.chat_state._current_turns.clear()
        chat_service.chat_state._current_turns.update(saved_turns)
        web_store.set_web_store(None)
        session_store.set_store(None)
        w.close()
        s.close()


def _client(app: FastAPI, *, token: str | None = None) -> httpx.AsyncClient:
    c = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app, client=("127.0.0.1", 50000)),
        base_url=f"https://{HOST}",
    )
    if token is not None:
        c.cookies.set("__Host-gnk48_web", token)
    return c


def _issue_token(raw_id: str) -> str:
    login = web_auth.redeem_login_code(web_auth.issue_login_code(raw_id))
    assert login is not None
    return login.token


def _collect_dict_keys(obj: Any) -> set[str]:
    keys: set[str] = set()
    if isinstance(obj, dict):
        for k, v in obj.items():
            keys.add(str(k))
            keys.update(_collect_dict_keys(v))
    elif isinstance(obj, list):
        for item in obj:
            keys.update(_collect_dict_keys(item))
    return keys


def test_web_app_has_no_private_app_imports():
    tree = ast.parse((ROOT / "plugins" / "_web_app.py").read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("app"):
            for alias in node.names:
                assert not alias.name.startswith("_"), (node.module, alias.name)


async def test_disabled_endpoints_return_404(web_env):
    app = _web_app.build_app()
    token = _issue_token(MEMBER_A_OID)
    async with _client(app, token=token) as client:
        for path in ("/api/sse-smoke", "/docs", "/openapi.json", "/redoc"):
            resp = await client.get(path)
            assert resp.status_code == 404, (path, resp.status_code)


async def test_readonly_auth_and_not_ready_order(web_env, monkeypatch):
    _w, s = web_env
    app = _web_app.build_app()
    sess = s.create_session("测试", user_id=MEMBER_A_OID)
    token = _issue_token(MEMBER_A_OID)
    endpoints = (
        "/api/state",
        "/api/sessions",
        f"/api/sessions/{sess.id}/messages",
        f"/api/sessions/{sess.id}/export",
    )

    # 未登录：即使未初始化也先返 401
    monkeypatch.setattr(chat_service.chat_state, "_initialized", False)
    async with _client(app) as client:
        for ep in endpoints:
            r = await client.get(ep)
            assert r.status_code == 401 and r.headers.get("cache-control") == "no-store", ep

    # 已登录但未初始化：返回 503 {"error": "not_ready"} + no-store
    async with _client(app, token=token) as client:
        for ep in endpoints:
            r = await client.get(ep)
            assert r.status_code == 503, ep
            assert r.json() == {"error": "not_ready"}
            assert r.headers.get("cache-control") == "no-store"

    # 被封禁 member：返回 403 + no-store
    monkeypatch.setattr(chat_service.chat_state, "_initialized", True)
    s.touch_user(MEMBER_A_OID)
    s.set_user_blocked(MEMBER_A_OID, True)
    async with _client(app, token=token) as client:
        for ep in endpoints:
            r = await client.get(ep)
            assert r.status_code == 403 and r.headers.get("cache-control") == "no-store", ep


async def test_state_idle_active_and_running_turns(web_env):
    _w, s = web_env
    app = _web_app.build_app()
    token = _issue_token(OWNER_OID)

    async with _client(app, token=token) as client:
        # 尚无会话：只读查询不得自动创建会话
        r0 = await client.get("/api/state")
        assert r0.status_code == 200 and r0.headers.get("cache-control") == "no-store"
        body0 = r0.json()
        assert WebStateResponse.model_validate(body0).model_dump() == {"active_session_id": None, "running": None}
        assert "awaiting_approval" not in body0
        assert "started_at" not in r0.text
        assert OWNER_OID not in r0.text
        assert s.count_sessions(user_id="owner") == 0

        sess = s.create_session("主会话", user_id="owner")

        async def _hold() -> None:
            await asyncio.sleep(60)

        for raw_src, expected_src in (("chat", "qq"), ("scheduled", "scheduled"), ("web", "web")):
            task = asyncio.create_task(_hold())
            try:
                chat_service.chat_state._current_turns["owner"] = _TurnHandle(
                    task=task,
                    session_id=sess.id,
                    user_id="owner",
                    started_at=time.monotonic() - 1.5,
                    source=raw_src,
                )
                r = await client.get("/api/state")
                assert r.status_code == 200
                data = r.json()
                parsed = WebStateResponse.model_validate(data)
                assert parsed.active_session_id == sess.id
                assert parsed.running is not None
                assert parsed.running.session_id == sess.id
                assert parsed.running.source == expected_src
                assert parsed.running.elapsed_seconds >= 1.0
                assert "started_at" not in _collect_dict_keys(data)
                assert "awaiting_approval" not in _collect_dict_keys(data)
                assert OWNER_OID not in r.text
            finally:
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
                chat_service.chat_state._current_turns.pop("owner", None)

        # task 已结束但句柄尚未摘除 -> running 为 None
        done_task = asyncio.create_task(asyncio.sleep(0))
        await done_task
        chat_service.chat_state._current_turns["owner"] = _TurnHandle(
            task=done_task,
            session_id=sess.id,
            user_id="owner",
            started_at=time.monotonic(),
            source="chat",
        )
        r_done = await client.get("/api/state")
        assert r_done.json()["running"] is None


async def test_sessions_list_filtering_and_limit_bounds(web_env):
    _w, s = web_env
    app = _web_app.build_app()
    token_a = _issue_token(MEMBER_A_OID)

    other = s.create_session("B 的会话", user_id=MEMBER_B_OID)
    archived = s.create_session("已归档", user_id=MEMBER_A_OID)
    assert s.archive_session(archived.id, user_id=MEMBER_A_OID)
    created = [s.create_session(f"S{i}", activate=False, user_id=MEMBER_A_OID) for i in range(102)]
    active = created[-1]
    s.set_active_session(active.id, user_id=MEMBER_A_OID)

    async with _client(app, token=token_a) as client:
        r_default = await client.get("/api/sessions")
        assert r_default.status_code == 200 and r_default.headers.get("cache-control") == "no-store"
        body = r_default.json()
        parsed = SessionListResponse.model_validate(body)
        assert parsed.active_session_id == active.id
        assert len(parsed.sessions) == 50
        ids = {item.id for item in parsed.sessions}
        assert other.id not in ids and archived.id not in ids
        assert parsed.sessions[0].id == active.id and parsed.sessions[0].is_active is True
        assert all(not item.is_active for item in parsed.sessions[1:])
        keys = _collect_dict_keys(body)
        assert {"user_id", "archived_at", "raw_id"}.isdisjoint(keys)
        assert MEMBER_A_OID not in r_default.text and MEMBER_B_OID not in r_default.text

        # limit 夹紧 [1, 100]
        r_zero = await client.get("/api/sessions?limit=0")
        assert r_zero.status_code == 200 and len(r_zero.json()["sessions"]) == 1
        r_huge = await client.get("/api/sessions?limit=999")
        assert r_huge.status_code == 200 and len(r_huge.json()["sessions"]) == 100


async def test_messages_before_seq_pagination_and_tool_noise(web_env):
    _w, s = web_env
    app = _web_app.build_app()
    token_a = _issue_token(MEMBER_A_OID)
    sess = s.create_session("分页测试", user_id=MEMBER_A_OID)

    display_seqs: list[int] = []
    for i in range(5):
        for j in range(6):
            s.emit_event(sess.id, "tool_call", {"calls": [{"name": "search", "args": f"{i}-{j}"}]})
            s.emit_event(sess.id, "tool_result", {"name": "search", "status": "success", "text": "noise"})
        seq = s.emit_event(sess.id, "user_message", {"text": f"msg-{i}", "has_image": False})
        assert seq is not None
        display_seqs.append(seq)
    s.emit_event(sess.id, "expert_report", {"expert": "KnowledgeAgent", "task": "t", "text": "r"})
    last_raw_seq = s.emit_event(sess.id, "turn_abandoned", {"reason": "process_restart", "event_seq": 1})
    assert last_raw_seq is not None

    # 直接验证 EventPage 的 latest_seq 包含非展示事件在内
    page0 = s.get_events_before(sess.id, limit=2, types=("user_message",))
    assert page0.latest_seq == last_raw_seq
    assert page0.has_more is True
    assert [ev.seq for ev in page0.events] == display_seqs[-2:]
    page_empty = s.get_events_before(sess.id, before_seq=1, limit=10, types=("user_message",))
    assert page_empty.events == [] and page_empty.has_more is False and page_empty.latest_seq == last_raw_seq

    async with _client(app, token=token_a) as client:
        r1 = await client.get(f"/api/sessions/{sess.id}/messages?limit=2")
        assert r1.status_code == 200 and r1.headers.get("cache-control") == "no-store"
        b1 = r1.json()
        p1 = MessageListResponse.model_validate(b1)
        assert "latest_seq" not in b1
        assert [m.seq for m in p1.messages] == display_seqs[3:5]
        assert p1.has_more is True and p1.next_before_seq == display_seqs[3]

        r2 = await client.get(f"/api/sessions/{sess.id}/messages?before_seq={p1.next_before_seq}&limit=2")
        p2 = MessageListResponse.model_validate(r2.json())
        assert [m.seq for m in p2.messages] == display_seqs[1:3]
        assert p2.has_more is True and p2.next_before_seq == display_seqs[1]

        r3 = await client.get(f"/api/sessions/{sess.id}/messages?before_seq={p2.next_before_seq}&limit=2")
        p3 = MessageListResponse.model_validate(r3.json())
        assert [m.seq for m in p3.messages] == display_seqs[0:1]
        assert p3.has_more is False and p3.next_before_seq is None

        r_edge = await client.get(f"/api/sessions/{sess.id}/messages?before_seq=1&limit=10")
        p_edge = MessageListResponse.model_validate(r_edge.json())
        assert p_edge.messages == [] and p_edge.has_more is False and p_edge.next_before_seq is None

        r_zero = await client.get(f"/api/sessions/{sess.id}/messages?limit=0")
        assert len(r_zero.json()["messages"]) == 1

    # 校验 limit 上限 200
    sess_big = s.create_session("大分页", user_id=MEMBER_A_OID)
    for i in range(205):
        s.emit_event(sess_big.id, "user_message", {"text": f"m{i}", "has_image": False})
    async with _client(app, token=token_a) as client:
        r_big = await client.get(f"/api/sessions/{sess_big.id}/messages?limit=999")
        p_big = MessageListResponse.model_validate(r_big.json())
        assert len(p_big.messages) == 200 and p_big.has_more is True


async def test_messages_all_event_mappings_and_redaction(web_env, monkeypatch):
    _w, s = web_env
    monkeypatch.setattr(config, "AGENT_TURN_TIMEOUT_SECONDS", 180)
    app = _web_app.build_app()
    token_a = _issue_token(MEMBER_A_OID)
    sess = s.create_session("映射测试", user_id=MEMBER_A_OID)

    s.emit_event(sess.id, "user_message", {"text": "看图", "has_image": True, "image_count": 2})
    s.emit_event(
        sess.id,
        "assistant_message",
        {"text": "第一行\n第二行", "image_count": 2, "file_names": ["report.pdf", "   "]},
    )
    s.emit_event(sess.id, "scheduled_push", {"job_id": "j1", "title": "早报", "text": "起床\n喝水"})
    for reason in TURN_FAILED_REASONS:
        s.emit_event(sess.id, "turn_failed", {"reason": reason, "detail": "SECRET_STACK_TRACE"})
    s.emit_event(sess.id, "turn_failed", {"reason": "future_oops", "detail": "SECRET_STACK_TRACE"})
    s.emit_event(sess.id, "session_reset", {})
    s.emit_event(
        sess.id,
        session_store.EVENT_FILE_UPLOADED,
        {"name": "notes.csv", "path": "/srv/secret/foo.csv", "size": 512, "role": "member", "gen": 1},
    )
    s.emit_event(sess.id, "approval_request", {"text": "确认执行？"})
    s.emit_event(sess.id, "turn_abandoned", {"reason": "process_restart", "event_seq": 1})

    async with _client(app, token=token_a) as client:
        r = await client.get(f"/api/sessions/{sess.id}/messages?limit=50")
        assert r.status_code == 200
        body = r.json()
        parsed = MessageListResponse.model_validate(body)

    keys = _collect_dict_keys(body)
    assert {"raw_id", "user_id", "detail", "path", "started_at", "archived_at"}.isdisjoint(keys)
    raw = r.text
    for secret in (MEMBER_A_OID, OWNER_OID, "SECRET_STACK_TRACE", "/srv/secret/foo.csv"):
        assert secret not in raw

    by_type = {}
    for m in parsed.messages:
        by_type.setdefault(m.type, []).append(m)
    assert set(by_type) == {
        "user_message",
        "assistant_message",
        "scheduled_push",
        "turn_failed",
        "session_reset",
        "file_uploaded",
        "approval_request",
    }

    u = by_type["user_message"][0]
    assert u.role == "user"
    assert u.parts[0].model_dump() == {"type": "text", "text": "看图", "format": "plain"}
    assert u.parts[1].model_dump() == {
        "type": "image",
        "artifact_id": None,
        "count": 2,
        "qq_only": False,
        "alt": "用户上传图片",
    }

    a = by_type["assistant_message"][0]
    assert a.role == "assistant"
    assert a.parts[0].model_dump() == {"type": "text", "text": "第一行\n第二行", "format": "markdown"}
    assert a.parts[1].model_dump() == {
        "type": "image",
        "artifact_id": None,
        "count": 2,
        "qq_only": True,
        "alt": "仅 QQ 可见",
    }
    assert len(a.parts) == 3  # 空白文件名被跳过
    assert a.parts[2].model_dump() == {
        "type": "file",
        "name": "report.pdf",
        "size": None,
        "mime": None,
        "artifact_id": None,
        "qq_only": True,
        "direction": "download",
    }

    sp = by_type["scheduled_push"][0]
    assert sp.role == "assistant" and sp.origin == "scheduled" and sp.title == "早报"
    assert sp.parts[0].model_dump() == {"type": "text", "text": "起床\n喝水", "format": "markdown"}

    fails = by_type["turn_failed"]
    assert len(fails) == len(TURN_FAILED_REASONS) + 1
    for m, reason in zip(fails[:-1], TURN_FAILED_REASONS, strict=True):
        expected = (
            "这次处理超过 3 分钟还没完成，我先停下了，可以换个说法或拆成几步再试。"
            if reason == "timeout"
            else TURN_FAILED_TEXT_MAP[reason]
        )
        assert m.reason == reason and m.parts[0].text == expected and m.parts[0].format == "plain"
    assert fails[-1].reason is None and fails[-1].parts[0].text == TURN_FAILED_FALLBACK_TEXT

    assert by_type["session_reset"][0].parts[0].text == "上下文已重置"
    assert by_type["file_uploaded"][0].parts[0].model_dump() == {
        "type": "file",
        "name": "notes.csv",
        "size": 512,
        "mime": None,
        "artifact_id": None,
        "qq_only": False,
        "direction": "upload",
    }
    assert by_type["approval_request"][0].parts[0].model_dump() == {
        "type": "text",
        "text": "确认执行？",
        "format": "markdown",
    }


async def test_cross_user_and_archived_return_uniform_404(web_env):
    _w, s = web_env
    app = _web_app.build_app()
    token_a = _issue_token(MEMBER_A_OID)
    other = s.create_session("他人", user_id=MEMBER_B_OID)
    s.emit_event(other.id, "user_message", {"text": "secret"})
    archived = s.create_session("归档", user_id=MEMBER_A_OID)
    s.emit_event(archived.id, "user_message", {"text": "old"})
    assert s.archive_session(archived.id, user_id=MEMBER_A_OID)

    async with _client(app, token=token_a) as client:
        for suffix in ("messages", "export"):
            bodies = set()
            for sid in (other.id, archived.id, "nonexistent-session-id"):
                r = await client.get(f"/api/sessions/{sid}/{suffix}")
                assert r.status_code == 404 and r.headers.get("cache-control") == "no-store"
                bodies.add(r.text)
            assert len(bodies) == 1


async def test_export_headers_empty_404_and_too_large_413(web_env, monkeypatch):
    _w, s = web_env
    app = _web_app.build_app()
    token_a = _issue_token(MEMBER_A_OID)

    # 1. 空会话 / 仅 session_reset -> 404
    empty = s.create_session("空", user_id=MEMBER_A_OID)
    reset_only = s.create_session("仅重置", user_id=MEMBER_A_OID)
    s.emit_event(reset_only.id, "session_reset", {})

    # 2. 正常导出
    sess = s.create_session("苹果怎么做", user_id=MEMBER_A_OID)
    s.emit_event(sess.id, "user_message", {"text": "你好", "has_image": False})
    s.emit_event(sess.id, "tool_call", {"calls": [{"name": "secret_tool", "args": "INTERNAL"}]})
    s.emit_event(
        sess.id,
        session_store.EVENT_FILE_UPLOADED,
        {"name": "doc.txt", "path": "/srv/secret/doc.txt", "size": 12, "role": "member", "gen": 1},
    )
    s.emit_event(sess.id, "assistant_message", {"text": "答复内容", "image_count": 0})
    expected_name = session_log.make_export_filename(s.get_session(sess.id, user_id=MEMBER_A_OID))

    async with _client(app, token=token_a) as client:
        for sid in (empty.id, reset_only.id):
            r404 = await client.get(f"/api/sessions/{sid}/export")
            assert r404.status_code == 404 and r404.headers.get("cache-control") == "no-store"

        r = await client.get(f"/api/sessions/{sess.id}/export")
        assert r.status_code == 200
        assert r.headers.get("content-type") == "text/markdown; charset=utf-8"
        assert r.headers.get("x-content-type-options") == "nosniff"
        assert r.headers.get("cache-control") == "no-store"
        cd = r.headers.get("content-disposition", "")
        prefix = "attachment; filename*=UTF-8''"
        assert cd.startswith(prefix), cd
        assert unquote(cd[len(prefix) :]) == expected_name
        assert "你好" in r.text and "答复内容" in r.text
        assert "/srv/secret/doc.txt" not in r.text and "secret_tool" not in r.text

        # 3. 超过 SESSION_EXPORT_MAX_BYTES -> 413
        monkeypatch.setattr(config, "SESSION_EXPORT_MAX_BYTES", 64)
        r413 = await client.get(f"/api/sessions/{sess.id}/export")
        assert r413.status_code == 413
        assert r413.json()["error"] == "payload_too_large"
        assert r413.headers.get("cache-control") == "no-store"
