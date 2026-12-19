"""TEMPORARY: Step 2 SSE smoke — 临时 /api/sse-smoke 隧道冒烟端点单测（验收后整块删除）。"""

import asyncio

import httpx
import pytest
from fastapi import FastAPI

from app import config
from app.infra import session_store, web_store
from app.infra.session_store import SessionStore
from app.infra.web_store import WebStore
from app.services import web_auth
from app.utils.identity import resolve_platform_user
from plugins import _web_app

OWNER_OID = "OWNEROPENID00001"
MEMBER_OID = "MEMBEROPENID0001"
HOST = "bot.example.test"


@pytest.fixture
def web_stores(tmp_path, monkeypatch):
    w = WebStore(str(tmp_path / "web.db"))
    s = SessionStore(str(tmp_path / "sessions.db"))
    web_store.set_web_store(w)
    session_store.set_store(s)
    monkeypatch.setattr(config, "OWNER_USER_IDS", frozenset({OWNER_OID}))
    monkeypatch.setattr(config, "DEPLOY_MODE", "cloud")
    monkeypatch.setattr(config, "WEB_ENABLED", True)
    monkeypatch.setattr(config, "WEB_COOKIE_SECURE", True)
    monkeypatch.setattr(config, "WEB_TRUST_PROXY", False)
    try:
        yield w, s
    finally:
        web_store.set_web_store(None)
        session_store.set_store(None)
        w.close()
        s.close()


def _login(raw_id: str) -> str:
    code = web_auth.issue_login_code(raw_id)
    result = web_auth.redeem_login_code(code)
    assert result is not None
    return result.token


async def _collect_sse_prefix(
    app: FastAPI,
    *,
    token: str | None = None,
    last_event_id: str | None = None,
    stop_after_substring: str | None = None,
    timeout: float = 2.0,
) -> tuple[int, dict[str, str], str]:
    """直接驱动 ASGI 流读取响应头与前若干块 SSE 输出，避免 httpx.ASGITransport 缓冲无限流。"""
    headers: list[tuple[bytes, bytes]] = [(b"host", HOST.encode("latin-1"))]
    if token is not None:
        cookie = f"{_web_app.cookie_name()}={token}"
        headers.append((b"cookie", cookie.encode("latin-1")))
    if last_event_id is not None:
        headers.append((b"last-event-id", last_event_id.encode("latin-1")))

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "GET",
        "scheme": "https",
        "path": "/api/sse-smoke",
        "raw_path": b"/api/sse-smoke",
        "query_string": b"",
        "headers": headers,
        "client": ("127.0.0.1", 50000),
        "server": (HOST, 443),
    }

    sent_request = False
    disconnect_event = asyncio.Event()
    chunks: asyncio.Queue[bytes | None] = asyncio.Queue()
    start_info: dict[str, object] = {}

    async def receive():
        nonlocal sent_request
        if not sent_request:
            sent_request = True
            return {"type": "http.request", "body": b"", "more_body": False}
        await disconnect_event.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        msg_type = message["type"]
        if msg_type == "http.response.start":
            start_info["status"] = message["status"]
            start_info["headers"] = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in message["headers"]}
        elif msg_type == "http.response.body":
            body = message.get("body", b"")
            if body:
                await chunks.put(body)
            if not message.get("more_body", False):
                await chunks.put(None)

    task = asyncio.create_task(app(scope, receive, send))
    buf = ""
    try:
        while True:
            chunk = await asyncio.wait_for(chunks.get(), timeout=timeout)
            if chunk is None:
                break
            buf += chunk.decode("utf-8")
            if stop_after_substring is not None and stop_after_substring in buf:
                break
    finally:
        disconnect_event.set()
        try:
            await asyncio.wait_for(task, timeout=1.0)
        except TimeoutError:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

    return int(start_info["status"]), start_info["headers"], buf  # type: ignore[arg-type, return-value]


async def test_sse_smoke_auth_required(web_stores):
    _w, s = web_stores
    app = _web_app.build_app(sse_smoke_ping_interval=0.02, sse_smoke_tick_interval=0.05)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app, client=("127.0.0.1", 50000)),
        base_url=f"https://{HOST}",
    ) as client:
        # 未登录 -> 401
        r_unauth = await client.get("/api/sse-smoke")
        assert r_unauth.status_code == 401
        assert r_unauth.headers.get("cache-control") == "no-store"

        # 被封禁成员 -> 403
        token = _login(MEMBER_OID)
        identity = resolve_platform_user(MEMBER_OID)
        s.touch_user(identity.user_id)
        s.set_user_blocked(identity.user_id, True)
        client.cookies.set(_web_app.cookie_name(), token)
        r_forbidden = await client.get("/api/sse-smoke")
        assert r_forbidden.status_code == 403
        assert r_forbidden.headers.get("cache-control") == "no-store"


async def test_sse_smoke_headers_retry_ping_and_tick(web_stores):
    token = _login(OWNER_OID)
    app = _web_app.build_app(sse_smoke_ping_interval=0.02, sse_smoke_tick_interval=0.06)

    status, headers, body = await _collect_sse_prefix(
        app,
        token=token,
        stop_after_substring='data: {"n": 1}\n\n',
    )
    assert status == 200
    assert "text/event-stream" in headers.get("content-type", "")
    assert headers.get("cache-control") == "no-cache, no-transform"
    assert headers.get("x-accel-buffering") == "no"
    assert headers.get("x-content-type-options") == "nosniff"
    assert "content-encoding" not in headers

    assert body.startswith("retry: 3000\n\n"), repr(body)
    assert ": ping\n\n" in body, repr(body)
    assert 'id: 1\nevent: tick\ndata: {"n": 1}\n\n' in body, repr(body)

    # 绝不携带任何用户信息、role 或 token
    for forbidden in (OWNER_OID, "owner", "member", token):
        assert forbidden not in body


async def test_sse_smoke_resume_from_last_event_id(web_stores):
    token = _login(OWNER_OID)
    app = _web_app.build_app(sse_smoke_ping_interval=0.02, sse_smoke_tick_interval=0.05)

    status, _headers, body = await _collect_sse_prefix(
        app,
        token=token,
        last_event_id="5",
        stop_after_substring='data: {"n": 6}\n\n',
    )
    assert status == 200
    assert body.startswith("retry: 3000\n\n"), repr(body)
    assert 'id: 6\nevent: tick\ndata: {"n": 6}\n\n' in body, repr(body)


@pytest.mark.parametrize("bad_id", ["abc", "-3", "   "])
async def test_sse_smoke_invalid_last_event_id_defaults_to_zero(web_stores, bad_id: str):
    token = _login(OWNER_OID)
    app = _web_app.build_app(sse_smoke_ping_interval=0.02, sse_smoke_tick_interval=0.05)

    status, _headers, body = await _collect_sse_prefix(
        app,
        token=token,
        last_event_id=bad_id,
        stop_after_substring='data: {"n": 1}\n\n',
    )
    assert status == 200
    assert 'id: 1\nevent: tick\ndata: {"n": 1}\n\n' in body, repr(body)
