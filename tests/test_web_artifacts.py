"""网页产物存储（web_artifacts）、魔数嗅探、TTL/LRU 清理与回合作业钩子单测（原生 pytest，共享道）。"""

import ast
import asyncio
import base64
import contextvars
import inspect
import json
import os
import sqlite3
import time
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI
from langchain_core.messages import AIMessage, HumanMessage
from PIL import Image

from app import config
from app.infra import session_store, web_store
from app.infra.session_store import SessionStore
from app.infra.web_store import ARTIFACT_TTL_SECONDS, WebStore, is_valid_artifact_id
from app.memory import extractor, injector
from app.runtime import image_stash, outbox, progress
from app.services import chat_commands, chat_round, chat_service, web_auth, web_chat, web_hub
from app.services.chat_types import ChatReply, OutgoingFile, _TurnHandle
from app.services.web_contract import ArtifactEvent, MessageListResponse, SendMessageResponse
from app.utils.images import sniff_safe_image_mime
from plugins import _web_app

ROOT = Path(__file__).resolve().parent.parent
OWNER_OID = "OWNEROPENID00001"
MEMBER_A_OID = "MEMBEROPENID0001"
MEMBER_B_OID = "MEMBEROPENID0002"
HOST = "bot.example.test"
HTTPS_ORIGIN = f"https://{HOST}"


def _make_image_bytes(fmt: str, size: tuple[int, int] = (8, 8), color: tuple[int, int, int] = (40, 120, 200)) -> bytes:
    buf = BytesIO()
    Image.new("RGB", size, color).save(buf, format=fmt)
    return buf.getvalue()


PNG_BYTES = _make_image_bytes("PNG")
JPEG_BYTES = _make_image_bytes("JPEG")
GIF_BYTES = _make_image_bytes("GIF")
WEBP_BYTES = _make_image_bytes("WEBP")
SVG_BYTES = b'<svg xmlns="http://www.w3.org/2000/svg"><script>alert(1)</script></svg>'
HTML_BYTES = b"<!doctype html><html><body><script>alert(1)</script></body></html>"
PDF_BYTES = b"%PDF-1.4\n1 0 obj<<>>endobj\n"


class _FakeAgent:
    def __init__(self, messages):
        self._messages = messages

    async def aget_state(self, _cfg):
        return SimpleNamespace(values={"messages": self._messages}, tasks=())

    async def ainvoke(self, _payload, _cfg):
        return {"messages": self._messages}


def test_sniff_safe_image_mime_strict():
    assert sniff_safe_image_mime(PNG_BYTES) == "image/png"
    assert sniff_safe_image_mime(JPEG_BYTES) == "image/jpeg"
    assert sniff_safe_image_mime(GIF_BYTES) == "image/gif"
    assert sniff_safe_image_mime(b"GIF87a\x01\x00\x01\x00") == "image/gif"
    assert sniff_safe_image_mime(WEBP_BYTES) == "image/webp"

    for bad in (
        b"",
        b"\x89PNG",
        b"\xff\xd8",
        b"GIF8",
        b"RIFF\x00\x00\x00\x00AVI ",
        SVG_BYTES,
        HTML_BYTES,
        PDF_BYTES,
        b"not an image at all",
    ):
        assert sniff_safe_image_mime(bad) is None


def test_web_store_migrates_v1_to_v2_and_isolates_artifacts_dir(tmp_path):
    db_path = tmp_path / "web.db"
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE login_codes (
            code_hash TEXT PRIMARY KEY,
            platform TEXT NOT NULL,
            raw_id TEXT NOT NULL,
            created_at REAL NOT NULL,
            expires_at REAL NOT NULL,
            used_at REAL
        );
        CREATE TABLE web_sessions (
            token_hash TEXT PRIMARY KEY,
            platform TEXT NOT NULL,
            raw_id TEXT NOT NULL,
            created_at REAL NOT NULL,
            expires_at REAL NOT NULL
        );
        CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT);
        INSERT INTO meta(key, value) VALUES ('schema_version', '1');
        INSERT INTO web_sessions(token_hash, platform, raw_id, created_at, expires_at)
        VALUES ('tokhash', 'qq', '12345678', 100.0, 200.0);
        """
    )
    conn.commit()
    conn.close()

    store = WebStore(str(db_path))
    try:
        assert store.schema_version() == 2
        assert store.artifacts_dir == db_path.parent / "web_artifacts"
        sess = store.get_session("tokhash")
        assert sess is not None and sess.raw_id == "12345678"
        art = store.save_artifact(
            user_id="owner",
            session_id="sess1",
            kind="image",
            name="../../evil?.png",
            mime="image/png",
            data=PNG_BYTES,
            now=1000.0,
        )
        assert is_valid_artifact_id(art.artifact_id)
        assert "/" not in art.name and "\\" not in art.name and ".." not in art.name
        disk_path = store.artifacts_dir / art.artifact_id
        assert disk_path.is_file()
        assert "." not in disk_path.name
        assert store.read_artifact_bytes(art.artifact_id) == PNG_BYTES
        assert store.get_artifact(art.artifact_id) == art
        assert store.bind_artifact_event_seq([art.artifact_id], 7) == 1
        updated = store.get_artifact(art.artifact_id)
        assert updated is not None and updated.event_seq == 7
        assert store.artifact_quota_state(now=1001.0) == (0, len(PNG_BYTES))
    finally:
        store.close()


def test_web_store_rejects_traversal_and_symlink(tmp_path):
    store = WebStore(str(tmp_path / "web.db"))
    try:
        for bad_id in ("../web.db", "abc", "Z" * 32, "a" * 31, "a" * 32 + ".png", ""):
            assert not is_valid_artifact_id(bad_id)
            assert store.get_artifact(bad_id) is None
            assert store.read_artifact_bytes(bad_id) is None

        store.artifacts_dir.mkdir(parents=True, exist_ok=True)
        outside = tmp_path / "secret.txt"
        outside.write_bytes(b"SECRET")
        link_id = "0" * 32
        link_path = store.artifacts_dir / link_id
        try:
            os.symlink(outside, link_path)
        except (OSError, NotImplementedError):
            pytest.skip("当前环境不支持创建符号链接")
        assert store.read_artifact_bytes(link_id) is None
        store.cleanup_artifacts(now=time.time())
        assert outside.read_bytes() == b"SECRET"
    finally:
        store.close()


def test_web_store_ttl_lru_and_orphan_cleanup(tmp_path):
    store = WebStore(str(tmp_path / "web.db"))
    try:
        base = 1_700_000_000.0
        old_exp = store.save_artifact(
            user_id="owner",
            session_id="s1",
            kind="file",
            name="expired.bin",
            mime="application/octet-stream",
            data=b"1" * 100,
            now=base - ARTIFACT_TTL_SECONDS - 10,
        )
        a = store.save_artifact(
            user_id="owner",
            session_id="s1",
            kind="file",
            name="a.bin",
            mime="application/octet-stream",
            data=b"a" * 100,
            now=base,
        )
        b = store.save_artifact(
            user_id="owner",
            session_id="s1",
            kind="file",
            name="b.bin",
            mime="application/octet-stream",
            data=b"b" * 100,
            now=base + 10,
        )
        c = store.save_artifact(
            user_id="owner",
            session_id="s1",
            kind="file",
            name="c.bin",
            mime="application/octet-stream",
            data=b"c" * 100,
            now=base + 20,
        )
        # 访问 a，使其比 b 更新，LRU 应先淘汰 b
        assert store.touch_artifact_access(a.artifact_id, now=base + 30)

        # 缺失实体文件的孤儿 DB 行
        missing = store.save_artifact(
            user_id="owner",
            session_id="s1",
            kind="file",
            name="missing.bin",
            mime="application/octet-stream",
            data=b"m" * 50,
            now=base + 25,
        )
        (store.artifacts_dir / missing.artifact_id).unlink()

        # 磁盘孤儿产物文件 + 新建/陈旧 .tmp_ 文件
        orphan_file = store.artifacts_dir / ("f" * 32)
        orphan_file.write_bytes(b"orphan")
        stale_tmp = store.artifacts_dir / ".tmp_stale"
        stale_tmp.write_bytes(b"stale")
        os.utime(stale_tmp, (base - 7200, base - 7200))
        fresh_tmp = store.artifacts_dir / ".tmp_fresh"
        fresh_tmp.write_bytes(b"fresh")
        os.utime(fresh_tmp, (base, base))

        # 配额 200 B：先删 expired，再删孤儿（missing DB 行 + orphan_file + stale_tmp），最后 LRU 淘汰 b，保留 a 和 c
        expired_rm, lru_rm, orphan_rm = store.cleanup_artifacts(now=base + 40, max_total_bytes=200)
        assert expired_rm == 1
        assert lru_rm == 1
        assert orphan_rm == 3

        assert store.get_artifact(old_exp.artifact_id) is None
        assert not (store.artifacts_dir / old_exp.artifact_id).exists()
        assert store.get_artifact(missing.artifact_id) is None
        assert not orphan_file.exists()
        assert not stale_tmp.exists()
        assert fresh_tmp.exists()
        assert store.get_artifact(b.artifact_id) is None
        assert not (store.artifacts_dir / b.artifact_id).exists()
        assert store.get_artifact(a.artifact_id) is not None
        assert store.get_artifact(c.artifact_id) is not None
        assert store.artifact_quota_state(now=base + 40) == (0, 200)
    finally:
        store.close()


async def test_web_hub_emit_artifact_scoped_to_session():
    web_hub.reset_hub()
    hub = web_hub.get_hub()
    sub_a = hub.subscribe("u1", "s1")
    sub_b = hub.subscribe("u1", "s2")
    sub_other = hub.subscribe("u2", "s1")
    try:
        aid = "a" * 32
        hub.emit_artifact("u1", "s1", artifact_id=aid, kind="image", name="plot.png", mime="image/png", size=128)
        item = sub_a.queue.get_nowait()
        assert item is not None and item.event == "artifact"
        parsed = ArtifactEvent.model_validate(item.data)
        assert parsed.artifact_id == aid and parsed.kind == "image" and parsed.name == "plot.png"
        assert sub_b.queue.empty()
        assert sub_other.queue.empty()
    finally:
        web_hub.reset_hub()


def test_finalize_round_artifact_sink_only_affects_web_turns(tmp_path):
    s = SessionStore(str(tmp_path / "sessions.db"))
    w = WebStore(str(tmp_path / "web.db"))
    session_store.set_store(s)
    web_store.set_web_store(w)
    try:
        sid = s.create_session("demo", user_id="owner").id
        agent = _FakeAgent([HumanMessage(content="hi"), AIMessage(content="done")])

        # 1) 非网页回合：不写 origin、不写 artifacts、不调用 sink
        def run_qq():
            outbox.begin()
            outbox.push({"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AAAA"}})
            return asyncio.run(chat_round._finalize_round(sid, "owner", agent, {}, time.perf_counter(), None))

        reply_qq = contextvars.Context().run(run_qq)
        assert reply_qq.persisted is True
        qq_payload = s.get_events(sid, limit=10, types=["assistant_message"])[-1].payload
        assert qq_payload == {"text": "done", "image_count": 1}

        # 2) 网页回合：sink 在 emit_event 之前落盘并把描述符写入 payload["artifacts"]，随后回填 event_seq
        bound: list[tuple[list[str], int]] = []

        class _Sink:
            async def save_outputs(self, session_id, user_id, round_images, round_files):
                assert session_id == sid and user_id == "owner"
                assert len(round_images) == 1 and len(round_files) == 1
                saved = w.save_artifact(
                    user_id=user_id,
                    session_id=session_id,
                    kind="file",
                    name=round_files[0]["name"],
                    mime="application/octet-stream",
                    data=round_files[0]["data"],
                )
                return [
                    {
                        "artifact_id": saved.artifact_id,
                        "kind": "file",
                        "name": saved.name,
                        "mime": saved.mime,
                        "size": saved.size,
                    }
                ]

            async def bind_seq(self, artifact_ids, event_seq):
                bound.append((artifact_ids, event_seq))
                w.bind_artifact_event_seq(artifact_ids, event_seq)

        def run_web():
            outbox.begin()
            outbox.push({"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AAAA"}})
            outbox.push_file({"name": "out.pdf", "data": PDF_BYTES, "mime": "application/pdf"})
            t_src = chat_service.bind_turn_source("web")
            t_sink = chat_service.bind_artifact_sink(_Sink())
            try:
                return asyncio.run(chat_round._finalize_round(sid, "owner", agent, {}, time.perf_counter(), None))
            finally:
                chat_service.reset_artifact_sink(t_sink)
                chat_service.reset_turn_source(t_src)

        reply_web = contextvars.Context().run(run_web)
        assert reply_web.persisted is True
        web_ev = s.get_events(sid, limit=10, types=["assistant_message"])[-1]
        assert web_ev.payload["origin"] == "web"
        assert len(web_ev.payload["artifacts"]) == 1
        aid = web_ev.payload["artifacts"][0]["artifact_id"]
        assert bound == [([aid], web_ev.seq)]
        stored = w.get_artifact(aid)
        assert stored is not None and stored.event_seq == web_ev.seq
        assert w.read_artifact_bytes(aid) == PDF_BYTES
    finally:
        session_store.close_store()
        web_store.close_web_store()
        s.close()
        w.close()


# ── Part 2: 下载安全头、网页产物闭环、流式上传 413 与静态守卫 ─────────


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
        for t in list(web_chat._background_tasks):
            t.cancel()
        web_chat.reset_runtime_state()
        chat_service.chat_state._user_locks.clear()
        chat_service.chat_state._user_locks.update(saved_locks)
        chat_service.chat_state._current_turns.clear()
        chat_service.chat_state._current_turns.update(saved_turns)
        web_store.close_web_store()
        session_store.close_store()
        w.close()
        s.close()


def _login_cookie(oid: str) -> dict[str, str]:
    code = web_auth.issue_login_code(oid)
    assert code is not None
    result = web_auth.redeem_login_code(code)
    assert result is not None
    return {_web_app.cookie_name(): result.token}


def _client(app: FastAPI, cookies: dict[str, str] | None = None) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url=HTTPS_ORIGIN,
        cookies=cookies or {},
    )


def _csrf_headers(origin: str | None = HTTPS_ORIGIN) -> dict[str, str]:
    headers = {"Host": HOST}
    if origin is not None:
        headers["Origin"] = origin
    return headers


def _build_multipart_body(
    boundary: str,
    fields: list[tuple[str, str]],
    files: list[tuple[str, str, str, bytes]],
) -> bytes:
    chunks: list[bytes] = []
    for name, value in fields:
        chunks.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode())
    for field_name, filename, content_type, data in files:
        header = (
            f'--{boundary}\r\nContent-Disposition: form-data; name="{field_name}"; filename="{filename}"\r\n'
            f"Content-Type: {content_type}\r\n\r\n"
        ).encode()
        chunks.append(header + data + b"\r\n")
    chunks.append(f"--{boundary}--\r\n".encode())
    return b"".join(chunks)


async def _raw_asgi_post(
    app: FastAPI,
    path: str,
    headers: list[tuple[bytes, bytes]],
    chunks: list[bytes],
) -> tuple[int, dict[str, str], bytes, int]:
    """直接驱动 ASGI send/receive 以验证缺失或伪造 Content-Length 时服务端是否在读完前即中断返 413。"""
    sent_index = 0
    status_code = 0
    resp_headers: dict[str, str] = {}
    body_parts: list[bytes] = []

    async def receive():
        nonlocal sent_index
        if sent_index < len(chunks):
            data = chunks[sent_index]
            sent_index += 1
            return {"type": "http.request", "body": data, "more_body": sent_index < len(chunks)}
        return {"type": "http.disconnect"}

    async def send(message):
        nonlocal status_code
        if message["type"] == "http.response.start":
            status_code = int(message["status"])
            for k, v in message.get("headers", []):
                resp_headers[k.decode("latin1").lower()] = v.decode("latin1")
        elif message["type"] == "http.response.body":
            body_parts.append(message.get("body", b""))

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "https",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": b"",
        "headers": headers,
        "client": ("127.0.0.1", 12345),
        "server": (HOST, 443),
    }
    await app(scope, receive, send)
    return status_code, resp_headers, b"".join(body_parts), sent_index


async def test_file_download_auth_ownership_archive_and_magic_headers(web_env, monkeypatch):
    w, s = web_env
    owner_uid = "owner"
    member_uid = MEMBER_A_OID
    s_owner = s.create_session("owner-sess", user_id=owner_uid)
    s_archived = s.create_session("arch-sess", user_id=owner_uid)
    s.archive_session(s_archived.id, user_id=owner_uid)
    s_member = s.create_session("member-sess", user_id=member_uid)

    img_png = w.save_artifact(
        user_id=owner_uid, session_id=s_owner.id, kind="image", name="ok.png", mime="image/png", data=PNG_BYTES
    )
    img_jpg = w.save_artifact(
        user_id=owner_uid, session_id=s_owner.id, kind="image", name="ok.jpg", mime="image/jpeg", data=JPEG_BYTES
    )
    img_gif = w.save_artifact(
        user_id=owner_uid, session_id=s_owner.id, kind="image", name="ok.gif", mime="image/gif", data=GIF_BYTES
    )
    img_webp = w.save_artifact(
        user_id=owner_uid, session_id=s_owner.id, kind="image", name="ok.webp", mime="image/webp", data=WEBP_BYTES
    )
    # 故意伪装 DB MIME 与扩展名，验证下载时按真实魔数强制 attachment + octet-stream
    fake_png = w.save_artifact(
        user_id=owner_uid, session_id=s_owner.id, kind="image", name="evil.png", mime="image/png", data=HTML_BYTES
    )
    svg_art = w.save_artifact(
        user_id=owner_uid, session_id=s_owner.id, kind="file", name="xss.svg", mime="image/svg+xml", data=SVG_BYTES
    )
    pdf_art = w.save_artifact(
        user_id=owner_uid, session_id=s_owner.id, kind="file", name="报告.pdf", mime="application/pdf", data=PDF_BYTES
    )
    arch_art = w.save_artifact(
        user_id=owner_uid, session_id=s_archived.id, kind="image", name="old.png", mime="image/png", data=PNG_BYTES
    )
    expired_art = w.save_artifact(
        user_id=owner_uid,
        session_id=s_owner.id,
        kind="image",
        name="exp.png",
        mime="image/png",
        data=PNG_BYTES,
        now=time.time() - ARTIFACT_TTL_SECONDS - 5,
    )
    missing_art = w.save_artifact(
        user_id=owner_uid, session_id=s_owner.id, kind="image", name="gone.png", mime="image/png", data=PNG_BYTES
    )
    (w.artifacts_dir / missing_art.artifact_id).unlink()
    member_art = w.save_artifact(
        user_id=member_uid, session_id=s_member.id, kind="image", name="m.png", mime="image/png", data=PNG_BYTES
    )

    app = _web_app.build_app()
    owner_cookies = _login_cookie(OWNER_OID)
    member_cookies = _login_cookie(MEMBER_A_OID)

    async with _client(app) as anon:
        assert (await anon.get(f"/api/files/{img_png.artifact_id}")).status_code == 401

    s.touch_user(member_uid)
    s.set_user_blocked(member_uid, True)
    async with _client(app, member_cookies) as blocked:
        assert (await blocked.get(f"/api/files/{member_art.artifact_id}")).status_code == 403
    s.set_user_blocked(member_uid, False)

    monkeypatch.setattr(chat_service.chat_state, "_initialized", False)
    async with _client(app, owner_cookies) as not_ready:
        r = await not_ready.get(f"/api/files/{img_png.artifact_id}")
        assert r.status_code == 503 and r.json()["error"] == "not_ready"
    monkeypatch.setattr(chat_service.chat_state, "_initialized", True)

    async with _client(app, owner_cookies) as c:
        # 合法四种图片允许 inline，且均带 sandbox CSP + nosniff + no-store
        for art, expected_mime, expected_bytes in (
            (img_png, "image/png", PNG_BYTES),
            (img_jpg, "image/jpeg", JPEG_BYTES),
            (img_gif, "image/gif", GIF_BYTES),
            (img_webp, "image/webp", WEBP_BYTES),
        ):
            r = await c.get(f"/api/files/{art.artifact_id}")
            assert r.status_code == 200
            assert r.content == expected_bytes
            assert r.headers["content-type"] == expected_mime
            assert r.headers["content-disposition"].startswith("inline; filename*=UTF-8''")
            assert r.headers["content-security-policy"] == "sandbox"
            assert r.headers["x-content-type-options"] == "nosniff"
            assert r.headers["cache-control"] == "no-store"

        # SVG / HTML / PDF / 假 PNG 一律强制 attachment + application/octet-stream + sandbox + nosniff
        for art, expected_bytes in (
            (fake_png, HTML_BYTES),
            (svg_art, SVG_BYTES),
            (pdf_art, PDF_BYTES),
        ):
            r = await c.get(f"/api/files/{art.artifact_id}")
            assert r.status_code == 200
            assert r.content == expected_bytes
            assert r.headers["content-type"] == "application/octet-stream"
            assert r.headers["content-disposition"].startswith("attachment; filename*=UTF-8''")
            assert r.headers["content-security-policy"] == "sandbox"
            assert r.headers["x-content-type-options"] == "nosniff"
            assert r.headers["cache-control"] == "no-store"

        # 跨用户、归档、过期、缺失文件、非法 ID 统一 404
        for bad in (
            member_art.artifact_id,
            arch_art.artifact_id,
            expired_art.artifact_id,
            missing_art.artifact_id,
            "not-a-valid-id",
            "0" * 32,
        ):
            r = await c.get(f"/api/files/{bad}")
            assert r.status_code == 404 and r.json()["error"] == "not_found"
            assert r.headers["cache-control"] == "no-store"

    # 验证下载刷新 last_accessed_at
    before = w.get_artifact(img_png.artifact_id)
    assert before is not None and before.last_accessed_at >= before.created_at


async def test_web_turn_persists_assistant_artifacts_and_preserves_qq_only(web_env, monkeypatch):
    w, s = web_env
    uid = "owner"
    sess = s.create_session("art-chat", user_id=uid)
    # 预先写入一条 QQ 回合助手消息（无 origin / 无 artifacts）
    s.emit_event(
        sess.id,
        "assistant_message",
        {"text": "QQ 回复", "image_count": 1, "file_count": 1, "file_names": ["qq.pdf"]},
    )

    hub = web_hub.get_hub()
    sub = hub.subscribe(uid, sess.id)
    png_b64 = base64.b64encode(PNG_BYTES).decode("ascii")

    async def fake_process_message(text, image_url=None, identity=None, files=None):
        agent = _FakeAgent([HumanMessage(content=text), AIMessage(content="图表已生成")])
        outbox.begin()
        outbox.push({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{png_b64}"}})
        outbox.push_file({"name": "report.pdf", "data": PDF_BYTES, "mime": "application/pdf"})
        return await chat_round._finalize_round(sess.id, identity.user_id, agent, {}, time.perf_counter(), None)

    monkeypatch.setattr(chat_service, "process_message", fake_process_message)
    app = _web_app.build_app()
    cookies = _login_cookie(OWNER_OID)

    async with _client(app, cookies) as c:
        r = await c.post(
            "/api/messages",
            json={"session_id": sess.id, "client_msg_id": "art-msg-1", "text": "帮我出图"},
            headers=_csrf_headers(),
        )
        assert r.status_code == 202
        for t in list(web_chat._background_tasks):
            await t

        # artifact_sink / turn_source / progress_sink 均已重置
        assert chat_service.chat_state._artifact_sink.get() is None
        assert chat_service.chat_state._turn_source.get() == "chat"
        assert progress.current_sink() is None

        # Hub 收到 2 条 artifact 事件（image + file）
        art_events = []
        while not sub.queue.empty():
            ev = sub.queue.get_nowait()
            if ev is not None and ev.event == "artifact":
                art_events.append(ArtifactEvent.model_validate(ev.data))
        assert {e.kind for e in art_events} == {"image", "file"}

        # 历史接口：QQ 保持 qq_only=True，网页回合带真实 artifact_id 且可下载
        mr = await c.get(f"/api/sessions/{sess.id}/messages")
        assert mr.status_code == 200
        parsed = MessageListResponse.model_validate(mr.json())
        qq_msg, web_msg = parsed.messages[0], parsed.messages[1]
        assert any(p.type == "image" and p.qq_only and p.alt == "仅 QQ 可见" for p in qq_msg.parts)
        assert any(p.type == "file" and p.qq_only for p in qq_msg.parts)

        assert web_msg.origin == "web"
        img_parts = [p for p in web_msg.parts if p.type == "image"]
        file_parts = [p for p in web_msg.parts if p.type == "file"]
        assert len(img_parts) == 1 and img_parts[0].artifact_id and not img_parts[0].qq_only
        assert len(file_parts) == 1 and file_parts[0].artifact_id and not file_parts[0].qq_only

        dl_img = await c.get(f"/api/files/{img_parts[0].artifact_id}")
        assert dl_img.status_code == 200 and dl_img.headers["content-type"] == "image/png"
        assert dl_img.headers["content-disposition"].startswith("inline;")

        dl_pdf = await c.get(f"/api/files/{file_parts[0].artifact_id}")
        assert dl_pdf.status_code == 200 and dl_pdf.headers["content-type"] == "application/octet-stream"
        assert dl_pdf.headers["content-disposition"].startswith("attachment;")
        assert dl_pdf.headers["content-security-policy"] == "sandbox"

        # 网页回合即使落盘失败也不应误标「仅 QQ 可见」
        s.emit_event(
            sess.id,
            "assistant_message",
            {"text": "no-art", "image_count": 1, "origin": "web"},
        )
        sse_msgs = await web_chat.read_new_display_events(sess.id, 0)
        assert sse_msgs[1].parts == web_msg.parts
        assert not any(getattr(p, "qq_only", False) for p in sse_msgs[-1].parts)
        assert w.get_artifact(img_parts[0].artifact_id).event_seq == web_msg.seq


async def test_multipart_upload_security_limits_dedup_and_forwarding(web_env, monkeypatch):
    _, s = web_env
    uid = "owner"
    sess = s.create_session("upload-chat", user_id=uid)
    other_sess = s.create_session("other-chat", user_id=MEMBER_A_OID)
    monkeypatch.setattr(config, "QQ_IMAGE_MAX_PER_MESSAGE", 2)

    received: list[tuple[str, list[str] | None]] = []
    next_reply: dict[str, ChatReply | None] = {"value": ChatReply("ok", [], persisted=True)}

    async def fake_process_message(text, image_url=None, identity=None, files=None):
        received.append((text, list(image_url) if image_url is not None else None))
        return next_reply["value"]

    monkeypatch.setattr(chat_service, "process_message", fake_process_message)
    app = _web_app.build_app(max_upload_bytes=1600, max_image_bytes=700)
    cookies = _login_cookie(OWNER_OID)
    cookie_header = f"{_web_app.cookie_name()}={cookies[_web_app.cookie_name()]}"
    boundary = "----gnk48boundary"

    # 1) 401 / 403 CSRF / 415
    async with _client(app) as anon:
        body = _build_multipart_body(boundary, [("session_id", sess.id), ("client_msg_id", "u0")], [])
        r = await anon.post(
            "/api/messages",
            content=body,
            headers={**_csrf_headers(), "Content-Type": f"multipart/form-data; boundary={boundary}"},
        )
        assert r.status_code == 401

    async with _client(app, cookies) as c:
        body = _build_multipart_body(boundary, [("session_id", sess.id), ("client_msg_id", "u1")], [])
        # 缺失 / null / 跨源 Origin -> 403
        for bad_origin in (None, "null", "https://evil.example"):
            r = await c.post(
                "/api/messages",
                content=body,
                headers={**_csrf_headers(bad_origin), "Content-Type": f"multipart/form-data; boundary={boundary}"},
            )
            assert r.status_code == 403 and r.json()["error"] == "forbidden"
        # 不支持的媒体类型 -> 415
        r = await c.post(
            "/api/messages",
            content=b"hello",
            headers={**_csrf_headers(), "Content-Type": "text/plain"},
        )
        assert r.status_code == 415 and r.json()["error"] == "unsupported_media_type"

        # Content-Length 预检超限 -> 413
        r = await c.post(
            "/api/messages",
            content=b"x" * 1700,
            headers={
                **_csrf_headers(),
                "Content-Type": f"multipart/form-data; boundary={boundary}",
                "Content-Length": "1700",
            },
        )
        assert r.status_code == 413 and r.json()["error"] == "payload_too_large"

        # 单张图片超 max_image_bytes -> 413（总请求体仍低于 max_upload_bytes）
        big_png = PNG_BYTES + (b"\x00" * 720)
        body_big_img = _build_multipart_body(
            boundary,
            [("session_id", sess.id), ("client_msg_id", "u-big")],
            [("images", "big.png", "image/png", big_png)],
        )
        assert len(body_big_img) < 1600
        r = await c.post(
            "/api/messages",
            content=body_big_img,
            headers={**_csrf_headers(), "Content-Type": f"multipart/form-data; boundary={boundary}"},
        )
        assert r.status_code == 413 and r.json()["error"] == "payload_too_large"

        # 超过张数上限 -> 422
        body_too_many = _build_multipart_body(
            boundary,
            [("session_id", sess.id), ("client_msg_id", "u-many")],
            [
                ("images", "1.png", "image/png", PNG_BYTES),
                ("images", "2.png", "image/png", PNG_BYTES),
                ("images", "3.png", "image/png", PNG_BYTES),
            ],
        )
        r = await c.post(
            "/api/messages",
            content=body_too_many,
            headers={**_csrf_headers(), "Content-Type": f"multipart/form-data; boundary={boundary}"},
        )
        assert r.status_code == 422 and r.json()["error"] == "validation_error"

        # 非法魔数（伪造 .png / SVG）同步返回 415
        for fname, fake_bytes in (("fake.png", HTML_BYTES), ("x.svg", SVG_BYTES)):
            body_bad = _build_multipart_body(
                boundary,
                [("session_id", sess.id), ("client_msg_id", f"u-bad-{fname}")],
                [("images", fname, "image/png", fake_bytes)],
            )
            r = await c.post(
                "/api/messages",
                content=body_bad,
                headers={**_csrf_headers(), "Content-Type": f"multipart/form-data; boundary={boundary}"},
            )
            assert r.status_code == 415 and r.json()["error"] == "unsupported_media_type"

        # 跨用户会话 -> 404；非活动会话 -> 409 session_changed；用户锁忙 -> 409 busy
        body_other = _build_multipart_body(
            boundary,
            [("session_id", other_sess.id), ("client_msg_id", "u-404")],
            [("images", "1.png", "image/png", PNG_BYTES)],
        )
        r = await c.post(
            "/api/messages",
            content=body_other,
            headers={**_csrf_headers(), "Content-Type": f"multipart/form-data; boundary={boundary}"},
        )
        assert r.status_code == 404

        inactive_sess = s.create_session("inactive-chat", activate=False, user_id=uid)
        body_inactive = _build_multipart_body(
            boundary,
            [("session_id", inactive_sess.id), ("client_msg_id", "u-changed")],
            [("images", "1.png", "image/png", PNG_BYTES)],
        )
        r = await c.post(
            "/api/messages",
            content=body_inactive,
            headers={**_csrf_headers(), "Content-Type": f"multipart/form-data; boundary={boundary}"},
        )
        assert r.status_code == 409 and r.json()["error"] == "session_changed"

        # 用户锁占用时不再预检 409 busy：返回 202 并交由 process_message 处理 steering（返回 None 不发 notice）
        lock = chat_service.chat_state._user_lock(uid)
        await lock.acquire()
        next_reply["value"] = None
        busy_hub = web_hub.get_hub()
        busy_sub = busy_hub.subscribe(uid, sess.id)
        try:
            body_busy = _build_multipart_body(
                boundary,
                [("session_id", sess.id), ("client_msg_id", "u-busy")],
                [("images", "1.png", "image/png", PNG_BYTES)],
            )
            r = await c.post(
                "/api/messages",
                content=body_busy,
                headers={**_csrf_headers(), "Content-Type": f"multipart/form-data; boundary={boundary}"},
            )
            assert r.status_code == 202
            for t in list(web_chat._background_tasks):
                await t
            assert busy_sub.queue.empty()
        finally:
            busy_hub.unsubscribe(busy_sub)
            next_reply["value"] = ChatReply("ok", [], persisted=True)
            received.clear()
            lock.release()

        # 正常纯图上传闭环：空 text + PNG + JPEG -> data: URI 列表透传给 process_message
        body_ok = _build_multipart_body(
            boundary,
            [("session_id", sess.id), ("client_msg_id", "u-ok"), ("text", "")],
            [
                ("images", "a.png", "image/png", PNG_BYTES),
                ("images", "b.jpg", "image/jpeg", JPEG_BYTES),
            ],
        )
        r = await c.post(
            "/api/messages",
            content=body_ok,
            headers={**_csrf_headers(), "Content-Type": f"multipart/form-data; boundary={boundary}"},
        )
        assert r.status_code == 202
        resp = SendMessageResponse.model_validate(r.json())
        assert resp.duplicate is False
        for t in list(web_chat._background_tasks):
            await t
        assert len(received) == 1
        assert received[0][0] == ""
        assert received[0][1] is not None and len(received[0][1]) == 2
        assert received[0][1][0].startswith("data:image/png;base64,")
        assert received[0][1][1].startswith("data:image/jpeg;base64,")

        # 损坏图片（合法头 + 损坏载荷）经 process_message 返回 persisted=False 时推 SSE notice
        hub = web_hub.get_hub()
        sub = hub.subscribe(uid, sess.id)
        next_reply["value"] = ChatReply("图片格式无法解析或分辨率过高，请换一张再试。", [], persisted=False)
        body_corrupt = _build_multipart_body(
            boundary,
            [("session_id", sess.id), ("client_msg_id", "u-corrupt")],
            [("images", "broken.png", "image/png", b"\x89PNG\r\n\x1a\nbroken")],
        )
        r = await c.post(
            "/api/messages",
            content=body_corrupt,
            headers={**_csrf_headers(), "Content-Type": f"multipart/form-data; boundary={boundary}"},
        )
        assert r.status_code == 202
        for t in list(web_chat._background_tasks):
            await t
        notice_ev = sub.queue.get_nowait()
        assert notice_ev is not None and notice_ev.event == "notice"
        assert notice_ev.data["client_msg_id"] == "u-corrupt"
        assert "level" not in notice_ev.data

        # 归档会话后重复相同 client_msg_id 仍命中去重（放在 404/409 之前）
        s.archive_session(sess.id, user_id=uid)
        r_dup = await c.post(
            "/api/messages",
            content=body_ok,
            headers={**_csrf_headers(), "Content-Type": f"multipart/form-data; boundary={boundary}"},
        )
        assert r_dup.status_code == 202
        assert SendMessageResponse.model_validate(r_dup.json()).duplicate is True

    # 流式分块超限（缺失与伪造较小 Content-Length）：服务端在读完前即中断返回 413
    big_stream = _build_multipart_body(
        boundary,
        [("session_id", sess.id), ("client_msg_id", "u-stream")],
        [("images", "big.png", "image/png", PNG_BYTES + (b"\x00" * 2200))],
    )
    stream_chunks = [big_stream[i : i + 600] for i in range(0, len(big_stream), 600)]
    assert len(stream_chunks) >= 4
    for extra_hdr in ([], [(b"content-length", b"10")]):
        hdrs = [
            (b"host", HOST.encode("ascii")),
            (b"origin", HTTPS_ORIGIN.encode("ascii")),
            (b"cookie", cookie_header.encode("ascii")),
            (b"content-type", f"multipart/form-data; boundary={boundary}".encode("ascii")),
            *extra_hdr,
        ]
        status, _, raw_body, consumed = await _raw_asgi_post(app, "/api/messages", hdrs, stream_chunks)
        assert status == 413
        assert json.loads(raw_body)["error"] == "payload_too_large"
        assert consumed < len(stream_chunks)

    # 总字节流式上限独立校验（单图上限大于总上限时仍由 total_bytes 拦截）
    app_total = _web_app.build_app(max_upload_bytes=1000, max_image_bytes=5000)
    hdrs_total = [
        (b"host", HOST.encode("ascii")),
        (b"origin", HTTPS_ORIGIN.encode("ascii")),
        (b"cookie", cookie_header.encode("ascii")),
        (b"content-type", f"multipart/form-data; boundary={boundary}".encode("ascii")),
    ]
    status, _, raw_body, consumed = await _raw_asgi_post(app_total, "/api/messages", hdrs_total, stream_chunks)
    assert status == 413
    assert json.loads(raw_body)["error"] == "payload_too_large"
    assert consumed < len(stream_chunks)


def _make_jpeg_with_exif(size: tuple[int, int] = (24, 16), color: tuple[int, int, int] = (10, 80, 160)) -> bytes:
    img = Image.new("RGB", size, color)
    exif = Image.Exif()
    exif[0x010F] = "EXIF_SECRET_MAKE"
    exif[0x0110] = "EXIF_SECRET_MODEL"
    exif[0x0112] = 6  # Orientation: 90° CW，确认 exif_transpose 生效且元数据被剥离
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=95, exif=exif.tobytes())
    raw = buf.getvalue()
    assert b"EXIF_SECRET_MAKE" in raw
    return raw


def _search_text_of(store: SessionStore, session_id: str, seq: int) -> str:
    row = store._conn.execute(
        "SELECT search_text FROM events WHERE session_id = ? AND seq = ?",
        (session_id, seq),
    ).fetchone()
    assert row is not None
    return str(row["search_text"])


async def test_user_uploaded_images_normalized_artifacts_e2e_and_fallbacks(web_env, monkeypatch):
    w, s = web_env
    uid = "owner"
    sess = s.create_session("user-img-chat", activate=True, user_id=uid)
    s.touch_user(uid)
    s.touch_user(MEMBER_A_OID)

    assert not inspect.iscoroutinefunction(chat_round._emit_user_message)
    monkeypatch.setattr(config, "QQ_IMAGE_MAX_PER_MESSAGE", 3)
    monkeypatch.setattr(config, "STEERING_ENABLED", False)
    monkeypatch.setattr(config, "PROGRESS_ENABLED", False)
    monkeypatch.setattr(config, "QQ_FILE_ENABLED", False)
    monkeypatch.setattr(config, "SCHEDULER_ENABLED", False)
    monkeypatch.setattr(config, "CHECKPOINT_PRUNE_NESTED", False)

    saved_agents = dict(chat_service.chat_state._agents)
    saved_cp = chat_service.chat_state._checkpointer
    chat_service.chat_state._agents.clear()
    chat_service.chat_state._agents["owner"] = _FakeAgent([AIMessage(content="收到图片")])
    chat_service.chat_state._checkpointer = None
    monkeypatch.setattr(injector, "build_initial_messages", lambda q, **kw: [HumanMessage(content=q, name="user")])

    async def _noop_extract(text: str, *, user_id: str) -> None:
        return None

    monkeypatch.setattr(extractor, "extract_and_store_memory", _noop_extract)

    exif_jpeg_1 = _make_jpeg_with_exif((24, 16), (10, 80, 160))
    exif_jpeg_2 = _make_jpeg_with_exif((32, 20), (200, 60, 40))
    app = _web_app.build_app()
    owner_cookies = _login_cookie(OWNER_OID)
    member_cookies = _login_cookie(MEMBER_A_OID)
    boundary = "----UserImgBoundary"

    try:
        async with _client(app, owner_cookies) as c, _client(app, member_cookies) as mc:
            # 1. 网页多图上传（带真实 EXIF/GPS）：落盘规范化字节且去 EXIF、不入 search_text
            body_multi = _build_multipart_body(
                boundary,
                [("session_id", sess.id), ("client_msg_id", "u-exif-2"), ("text", "两张图看看")],
                [
                    ("images", "p1.jpg", "image/jpeg", exif_jpeg_1),
                    ("images", "p2.jpg", "image/jpeg", exif_jpeg_2),
                ],
            )
            r = await c.post(
                "/api/messages",
                content=body_multi,
                headers={**_csrf_headers(), "Content-Type": f"multipart/form-data; boundary={boundary}"},
            )
            assert r.status_code == 202
            for t in list(web_chat._background_tasks):
                await t

            user_ev = s.get_last_events(sess.id, limit=5, types=("user_message",))[-1]
            assert user_ev.payload["origin"] == "web"
            arts = user_ev.payload["artifacts"]
            assert len(arts) == 2
            aids = [item["artifact_id"] for item in arts]
            assert all(is_valid_artifact_id(aid) for aid in aids)
            assert [item["name"] for item in arts] == ["image_1.jpg", "image_2.jpg"]
            assert all(item["kind"] == "image" and item["mime"] == "image/jpeg" for item in arts)

            user_search = _search_text_of(s, sess.id, user_ev.seq)
            for aid, orig_bytes, expected_size in zip(aids, (exif_jpeg_1, exif_jpeg_2), ((16, 24), (20, 32))):
                saved_bytes = w.read_artifact_bytes(aid)
                assert saved_bytes is not None
                assert saved_bytes != orig_bytes
                assert sniff_safe_image_mime(saved_bytes) == "image/jpeg"
                assert b"EXIF_SECRET_MAKE" not in saved_bytes
                assert b"EXIF_SECRET_MODEL" not in saved_bytes
                with Image.open(BytesIO(saved_bytes)) as norm_img:
                    assert norm_img.size == expected_size
                    assert len(norm_img.getexif()) == 0
                stored_meta = w.get_artifact(aid)
                assert stored_meta is not None and stored_meta.event_seq is None
                # artifact_id 不进入 search_text（也搜不到）
                assert aid not in user_search
                assert s.search_events(aid, user_id=uid) == []

            # 历史接口、SSE message 与 /api/files/{aid} 端到端可用
            mr = await c.get(f"/api/sessions/{sess.id}/messages")
            assert mr.status_code == 200
            parsed = MessageListResponse.model_validate(mr.json())
            user_msg = next(m for m in parsed.messages if m.seq == user_ev.seq)
            img_parts = [p for p in user_msg.parts if p.type == "image"]
            assert [p.artifact_id for p in img_parts] == aids
            assert all(p.count == 1 and not p.qq_only for p in img_parts)

            sse_msgs = await web_chat.read_new_display_events(sess.id, user_ev.seq - 1)
            assert sse_msgs[0].parts == user_msg.parts

            dl_ok = await c.get(f"/api/files/{aids[0]}")
            assert dl_ok.status_code == 200
            assert dl_ok.headers["content-type"] == "image/jpeg"
            assert dl_ok.headers["content-disposition"].startswith("inline;")
            assert dl_ok.headers["content-security-policy"] == "sandbox"
            assert dl_ok.headers["x-content-type-options"] == "nosniff"
            assert (await mc.get(f"/api/files/{aids[0]}")).status_code == 404

            # 2. 单图上传 + 助手产物同样验证 artifact_id 不进入 search_text
            body_one = _build_multipart_body(
                boundary,
                [("session_id", sess.id), ("client_msg_id", "u-exif-1"), ("text", "单图")],
                [("images", "single.jpg", "image/jpeg", exif_jpeg_1)],
            )
            r = await c.post(
                "/api/messages",
                content=body_one,
                headers={**_csrf_headers(), "Content-Type": f"multipart/form-data; boundary={boundary}"},
            )
            assert r.status_code == 202
            for t in list(web_chat._background_tasks):
                await t
            single_ev = s.get_last_events(sess.id, limit=5, types=("user_message",))[-1]
            assert len(single_ev.payload["artifacts"]) == 1
            single_aid = single_ev.payload["artifacts"][0]["artifact_id"]
            assert single_aid not in _search_text_of(s, sess.id, single_ev.seq)

            asst_art_id = "a" * 32
            asst_seq = s.emit_event(
                sess.id,
                "assistant_message",
                {
                    "text": "助手已出图",
                    "origin": "web",
                    "artifacts": [
                        {
                            "artifact_id": asst_art_id,
                            "kind": "image",
                            "name": "plot.png",
                            "mime": "image/png",
                            "size": 9,
                        }
                    ],
                },
            )
            assert asst_seq is not None
            assert asst_art_id not in _search_text_of(s, sess.id, asst_seq)
            assert s.search_events(asst_art_id, user_id=uid) == []

            # 3. save_artifact 全部失败与部分失败：不中断发送且 map_event_to_message 保持总图数
            real_save = w.save_artifact
            call_count = {"n": 0}

            def _fail_all(*args, **kwargs):
                raise OSError("disk full")

            monkeypatch.setattr(w, "save_artifact", _fail_all)
            r_all_fail = await c.post(
                "/api/messages",
                content=_build_multipart_body(
                    boundary,
                    [("session_id", sess.id), ("client_msg_id", "u-save-fail-all"), ("text", "全失败")],
                    [
                        ("images", "1.jpg", "image/jpeg", exif_jpeg_1),
                        ("images", "2.jpg", "image/jpeg", exif_jpeg_2),
                    ],
                ),
                headers={**_csrf_headers(), "Content-Type": f"multipart/form-data; boundary={boundary}"},
            )
            assert r_all_fail.status_code == 202
            for t in list(web_chat._background_tasks):
                await t
            fail_ev = s.get_last_events(sess.id, limit=5, types=("user_message",))[-1]
            assert "artifacts" not in fail_ev.payload
            fail_msg = web_chat.map_event_to_message(fail_ev)
            fail_imgs = [p for p in fail_msg.parts if p.type == "image"]
            assert len(fail_imgs) == 1 and fail_imgs[0].artifact_id is None and fail_imgs[0].count == 2

            def _fail_second(*args, **kwargs):
                call_count["n"] += 1
                if call_count["n"] == 2:
                    raise OSError("second failed")
                return real_save(*args, **kwargs)

            monkeypatch.setattr(w, "save_artifact", _fail_second)
            r_partial = await c.post(
                "/api/messages",
                content=_build_multipart_body(
                    boundary,
                    [("session_id", sess.id), ("client_msg_id", "u-save-fail-partial"), ("text", "部分失败")],
                    [
                        ("images", "1.jpg", "image/jpeg", exif_jpeg_1),
                        ("images", "2.jpg", "image/jpeg", exif_jpeg_2),
                    ],
                ),
                headers={**_csrf_headers(), "Content-Type": f"multipart/form-data; boundary={boundary}"},
            )
            assert r_partial.status_code == 202
            for t in list(web_chat._background_tasks):
                await t
            partial_ev = s.get_last_events(sess.id, limit=5, types=("user_message",))[-1]
            assert len(partial_ev.payload["artifacts"]) == 1
            partial_msg = web_chat.map_event_to_message(partial_ev)
            partial_imgs = [p for p in partial_msg.parts if p.type == "image"]
            assert len(partial_imgs) == 2
            assert partial_imgs[0].artifact_id == partial_ev.payload["artifacts"][0]["artifact_id"]
            assert partial_imgs[0].count == 1
            assert partial_imgs[1].artifact_id is None and partial_imgs[1].count == 1
            monkeypatch.setattr(w, "save_artifact", real_save)

            # 4. 网页运行中带图插话（steering）经 _queue_followup 同样自动落盘规范化图
            monkeypatch.setattr(config, "STEERING_ENABLED", True)
            monkeypatch.setattr(config, "STEERING_MAX_QUEUED", 2)
            lock = chat_service.chat_state._user_lock(uid)
            await lock.acquire()
            dummy_task = asyncio.create_task(asyncio.sleep(10))
            chat_service.chat_state._current_turns[uid] = _TurnHandle(
                task=dummy_task,
                session_id=sess.id,
                user_id=uid,
                started_at=time.monotonic(),
                source="web",
            )
            before_seq = s.last_seq(sess.id)
            try:
                r_steer = await c.post(
                    "/api/messages",
                    content=_build_multipart_body(
                        boundary,
                        [("session_id", sess.id), ("client_msg_id", "u-steer-img"), ("text", "补充一张图")],
                        [("images", "steer.jpg", "image/jpeg", exif_jpeg_1)],
                    ),
                    headers={**_csrf_headers(), "Content-Type": f"multipart/form-data; boundary={boundary}"},
                )
                assert r_steer.status_code == 202
                steer_ev = None
                for _ in range(100):
                    candidates = s.get_events(sess.id, start_seq=before_seq + 1, types=("user_message",))
                    if candidates:
                        steer_ev = candidates[-1]
                        break
                    await asyncio.sleep(0.02)
                assert steer_ev is not None
                assert steer_ev.payload["origin"] == "web"
                assert len(steer_ev.payload["artifacts"]) == 1
                steer_aid = steer_ev.payload["artifacts"][0]["artifact_id"]
                steer_bytes = w.read_artifact_bytes(steer_aid)
                assert steer_bytes is not None and b"EXIF_SECRET_MAKE" not in steer_bytes
                s.mark_processed(sess.id)
            finally:
                chat_service.chat_state._current_turns.pop(uid, None)
                dummy_task.cancel()
                lock.release()
                for t in list(web_chat._background_tasks):
                    await t
                await asyncio.gather(dummy_task, return_exceptions=True)

            # 5. QQ 回合 user_message 不含 artifacts / origin；历史旧网页事件无 artifacts 仍回退占位
            chat_round._emit_user_message(
                s,
                uid,
                sess.id,
                "QQ 图片消息",
                [f"data:image/jpeg;base64,{base64.b64encode(JPEG_BYTES).decode('ascii')}"],
            )
            qq_ev = s.get_last_events(sess.id, limit=5, types=("user_message",))[-1]
            assert qq_ev.payload == {"text": "QQ 图片消息", "has_image": True, "image_count": 1}

            legacy_seq = s.emit_event(
                sess.id,
                "user_message",
                {"text": "旧网页图", "has_image": True, "image_count": 2, "origin": "web"},
            )
            assert legacy_seq is not None
            legacy_ev = s.get_events(sess.id, start_seq=legacy_seq, limit=1)[0]
            legacy_msg = web_chat.map_event_to_message(legacy_ev)
            legacy_imgs = [p for p in legacy_msg.parts if p.type == "image"]
            assert len(legacy_imgs) == 1 and legacy_imgs[0].artifact_id is None and legacy_imgs[0].count == 2

            # 6. 归档会话后用户上传图同样返 404
            s.archive_session(sess.id, user_id=uid)
            assert (await c.get(f"/api/files/{aids[0]}")).status_code == 404
    finally:
        image_stash.reset_runtime_state()
        chat_service.chat_state._agents.clear()
        chat_service.chat_state._agents.update(saved_agents)
        chat_service.chat_state._checkpointer = saved_cp


def _load_qq_chat_plugin():
    import importlib.util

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
        spec = importlib.util.spec_from_file_location("qq_chat_plugin_artifacts_test", ROOT / "plugins" / "chat.py")
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        nonebot.on_message, nonebot.get_driver = orig
    return mod


def test_web_store_get_artifacts_for_events_filters_expired_and_missing(tmp_path):
    store = WebStore(str(tmp_path / "web.db"))
    try:
        base = 1_700_000_000.0
        a1 = store.save_artifact(
            user_id="owner",
            session_id="s1",
            event_seq=3,
            kind="image",
            name="img1.png",
            mime="image/png",
            data=PNG_BYTES,
            now=base,
        )
        a2 = store.save_artifact(
            user_id="owner",
            session_id="s1",
            event_seq=3,
            kind="file",
            name="doc.pdf",
            mime="application/octet-stream",
            data=PDF_BYTES,
            now=base + 1,
        )
        expired = store.save_artifact(
            user_id="owner",
            session_id="s1",
            event_seq=5,
            kind="image",
            name="old.png",
            mime="image/png",
            data=PNG_BYTES,
            now=base,
            ttl_seconds=10,
        )
        missing = store.save_artifact(
            user_id="owner",
            session_id="s1",
            event_seq=5,
            kind="file",
            name="gone.pdf",
            mime="application/octet-stream",
            data=PDF_BYTES,
            now=base,
        )
        (store.artifacts_dir / missing.artifact_id).unlink()
        other = store.save_artifact(
            user_id="owner",
            session_id="s2",
            event_seq=3,
            kind="image",
            name="other.png",
            mime="image/png",
            data=PNG_BYTES,
            now=base,
        )

        grouped = store.get_artifacts_for_events("s1", [3, 5, 9], now=base + 20)
        assert list(grouped.keys()) == [3]
        assert [a.artifact_id for a in grouped[3]] == [a1.artifact_id, a2.artifact_id]
        assert expired.artifact_id not in {a.artifact_id for arts in grouped.values() for a in arts}
        assert missing.artifact_id not in {a.artifact_id for arts in grouped.values() for a in arts}
        assert other.artifact_id not in {a.artifact_id for arts in grouped.values() for a in arts}
        assert store.get_artifacts_for_events("s1", [], now=base + 20) == {}
    finally:
        store.close()


async def test_qq_plugin_persists_assistant_artifacts_for_web_and_falls_back(web_env, monkeypatch):
    from nonebot.adapters.qq.event import C2CMessageCreateEvent
    from nonebot.adapters.qq.message import Message, MessageSegment
    from nonebot.adapters.qq.models import FriendAuthor
    from nonebot.exception import FinishedException

    w, s = web_env
    uid = "owner"
    sess = s.create_session("qq-art-chat", activate=True, user_id=uid)
    s.touch_user(uid)
    s.touch_user(MEMBER_A_OID)

    mod = _load_qq_chat_plugin()
    png_b64 = base64.b64encode(PNG_BYTES).decode("ascii")
    reply_holder: dict[str, ChatReply] = {}

    class _FakeMatcher:
        def __init__(self):
            self.sent = []
            self.finished = False

        async def send(self, msg):
            self.sent.append(msg)

        async def finish(self, msg=None):
            if msg is not None:
                self.sent.append(msg)
            self.finished = True
            raise FinishedException()

    class _FakeQQBot:
        def __init__(self):
            self.adapter = SimpleNamespace(
                get_api_base=lambda: SimpleNamespace(
                    joinpath=lambda *parts: f"https://api.sgroup.qq.com/{'/'.join(parts)}"
                )
            )
            self.posted = []

        async def _request(self, _req):
            return {"file_info": f"fi-{len(self.posted) + 1}"}

        async def post_c2c_messages(self, **kwargs):
            self.posted.append(kwargs)

    def _make_c2c_event(openid: str = OWNER_OID, text: str = "帮我出图和报告"):
        sub = type(
            "TestC2CEvent",
            (C2CMessageCreateEvent,),
            {"get_message": lambda self: Message([MessageSegment.text(text)])},
        )
        return sub.model_construct(id="msg-1", author=FriendAuthor.model_construct(id="x", user_openid=openid))

    async def _fake_process(text, image_url=None, *, identity, **kw):
        return reply_holder["value"]

    monkeypatch.setattr(mod.chat_service, "is_initialized", lambda: True)
    monkeypatch.setattr(mod.chat_service, "process_message", _fake_process)
    monkeypatch.setattr(mod, "_FILE_SEND_INTERVAL_SECONDS", 0.0)
    monkeypatch.setattr(config, "PROGRESS_ENABLED", False)
    monkeypatch.setattr(config, "QQ_PASSIVE_REPLY_LIMIT", 4)

    async def _invoke_qq():
        matcher = _FakeMatcher()
        bot = _FakeQQBot()
        try:
            await mod.handle_chat(matcher, _make_c2c_event(), bot)
        except FinishedException:
            pass
        return matcher, bot

    # 1. 正常 QQ 回合（WEB_ENABLED=True + cloud）：落盘 web_artifacts、广播 SSE artifact、payload 键集不变、QQ 正常发出
    ev_seq = s.emit_event(
        sess.id,
        "assistant_message",
        {"text": "已生成", "image_count": 1, "file_count": 1, "file_names": ["qq_report.pdf"]},
    )
    assert ev_seq is not None
    expected_payload_keys = {"text", "image_count", "file_count", "file_names"}
    reply_holder["value"] = ChatReply(
        text="已生成",
        images=[{"type": "image_url", "image_url": {"url": f"data:image/png;base64,{png_b64}"}}],
        files=[OutgoingFile("qq_report.pdf", PDF_BYTES, "application/pdf")],
        atomic_files=False,
        persisted=True,
    )
    hub = web_hub.get_hub()
    sub = hub.subscribe(uid, sess.id)
    try:
        matcher, bot = await _invoke_qq()
        assert matcher.finished and len(bot.posted) == 1
        raw_ev = s.get_events(sess.id, start_seq=ev_seq, limit=1)[0]
        assert set(raw_ev.payload.keys()) == expected_payload_keys

        art_events = []
        while not sub.queue.empty():
            item = sub.queue.get_nowait()
            if item is not None and item.event == "artifact":
                art_events.append(ArtifactEvent.model_validate(item.data))
        assert {e.kind for e in art_events} == {"image", "file"}

        # 网页历史、SSE read_new_display_events、/api/files 下载均返回真实 artifact_id（qq_only=False）
        app = _web_app.build_app()
        async with _client(app, _login_cookie(OWNER_OID)) as c, _client(app, _login_cookie(MEMBER_A_OID)) as mc:
            mr = await c.get(f"/api/sessions/{sess.id}/messages")
            assert mr.status_code == 200
            msg = next(m for m in MessageListResponse.model_validate(mr.json()).messages if m.seq == ev_seq)
            img_parts = [p for p in msg.parts if p.type == "image"]
            file_parts = [p for p in msg.parts if p.type == "file"]
            assert len(img_parts) == 1 and img_parts[0].artifact_id and not img_parts[0].qq_only
            assert len(file_parts) == 1 and file_parts[0].artifact_id and not file_parts[0].qq_only
            assert file_parts[0].name == "qq_report.pdf"

            sse_msgs = await web_chat.read_new_display_events(sess.id, ev_seq - 1)
            assert sse_msgs[0].parts == msg.parts

            img_dl = await c.get(f"/api/files/{img_parts[0].artifact_id}")
            assert img_dl.status_code == 200 and img_dl.headers["content-type"] == "image/png"
            assert img_dl.headers["content-disposition"].startswith("inline;")
            pdf_dl = await c.get(f"/api/files/{file_parts[0].artifact_id}")
            assert pdf_dl.status_code == 200 and pdf_dl.headers["content-disposition"].startswith("attachment;")
            assert pdf_dl.headers["content-security-policy"] == "sandbox"
            assert (await mc.get(f"/api/files/{img_parts[0].artifact_id}")).status_code == 404

            # 2. 文件实体缺失 -> 该文件回退「仅 QQ 可见」，未缺失图片仍可查看
            (w.artifacts_dir / file_parts[0].artifact_id).unlink()
            mr_partial = await c.get(f"/api/sessions/{sess.id}/messages")
            msg_partial = next(
                m for m in MessageListResponse.model_validate(mr_partial.json()).messages if m.seq == ev_seq
            )
            p_imgs = [p for p in msg_partial.parts if p.type == "image"]
            p_files = [p for p in msg_partial.parts if p.type == "file"]
            assert len(p_imgs) == 1 and p_imgs[0].artifact_id == img_parts[0].artifact_id and not p_imgs[0].qq_only
            assert len(p_files) == 1 and p_files[0].artifact_id is None and p_files[0].qq_only

            # 3. 过期后 -> 图片也回退「仅 QQ 可见」
            w._conn.execute(
                "UPDATE web_artifacts SET expires_at = ? WHERE artifact_id = ?",
                (time.time() - 10, img_parts[0].artifact_id),
            )
            w._conn.commit()
            mr_exp = await c.get(f"/api/sessions/{sess.id}/messages")
            msg_exp = next(m for m in MessageListResponse.model_validate(mr_exp.json()).messages if m.seq == ev_seq)
            assert all(p.qq_only and p.artifact_id is None for p in msg_exp.parts if p.type in ("image", "file"))

            # 4. 归档会话后下载返 404
            img_aid_keep = w.save_artifact(
                user_id=uid,
                session_id=sess.id,
                event_seq=ev_seq,
                kind="image",
                name="arch.png",
                mime="image/png",
                data=PNG_BYTES,
            ).artifact_id
            s.archive_session(sess.id, user_id=uid)
            assert (await c.get(f"/api/files/{img_aid_keep}")).status_code == 404
    finally:
        hub.unsubscribe(sub)

    # 5. /export（persisted=False）、WEB_ENABLED=False、desktop 模式均跳过；save_artifact 异常不影响 QQ 回复
    sess2 = s.create_session("qq-skip-chat", activate=True, user_id=uid)
    seq_skip = s.emit_event(
        sess2.id,
        "assistant_message",
        {"text": "仅文件", "image_count": 0, "file_count": 1, "file_names": ["skip.pdf"]},
    )
    assert seq_skip is not None

    reply_holder["value"] = ChatReply(
        text="已导出",
        images=[],
        files=[OutgoingFile("skip.pdf", PDF_BYTES, "application/pdf")],
        atomic_files=True,
        persisted=False,
    )
    matcher_exp, _ = await _invoke_qq()
    assert matcher_exp.finished
    assert w.get_artifacts_for_events(sess2.id, [seq_skip]) == {}

    reply_holder["value"] = ChatReply(
        text="仅文件",
        images=[],
        files=[OutgoingFile("skip.pdf", PDF_BYTES, "application/pdf")],
        atomic_files=False,
        persisted=True,
    )
    monkeypatch.setattr(config, "WEB_ENABLED", False)
    matcher_off, _ = await _invoke_qq()
    assert matcher_off.finished
    assert w.get_artifacts_for_events(sess2.id, [seq_skip]) == {}

    monkeypatch.setattr(config, "WEB_ENABLED", True)
    monkeypatch.setattr(config, "DEPLOY_MODE", "desktop")
    matcher_desk, _ = await _invoke_qq()
    assert matcher_desk.finished
    assert w.get_artifacts_for_events(sess2.id, [seq_skip]) == {}

    monkeypatch.setattr(config, "DEPLOY_MODE", "cloud")

    def _boom(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(w, "save_artifact", _boom)
    matcher_err, bot_err = await _invoke_qq()
    assert matcher_err.finished and len(bot_err.posted) == 1


def test_step5_static_invariants():
    # plugins/_web_app.py 与 plugins/chat.py 禁止 import app.* 下划线私有名
    for rel in ("_web_app.py", "chat.py"):
        plugin_path = ROOT / "plugins" / rel
        tree = ast.parse(plugin_path.read_text(encoding="utf-8"), str(plugin_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("app"):
                for alias in node.names:
                    assert not alias.name.startswith("_"), f"forbidden private import: {node.module}.{alias.name}"

    # process_message 签名保持不变
    assert list(inspect.signature(chat_service.process_message).parameters) == [
        "text",
        "image_url",
        "identity",
        "files",
    ]

    # _cleanup_session_resources 未触碰 web_store / web_artifacts
    cleanup_src = inspect.getsource(chat_commands._cleanup_session_resources)
    assert "web_store" not in cleanup_src
    assert "web_artifacts" not in cleanup_src
