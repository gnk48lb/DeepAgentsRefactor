"""file_staging 字节入口与 POST /api/sessions/{sid}/files 流式上传单测（原生 pytest，共享道）。"""

import ast
import inspect
import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI
from langchain_core.messages import HumanMessage

from app import config
from app.infra import modal_sandbox, session_store, web_store
from app.infra.session_store import SessionStore
from app.infra.web_store import WebStore
from app.services import chat_round, chat_service, file_staging, web_auth, web_chat
from app.services.web_contract import MessageListResponse
from app.utils.identity import Identity
from plugins import _web_app

ROOT = Path(__file__).resolve().parent.parent
OWNER_OID = "OWNEROPENID00001"
MEMBER_A_OID = "MEMBEROPENID0001"
HOST = "bot.example.test"
HTTPS_ORIGIN = f"https://{HOST}"
PDF_BYTES = b"%PDF-1.4\n1 0 obj<<>>endobj\n"
CSV_BYTES = b"name,score\nalice,95\nbob,88\n"
TXT_BYTES = b"hello code agent\n"


@pytest.fixture
def upload_env(tmp_path, monkeypatch):
    w = WebStore(str(tmp_path / "web.db"))
    s = SessionStore(str(tmp_path / "sessions.db"))
    web_store.set_web_store(w)
    session_store.set_store(s)
    file_staging.reset_runtime_state()
    monkeypatch.setattr(config, "OWNER_USER_IDS", frozenset({OWNER_OID}))
    monkeypatch.setattr(config, "WORKSPACE_DIR", str(tmp_path / "workspace"))
    monkeypatch.setattr(config, "DEPLOY_MODE", "cloud")
    monkeypatch.setattr(config, "WEB_ENABLED", True)
    monkeypatch.setattr(config, "WEB_COOKIE_SECURE", True)
    monkeypatch.setattr(config, "WEB_TRUST_PROXY", False)
    monkeypatch.setattr(config, "QQ_FILE_ENABLED", True)
    monkeypatch.setattr(config, "QQ_FILE_MEMBER_ENABLED", True)
    monkeypatch.setattr(config, "QQ_FILE_MAX_PER_MESSAGE", 3)
    monkeypatch.setattr(config, "QQ_FILE_MAX_PER_SESSION", 5)
    monkeypatch.setattr(chat_service.chat_state, "_initialized", True)
    monkeypatch.setattr(chat_service.chat_state, "_member_code_enabled", True)

    sandbox_uploads: list[tuple[str, str, str, bytes]] = []

    def _fake_upload(user_id, session_id, remote_path, data, *, max_bytes=None):
        if max_bytes is not None and len(data) > max_bytes:
            return False, "文件超过云端工作区允许的大小上限"
        sandbox_uploads.append((user_id, session_id, remote_path, data))
        return True, "gen-1"

    monkeypatch.setattr(modal_sandbox, "upload_session_file", _fake_upload)
    monkeypatch.setattr(modal_sandbox, "session_sandbox_generation", lambda u, sid, check_remote=True: "gen-1")

    try:
        yield w, s, tmp_path, sandbox_uploads
    finally:
        file_staging.reset_runtime_state()
        web_store.close_web_store()
        session_store.close_store()
        w.close()
        s.close()


def _login_cookie(oid: str) -> dict[str, str]:
    code = web_auth.issue_login_code(oid)
    assert code is not None
    res = web_auth.redeem_login_code(code)
    assert res is not None
    return {_web_app.cookie_name(): res.token}


def _client(app: FastAPI, cookies: dict[str, str] | None = None) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url=HTTPS_ORIGIN,
        cookies=cookies or {},
    )


def _csrf_headers(origin: str | None = HTTPS_ORIGIN) -> dict[str, str]:
    hdrs = {"Host": HOST}
    if origin is not None:
        hdrs["Origin"] = origin
    return hdrs


def _build_multipart(boundary: str, files: list[tuple[str, str, str, bytes]], *, extra_header: str = "") -> bytes:
    chunks: list[bytes] = []
    for field_name, filename, content_type, data in files:
        disp = f'Content-Disposition: form-data; name="{field_name}"; filename="{filename}"'
        if extra_header:
            disp += f"; {extra_header}"
        chunks.append(f"--{boundary}\r\n{disp}\r\nContent-Type: {content_type}\r\n\r\n".encode() + data + b"\r\n")
    chunks.append(f"--{boundary}--\r\n".encode())
    return b"".join(chunks)


async def _raw_asgi_post(
    app: FastAPI,
    path: str,
    headers: list[tuple[bytes, bytes]],
    chunks: list[bytes],
) -> tuple[int, bytes, int]:
    sent_index = 0
    status_code = 0
    body_parts: list[bytes] = []

    async def receive():
        nonlocal sent_index
        if sent_index < len(chunks):
            chunk = chunks[sent_index]
            sent_index += 1
            return {"type": "http.request", "body": chunk, "more_body": sent_index < len(chunks)}
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        nonlocal status_code
        if message["type"] == "http.response.start":
            status_code = message["status"]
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
        "client": ("127.0.0.1", 50000),
        "server": (HOST, 443),
    }
    await app(scope, receive, send)
    return status_code, b"".join(body_parts), sent_index


async def test_stage_uploaded_bytes_desktop_cloud_attach_and_limits(upload_env, monkeypatch):
    _, s, tmp_path, sandbox_uploads = upload_env
    owner = Identity(user_id="owner", is_owner=True, raw_id=OWNER_OID)
    member = Identity(user_id=MEMBER_A_OID, is_owner=False, raw_id=MEMBER_A_OID)

    # 1. desktop owner：安全落盘宿主机 inbox、清洗路径穿越名、写 file_uploaded 并注入下一轮模型
    monkeypatch.setattr(config, "DEPLOY_MODE", "desktop")
    sess_d = s.create_session("desktop-files", activate=True, user_id="owner")
    outcome = await file_staging.stage_uploaded_bytes(
        [("../../scores.csv", CSV_BYTES), ("report.pdf", PDF_BYTES), ("note.txt", TXT_BYTES)],
        identity=owner,
        session_id=sess_d.id,
    )
    assert outcome.errors == ()
    assert len(outcome.staged) == 3 and all(seq is not None for seq in outcome.seqs)
    assert [it.display_name for it in outcome.staged] == ["scores.csv", "report.pdf", "note.txt"]
    assert sandbox_uploads == []

    inbox_dir = tmp_path / "workspace" / "inbox" / sess_d.id
    assert inbox_dir.is_dir()
    disk_files = {p.name for p in inbox_dir.iterdir()}
    assert {it.disk_name for it in outcome.staged} == disk_files

    msg_seq = s.emit_event(sess_d.id, "user_message", {"text": "分析这三个文件", "has_image": False})
    assert msg_seq is not None
    attached = await chat_round._attach_uploaded_files(
        [HumanMessage(content="分析这三个文件")], sess_d.id, "owner", SimpleNamespace(seq=msg_seq)
    )
    assert "<uploaded_files>" in attached[-1].content
    for name in ("scores", "report", "note"):
        assert name in attached[-1].content

    # 2. cloud member：直传 Modal 沙箱（宿主机不落盘）、同样可被 _attach_uploaded_files 注入
    monkeypatch.setattr(config, "DEPLOY_MODE", "cloud")
    sess_c = s.create_session("cloud-files", activate=True, user_id=MEMBER_A_OID)
    cloud_out = await file_staging.stage_uploaded_bytes(
        [("data.csv", CSV_BYTES)],
        identity=member,
        session_id=sess_c.id,
    )
    assert cloud_out.errors == () and len(cloud_out.staged) == 1
    assert len(sandbox_uploads) == 1
    assert sandbox_uploads[0][2].startswith("/work/uploads/")
    assert not (tmp_path / "workspace" / "inbox" / sess_c.id).exists()

    c_seq = s.emit_event(sess_c.id, "user_message", {"text": "处理表格", "has_image": False})
    c_attached = await chat_round._attach_uploaded_files(
        [HumanMessage(content="处理表格")], sess_c.id, MEMBER_A_OID, SimpleNamespace(seq=c_seq)
    )
    assert "<uploaded_files>" in c_attached[-1].content
    assert "/work/uploads/" in c_attached[-1].content

    # 3. 空文件、单文件超限与会话配额拦截
    monkeypatch.setattr(config, "QQ_FILE_MAX_PER_SESSION", 2)
    sess_q = s.create_session("quota-files", activate=True, user_id=MEMBER_A_OID)
    bad = await file_staging.stage_uploaded_bytes(
        [("empty.txt", b""), ("big.bin", b"x" * 100)],
        identity=member,
        session_id=sess_q.id,
        max_file_bytes=20,
    )
    assert bad.staged == () and len(bad.errors) == 2

    ok_two = await file_staging.stage_uploaded_bytes(
        [("1.txt", b"a"), ("2.txt", b"b"), ("3.txt", b"c")],
        identity=member,
        session_id=sess_q.id,
    )
    assert len(ok_two.staged) == 2 and len(ok_two.errors) == 1
    over_quota = await file_staging.stage_uploaded_bytes(
        [("4.txt", b"d")],
        identity=member,
        session_id=sess_q.id,
    )
    assert over_quota.staged == () and "上限" in over_quota.errors[0]


async def test_api_upload_session_files_security_limits_and_no_path_leak(upload_env, monkeypatch):
    _, s, _, sandbox_uploads = upload_env
    uid = "owner"
    sess = s.create_session("web-file-chat", activate=True, user_id=uid)
    other_sess = s.create_session("other-chat", user_id=MEMBER_A_OID)
    archived_sess = s.create_session("archived-chat", user_id=uid)
    s.archive_session(archived_sess.id, user_id=uid)
    s.touch_user(uid)
    s.touch_user(MEMBER_A_OID)

    app = _web_app.build_app(max_file_bytes=1200, max_file_upload_bytes=2400)
    owner_cookies = _login_cookie(OWNER_OID)
    cookie_hdr = f"{_web_app.cookie_name()}={owner_cookies[_web_app.cookie_name()]}"
    boundary = "----WebFileBoundary"
    ok_body = _build_multipart(boundary, [("files", "data.csv", "text/csv", CSV_BYTES)])
    mp_headers = {**_csrf_headers(), "Content-Type": f"multipart/form-data; boundary={boundary}"}

    async with _client(app) as anon:
        assert (
            await anon.post(f"/api/sessions/{sess.id}/files", content=ok_body, headers=mp_headers)
        ).status_code == 401

    member_cookies = _login_cookie(MEMBER_A_OID)
    s.set_user_blocked(MEMBER_A_OID, True)
    async with _client(app, member_cookies) as blocked:
        r = await blocked.post(f"/api/sessions/{other_sess.id}/files", content=ok_body, headers=mp_headers)
        assert r.status_code == 403
    s.set_user_blocked(MEMBER_A_OID, False)

    async with _client(app, owner_cookies) as c:
        # 415 媒体类型不对 / 403 CSRF Origin 不符
        r = await c.post(f"/api/sessions/{sess.id}/files", json={"a": 1}, headers=_csrf_headers())
        assert r.status_code == 415
        r = await c.post(
            f"/api/sessions/{sess.id}/files",
            content=ok_body,
            headers={
                **_csrf_headers("https://evil.example"),
                "Content-Type": f"multipart/form-data; boundary={boundary}",
            },
        )
        assert r.status_code == 403

        # 503 not_ready
        monkeypatch.setattr(chat_service.chat_state, "_initialized", False)
        r = await c.post(f"/api/sessions/{sess.id}/files", content=ok_body, headers=mp_headers)
        assert r.status_code == 503 and r.json()["error"] == "not_ready"
        monkeypatch.setattr(chat_service.chat_state, "_initialized", True)

        # 404 跨用户与归档会话
        assert (
            await c.post(f"/api/sessions/{other_sess.id}/files", content=ok_body, headers=mp_headers)
        ).status_code == 404
        assert (
            await c.post(f"/api/sessions/{archived_sess.id}/files", content=ok_body, headers=mp_headers)
        ).status_code == 404

        # 422：gate 关闭、空文件、非法字段名、超单次个数
        monkeypatch.setattr(config, "QQ_FILE_ENABLED", False)
        r = await c.post(f"/api/sessions/{sess.id}/files", content=ok_body, headers=mp_headers)
        assert r.status_code == 422 and r.json()["error"] == "validation_error"
        monkeypatch.setattr(config, "QQ_FILE_ENABLED", True)

        monkeypatch.setattr(chat_service.chat_state, "_member_code_enabled", False)
        r = await c.post(f"/api/sessions/{sess.id}/files", content=ok_body, headers=mp_headers)
        assert r.status_code == 422
        monkeypatch.setattr(chat_service.chat_state, "_member_code_enabled", True)

        empty_body = _build_multipart(boundary, [("files", "empty.csv", "text/csv", b"")])
        assert (
            await c.post(f"/api/sessions/{sess.id}/files", content=empty_body, headers=mp_headers)
        ).status_code == 422

        bad_field = _build_multipart(boundary, [("other", "a.csv", "text/csv", CSV_BYTES)])
        assert (
            await c.post(f"/api/sessions/{sess.id}/files", content=bad_field, headers=mp_headers)
        ).status_code == 422

        too_many = _build_multipart(
            boundary,
            [("files", f"{i}.txt", "text/plain", b"x") for i in range(4)],
        )
        assert (await c.post(f"/api/sessions/{sess.id}/files", content=too_many, headers=mp_headers)).status_code == 422

        # 413：单文件超过 max_file_bytes
        big_file = _build_multipart(boundary, [("files", "big.bin", "application/octet-stream", b"x" * 1300)])
        r_big = await c.post(f"/api/sessions/{sess.id}/files", content=big_file, headers=mp_headers)
        assert r_big.status_code == 413 and r_big.json()["error"] == "payload_too_large"

        # 201：多文件 + UTF-8 中文 filename*，响应、历史与 SSE 绝不含 path / gen / user_id
        multi_body = _build_multipart(
            boundary,
            [
                ("files", "fallback.csv", "text/csv", CSV_BYTES),
                ("files", "report.pdf", "application/pdf", PDF_BYTES),
            ],
            extra_header="",
        ).replace(
            b'filename="fallback.csv"',
            b"filename=\"fallback.csv\"; filename*=UTF-8''%E9%94%80%E5%94%AE%E6%95%B0%E6%8D%AE.csv",
        )
        r_ok = await c.post(f"/api/sessions/{sess.id}/files", content=multi_body, headers=mp_headers)
        assert r_ok.status_code == 201
        assert r_ok.headers["cache-control"] == "no-store"
        body_json = r_ok.json()
        assert len(body_json["files"]) == 2
        assert [f["name"] for f in body_json["files"]] == ["销售数据.csv", "report.pdf"]
        for item in body_json["files"]:
            assert set(item.keys()) == {"name", "size", "seq"}
        assert "path" not in json.dumps(body_json)
        assert "/work/uploads/" not in json.dumps(body_json)
        assert len(sandbox_uploads) == 2

        mr = await c.get(f"/api/sessions/{sess.id}/messages")
        assert mr.status_code == 200
        assert "/work/uploads/" not in mr.text
        parsed = MessageListResponse.model_validate(mr.json())
        upload_msgs = [m for m in parsed.messages if m.type == "file_uploaded"]
        assert len(upload_msgs) == 2
        assert upload_msgs[0].parts[0].type == "file" and upload_msgs[0].parts[0].direction == "upload"
        assert upload_msgs[0].parts[0].name == "销售数据.csv"

        sse_msgs = await web_chat.read_new_display_events(sess.id, 0)
        assert "/work/uploads/" not in json.dumps([m.model_dump(mode="json") for m in sse_msgs])

        # 会话配额达到上限 -> 422
        monkeypatch.setattr(config, "QQ_FILE_MAX_PER_SESSION", 2)
        r_q = await c.post(f"/api/sessions/{sess.id}/files", content=ok_body, headers=mp_headers)
        assert r_q.status_code == 422 and "上限" in r_q.json()["message"]

    # 413：流式分块超限（缺失与伪造较小 Content-Length 均在读完前即中断）
    big_stream = _build_multipart(boundary, [("files", "big.bin", "application/octet-stream", b"z" * 2600)])
    chunks = [big_stream[i : i + 600] for i in range(0, len(big_stream), 600)]
    assert len(chunks) >= 4
    for extra_hdr in ([], [(b"content-length", b"10")]):
        hdrs = [
            (b"host", HOST.encode("ascii")),
            (b"origin", HTTPS_ORIGIN.encode("ascii")),
            (b"cookie", cookie_hdr.encode("ascii")),
            (b"content-type", f"multipart/form-data; boundary={boundary}".encode("ascii")),
            *extra_hdr,
        ]
        status, raw_body, consumed = await _raw_asgi_post(app, f"/api/sessions/{sess.id}/files", hdrs, chunks)
        assert status == 413 and json.loads(raw_body)["error"] == "payload_too_large"
        assert consumed < len(chunks)


def test_file_upload_static_invariants():
    web_app_path = ROOT / "plugins" / "_web_app.py"
    tree = ast.parse(web_app_path.read_text(encoding="utf-8"), str(web_app_path))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("app"):
            for alias in node.names:
                assert not alias.name.startswith("_"), f"forbidden private import: {node.module}.{alias.name}"
    assert list(inspect.signature(chat_service.process_message).parameters) == [
        "text",
        "image_url",
        "identity",
        "files",
    ]
