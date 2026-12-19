"""网页产物存储（web_artifacts）、魔数嗅探、TTL/LRU 清理与回合作业钩子单测（原生 pytest，共享道）。"""

import asyncio
import contextvars
import os
import sqlite3
import time
from io import BytesIO
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from PIL import Image

from app.infra import session_store, web_store
from app.infra.session_store import SessionStore
from app.infra.web_store import ARTIFACT_TTL_SECONDS, WebStore, is_valid_artifact_id
from app.runtime import outbox
from app.services import chat_round, chat_service, web_hub
from app.services.web_contract import ArtifactEvent
from app.utils.images import sniff_safe_image_mime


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
