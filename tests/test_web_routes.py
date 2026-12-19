"""网页登录 FastAPI 路由、静态占位页与 plugins/web.py 挂载守卫测试（原生 pytest，共享道）。"""

import ast
import importlib.util
import logging
import re
from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI

from app import config
from app.infra import session_store, web_store
from app.infra.session_store import SessionStore
from app.infra.web_store import WebStore
from app.services import web_auth
from plugins import _web_app

ROOT = Path(__file__).resolve().parent.parent
OWNER_OID = "OWNEROPENID00001"
MEMBER_OID = "MEMBEROPENID0001"
HOST = "bot.example.test"
HTTPS_ORIGIN = f"https://{HOST}"
HTTP_ORIGIN = f"http://{HOST}"
_FORBIDDEN_DOC_PATHS = {"/docs", "/openapi.json", "/redoc", "/docs/oauth2-redirect"}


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


def _client(app: FastAPI, *, peer: str = "127.0.0.1", scheme: str = "https") -> httpx.AsyncClient:
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app, client=(peer, 50000)),
        base_url=f"{scheme}://{HOST}",
    )


def _json_headers(origin: str = HTTPS_ORIGIN, content_type: str = "application/json") -> dict[str, str]:
    return {"Origin": origin, "Content-Type": content_type}


def _extract_token(set_cookie: str, name: str) -> str:
    prefix = f"{name}="
    first = set_cookie.split(";", 1)[0].strip()
    assert first.startswith(prefix), set_cookie
    return first[len(prefix) :]


def test_web_app_does_not_import_nonebot():
    tree = ast.parse((ROOT / "plugins" / "_web_app.py").read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert all(not a.name.startswith("nonebot") for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert not (node.module or "").startswith("nonebot")


async def test_docs_endpoints_absent(web_stores):
    app = _web_app.build_app()
    paths = {getattr(r, "path", None) for r in app.routes}
    assert paths.isdisjoint(_FORBIDDEN_DOC_PATHS), paths
    async with _client(app) as client:
        for p in ("/docs", "/openapi.json", "/redoc"):
            resp = await client.get(p)
            assert resp.status_code == 404, (p, resp.status_code)


async def test_login_me_logout_and_cookie_attributes_secure_true(web_stores, monkeypatch):
    _w, s = web_stores
    app = _web_app.build_app()
    code = web_auth.issue_login_code(OWNER_OID)

    async with _client(app) as client:
        # 未登录 /api/me -> 401 + no-store
        me0 = await client.get("/api/me")
        assert me0.status_code == 401 and me0.headers.get("cache-control") == "no-store"

        # 登录成功 -> 200 {"role": "owner"}，无 raw_id，__Host- + Secure + HttpOnly + SameSite=Lax + Path=/ + 无 Domain
        resp = await client.post("/api/login", json={"code": code}, headers=_json_headers())
        assert resp.status_code == 200
        assert resp.json() == {"role": "owner"}
        assert OWNER_OID not in resp.text
        assert resp.headers.get("cache-control") == "no-store"
        sc = resp.headers["set-cookie"]
        sc_low = sc.lower()
        assert sc.startswith("__Host-gnk48_web="), sc
        assert "httponly" in sc_low
        assert "secure" in sc_low
        assert "samesite=lax" in sc_low
        assert "path=/" in sc_low
        assert "domain=" not in sc_low

        token = _extract_token(sc, "__Host-gnk48_web")
        client.cookies.set("__Host-gnk48_web", token)

        me1 = await client.get("/api/me")
        assert me1.status_code == 200 and me1.json() == {"role": "owner"}
        assert OWNER_OID not in me1.text
        assert me1.headers.get("cache-control") == "no-store"

        # owner 移出 OWNER_USER_IDS -> 立即降级 member
        monkeypatch.setattr(config, "OWNER_USER_IDS", frozenset())
        me2 = await client.get("/api/me")
        assert me2.status_code == 200 and me2.json() == {"role": "member"}

        # 被封禁 -> /api/me 403
        s.touch_user(OWNER_OID)
        s.set_user_blocked(OWNER_OID, True)
        me3 = await client.get("/api/me")
        assert me3.status_code == 403 and me3.headers.get("cache-control") == "no-store"

        # logout 幂等 + 清 cookie（无 Domain，保留 __Host- / Secure / HttpOnly / SameSite=Lax / Path=/）
        lo1 = await client.post("/api/logout", content="{}", headers=_json_headers())
        assert lo1.status_code == 200 and lo1.headers.get("cache-control") == "no-store"
        lo_sc = lo1.headers["set-cookie"]
        assert lo_sc.startswith("__Host-gnk48_web="), lo_sc
        assert "max-age=0" in lo_sc.lower() and "secure" in lo_sc.lower() and "domain=" not in lo_sc.lower()

        lo2 = await client.post("/api/logout", content="{}", headers=_json_headers())
        assert lo2.status_code == 200

        me4 = await client.get("/api/me")
        assert me4.status_code == 401


async def test_cookie_attributes_when_secure_false(web_stores, monkeypatch):
    monkeypatch.setattr(config, "WEB_COOKIE_SECURE", False)
    app = _web_app.build_app()
    code = web_auth.issue_login_code(MEMBER_OID)

    async with _client(app, scheme="http") as client:
        resp = await client.post("/api/login", json={"code": code}, headers=_json_headers(origin=HTTP_ORIGIN))
        assert resp.status_code == 200 and resp.json() == {"role": "member"}
        sc = resp.headers["set-cookie"]
        sc_low = sc.lower()
        assert sc.startswith("gnk48_web="), sc
        assert "__Host-" not in sc
        assert "secure" not in sc_low
        assert "httponly" in sc_low and "samesite=lax" in sc_low and "path=/" in sc_low and "domain=" not in sc_low


async def test_uniform_401_and_invalid_session_rows(web_stores):
    w, s = web_stores
    app = _web_app.build_app(limiter=web_auth.LoginRateLimiter(max_ip_failures=100, max_global_failures=100))

    used_code = web_auth.issue_login_code(MEMBER_OID, now=100.0)
    assert web_auth.redeem_login_code(used_code, now=101.0) is not None
    exp_code = web_auth.issue_login_code(MEMBER_OID, now=100.0)
    web_auth.redeem_login_code(exp_code, now=100.0 + web_auth.CODE_TTL_SECONDS + 1)

    s.touch_user(MEMBER_OID)
    s.set_user_blocked(MEMBER_OID, True)
    blocked_code = web_auth.issue_login_code(MEMBER_OID)

    async with _client(app) as client:
        bodies = []
        for payload in (
            {"code": "0000-0000"},  # 不存在
            {"code": used_code},  # 已用
            {"code": exp_code},  # 过期
            {"code": "BAD"},  # 格式非法
            {"code": 12345},  # 类型非法
            {},  # 缺字段
            {"code": blocked_code},  # 已封禁
        ):
            r = await client.post("/api/login", json=payload, headers=_json_headers())
            assert r.status_code == 401 and r.headers.get("cache-control") == "no-store"
            bodies.append(r.text)

        r_raw = await client.post("/api/login", content="{not-json", headers=_json_headers())
        assert r_raw.status_code == 401 and r_raw.headers.get("cache-control") == "no-store"
        bodies.append(r_raw.text)
        assert len(set(bodies)) == 1

        # 非法 raw_id 会话 -> 401 且从库中删除
        bad_tok = "bad-raw-id-tok"
        w.create_session(web_auth.hash_secret(bad_tok), "qq", "cli-bad", created_at=100.0, expires_at=9999999999.0)
        client.cookies.set("__Host-gnk48_web", bad_tok)
        assert (await client.get("/api/me")).status_code == 401
        assert w.get_session(web_auth.hash_secret(bad_tok)) is None

        # 非 "qq" 会话 -> 401
        wx_tok = "wx-platform-tok"
        w.create_session(web_auth.hash_secret(wx_tok), "wx", MEMBER_OID, created_at=100.0, expires_at=9999999999.0)
        client.cookies.set("__Host-gnk48_web", wx_tok)
        assert (await client.get("/api/me")).status_code == 401


async def test_csrf_checks_on_login_and_logout(web_stores, monkeypatch):
    app = _web_app.build_app()
    async with _client(app) as client:
        for path in ("/api/login", "/api/logout"):
            # 缺 Origin
            r1 = await client.post(path, content="{}", headers={"Content-Type": "application/json"})
            assert r1.status_code == 403 and r1.headers.get("cache-control") == "no-store"
            # Origin: null
            r2 = await client.post(path, content="{}", headers=_json_headers(origin="null"))
            assert r2.status_code == 403
            # 异源 Origin
            r3 = await client.post(path, content="{}", headers=_json_headers(origin="https://evil.example"))
            assert r3.status_code == 403
            # WEB_COOKIE_SECURE=True 时拒绝 http Origin
            r4 = await client.post(path, content="{}", headers=_json_headers(origin=HTTP_ORIGIN))
            assert r4.status_code == 403
            # 带路径的 Origin
            r5 = await client.post(path, content="{}", headers=_json_headers(origin=f"{HTTPS_ORIGIN}/sub"))
            assert r5.status_code == 403
            # 错误 Content-Type
            r6 = await client.post(path, content="code=1234", headers=_json_headers(content_type="text/plain"))
            assert r6.status_code == 415 and r6.headers.get("cache-control") == "no-store"

        # application/json; charset=utf-8 允许通过 CSRF 校验
        r_ok = await client.post(
            "/api/logout",
            content="{}",
            headers=_json_headers(content_type="application/json; charset=utf-8"),
        )
        assert r_ok.status_code == 200

    # WEB_COOKIE_SECURE=False 时允许 http 同源
    monkeypatch.setattr(config, "WEB_COOKIE_SECURE", False)
    async with _client(app, scheme="http") as client:
        r_http = await client.post("/api/logout", content="{}", headers=_json_headers(origin=HTTP_ORIGIN))
        assert r_http.status_code == 200


async def test_rate_limit_and_trust_proxy(web_stores, monkeypatch):
    # 1. TRUST_PROXY=True + 回环对端 -> 按 CF-Connecting-IP 分别计数
    monkeypatch.setattr(config, "WEB_TRUST_PROXY", True)
    limiter = web_auth.LoginRateLimiter(max_ip_failures=5, max_global_failures=30)
    app = _web_app.build_app(limiter=limiter)
    async with _client(app, peer="127.0.0.1") as client:
        for _ in range(5):
            r = await client.post(
                "/api/login",
                json={"code": "0000-0000"},
                headers={**_json_headers(), "CF-Connecting-IP": "198.51.100.10"},
            )
            assert r.status_code == 401
        r_limited = await client.post(
            "/api/login",
            json={"code": "0000-0000"},
            headers={**_json_headers(), "CF-Connecting-IP": "198.51.100.10"},
        )
        assert r_limited.status_code == 429 and "retry-after" in r_limited.headers
        assert r_limited.headers.get("cache-control") == "no-store"
        # 不同 CF-Connecting-IP 不受影响
        r_other = await client.post(
            "/api/login",
            json={"code": "0000-0000"},
            headers={**_json_headers(), "CF-Connecting-IP": "198.51.100.11"},
        )
        assert r_other.status_code == 401

    # 2. IPv4 映射回环地址 ::ffff:127.0.0.1 也视为回环
    async with _client(app, peer="::ffff:127.0.0.1") as client:
        r_mapped = await client.post(
            "/api/login",
            json={"code": "0000-0000"},
            headers={**_json_headers(), "CF-Connecting-IP": "198.51.100.10"},
        )
        assert r_mapped.status_code == 429

    # 3. TRUST_PROXY=True + 非回环对端 -> 忽略 CF-Connecting-IP（防伪造绕过）
    limiter2 = web_auth.LoginRateLimiter(max_ip_failures=5, max_global_failures=30)
    app2 = _web_app.build_app(limiter=limiter2)
    async with _client(app2, peer="203.0.113.9") as client:
        for i in range(5):
            r = await client.post(
                "/api/login",
                json={"code": "0000-0000"},
                headers={**_json_headers(), "CF-Connecting-IP": f"198.51.100.{i}"},
            )
            assert r.status_code == 401
        r_blocked = await client.post(
            "/api/login",
            json={"code": "0000-0000"},
            headers={**_json_headers(), "CF-Connecting-IP": "198.51.100.99"},
        )
        assert r_blocked.status_code == 429

    # 4. TRUST_PROXY=False + 回环对端 -> 忽略 CF-Connecting-IP
    monkeypatch.setattr(config, "WEB_TRUST_PROXY", False)
    limiter3 = web_auth.LoginRateLimiter(max_ip_failures=5, max_global_failures=30)
    app3 = _web_app.build_app(limiter=limiter3)
    async with _client(app3, peer="127.0.0.1") as client:
        for i in range(5):
            await client.post(
                "/api/login",
                json={"code": "0000-0000"},
                headers={**_json_headers(), "CF-Connecting-IP": f"198.51.100.{i}"},
            )
        r_blocked = await client.post(
            "/api/login",
            json={"code": "0000-0000"},
            headers={**_json_headers(), "CF-Connecting-IP": "198.51.100.77"},
        )
        assert r_blocked.status_code == 429


async def test_dist_static_hosting_headers_cache_and_isolation(web_stores, tmp_path):
    # 使用合成 dist 目录保证未构建前端的 CI 也能稳定验收托管逻辑
    dist_dir = tmp_path / "dist"
    assets_dir = dist_dir / "assets"
    assets_dir.mkdir(parents=True)
    (dist_dir / "index.html").write_text(
        '<!doctype html><html><head><link rel="stylesheet" href="/assets/index-abc.css"></head>'
        '<body><div id="root"></div><script type="module" src="/assets/index-abc.js"></script></body></html>',
        encoding="utf-8",
    )
    (assets_dir / "index-abc.js").write_text("console.log('ok');", encoding="utf-8")
    (assets_dir / "index-abc.css").write_text("body { margin: 0; }", encoding="utf-8")

    # 若本机已构建真实 web/dist，一并校验无 sourcemap 且无内联脚本/样式
    real_dist = ROOT / "web" / "dist"
    if (real_dist / "index.html").is_file():
        assert list(real_dist.rglob("*.map")) == [], "生产构建禁止生成 sourcemap"
        real_html = (real_dist / "index.html").read_text(encoding="utf-8")
        for m in re.finditer(r"<script\b([^>]*)>(.*?)</script>", real_html, re.IGNORECASE | re.DOTALL):
            attrs, body = m.group(1), m.group(2)
            assert "src=" in attrs.lower() and body.strip() == "", m.group(0)
        assert not re.search(r"<style\b", real_html, re.IGNORECASE)
        assert not re.search(r"\bon[a-z]+\s*=", real_html, re.IGNORECASE)

    app = _web_app.build_app(static_dir=dist_dir)
    async with _client(app) as client:
        for path in ("/", "/index.html"):
            r = await client.get(path)
            assert r.status_code == 200
            assert "text/html" in r.headers["content-type"]
            assert r.headers.get("cache-control") == "no-store"
            csp = r.headers.get("content-security-policy", "")
            assert "default-src 'self'" in csp
            assert "script-src 'self'" in csp
            assert "style-src 'self'" in csp
            assert "img-src 'self' blob: data:" in csp
            assert "unsafe-inline" not in csp
            assert r.headers.get("x-content-type-options") == "nosniff"
            assert r.headers.get("referrer-policy") == "no-referrer"
            assert r.headers.get("x-frame-options") == "DENY"

        # /assets/* 带长期不可变缓存与 nosniff
        for asset_name, expected_mime in (
            ("index-abc.js", "application/javascript"),
            ("index-abc.css", "text/css"),
        ):
            ra = await client.get(f"/assets/{asset_name}")
            assert ra.status_code == 200
            assert expected_mime in ra.headers["content-type"]
            assert ra.headers.get("cache-control") == "public, max-age=31536000, immutable"
            assert ra.headers.get("x-content-type-options") == "nosniff"

        # 源码路径、未知 /api/* 与路径穿越一律 404（不回落到 index.html）
        for forbidden in (
            "/src/main.tsx",
            "/package.json",
            "/vite.config.ts",
            "/assets/..%2findex.html",
            "/assets/..%5cindex.html",
            "/assets/not-found.js",
            "/api/does-not-exist",
            "/api/sse-smoke",
        ):
            rf = await client.get(forbidden)
            assert rf.status_code == 404, (forbidden, rf.status_code)

        # 未经 httpx 规范化的原始 ASGI 路径穿越同样拦截为 404
        raw_status = 0

        async def _recv():
            return {"type": "http.request", "body": b"", "more_body": False}

        async def _send(msg):
            nonlocal raw_status
            if msg["type"] == "http.response.start":
                raw_status = int(msg["status"])

        await app(
            {
                "type": "http",
                "asgi": {"version": "3.0"},
                "http_version": "1.1",
                "method": "GET",
                "scheme": "https",
                "path": "/assets/../index.html",
                "raw_path": b"/assets/../index.html",
                "query_string": b"",
                "headers": [(b"host", HOST.encode("ascii"))],
                "client": ("127.0.0.1", 50000),
                "server": (HOST, 443),
            },
            _recv,
            _send,
        )
        assert raw_status == 404


async def test_missing_dist_logs_error_and_degrades_gracefully(web_stores, tmp_path):
    records: list[logging.LogRecord] = []

    class _H(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(record)

    lg = logging.getLogger("plugins._web_app")
    h = _H()
    lg.addHandler(h)
    try:
        app = _web_app.build_app(static_dir=tmp_path / "missing_dist")
        assert any(r.levelno >= logging.ERROR and "index.html" in r.getMessage() for r in records)
    finally:
        lg.removeHandler(h)

    async with _client(app) as client:
        r = await client.get("/")
        assert r.status_code == 503
        assert r.headers.get("cache-control") == "no-store"
        assert r.headers.get("x-content-type-options") == "nosniff"
        assert r.headers.get("x-frame-options") == "DENY"
        # API 仍正常工作，不随缺 dist 崩溃
        assert (await client.get("/api/me")).status_code == 401


def _load_web_plugin(fake_app: FastAPI):
    import nonebot

    hooks: dict[str, object] = {}

    class _Driver:
        def on_startup(self, func):
            hooks["startup"] = func
            return func

        def on_shutdown(self, func):
            hooks["shutdown"] = func
            return func

    orig_driver, orig_app = nonebot.get_driver, nonebot.get_app
    nonebot.get_driver = lambda: _Driver()  # type: ignore[assignment]
    nonebot.get_app = lambda: fake_app  # type: ignore[assignment]
    try:
        spec = importlib.util.spec_from_file_location("web_plugin_under_test", ROOT / "plugins" / "web.py")
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        nonebot.get_driver, nonebot.get_app = orig_driver, orig_app
    return mod, hooks


async def test_plugin_mount_guard_and_lifecycle(tmp_path, monkeypatch):
    web_db = tmp_path / "guard_web.db"
    web_store.close_web_store()
    monkeypatch.setattr(config, "WEB_DB_PATH", str(web_db))

    # 1. WEB_ENABLED=False：不挂载、不建库
    monkeypatch.setattr(config, "DEPLOY_MODE", "cloud")
    monkeypatch.setattr(config, "WEB_ENABLED", False)
    app_off = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    _mod, hooks = _load_web_plugin(app_off)
    assert app_off.routes == []
    await hooks["startup"]()  # type: ignore[operator]
    assert not web_db.exists()

    # 2. WEB_ENABLED=True + desktop：不挂载、记 ERROR、不崩溃
    records: list[logging.LogRecord] = []

    class _H(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(record)

    lg = logging.getLogger("plugins.web")
    h = _H()
    lg.addHandler(h)
    try:
        monkeypatch.setattr(config, "DEPLOY_MODE", "desktop")
        monkeypatch.setattr(config, "WEB_ENABLED", True)
        app_desk = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
        _mod2, hooks2 = _load_web_plugin(app_desk)
        assert app_desk.routes == []
        await hooks2["startup"]()  # type: ignore[operator]
        assert not web_db.exists()
        assert any(r.levelno >= logging.ERROR for r in records)
    finally:
        lg.removeHandler(h)

    # 3. WEB_ENABLED=True + cloud：挂载成功、幂等、无文档端点、启停正常
    monkeypatch.setattr(config, "DEPLOY_MODE", "cloud")
    monkeypatch.setattr(config, "WEB_ENABLED", True)
    app_on = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    mod3, hooks3 = _load_web_plugin(app_on)
    paths = {getattr(r, "path", None) for r in app_on.routes}
    assert {"/api/login", "/api/logout", "/api/me", "/"}.issubset(paths)
    assert paths.isdisjoint(_FORBIDDEN_DOC_PATHS)
    count = len(app_on.routes)
    assert mod3.mount_if_enabled() is False  # 幂等
    assert len(app_on.routes) == count

    purged = []
    monkeypatch.setattr(web_auth, "purge_expired", lambda: purged.append(1) or (0, 0))
    await hooks3["startup"]()  # type: ignore[operator]
    assert purged == [1]
    await hooks3["shutdown"]()  # type: ignore[operator]
