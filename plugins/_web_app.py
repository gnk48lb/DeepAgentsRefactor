"""网页登录 FastAPI 路由与安全校验（纯 FastAPI，不 import nonebot，便于单测）。

接口契约（第 0 步）：
- POST /api/login   JSON {"code": "..."} -> 200 {"role"} + Set-Cookie；失败统一 401；限速 429
- POST /api/logout  删会话、清 cookie，幂等 200 {"ok": true}
- GET  /api/me      200 {"role": "owner" | "member"}（不返回 raw_id）；未登录 401，被封 403
- GET  /、/app.js、/style.css  纯静态占位页（严格 CSP，无内联脚本）
"""

import asyncio
import ipaddress
import time
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import APIRouter, FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from app import config
from app.services import web_auth

_COOKIE_BASE_NAME = "gnk48_web"
_MOUNTED_ATTR = "_gnk48_web_mounted"
_MAX_CODE_INPUT_LEN = 64
_DEFAULT_STATIC_DIR = Path(__file__).resolve().parent.parent / "web"

_NO_STORE_HEADERS = {"Cache-Control": "no-store"}
_PAGE_HEADERS = {
    "Content-Security-Policy": (
        "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self'; "
        "base-uri 'none'; form-action 'self'; frame-ancestors 'none'"
    ),
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Cache-Control": "no-cache",
}
_STATIC_FILES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/app.js": ("app.js", "application/javascript; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
}

# TEMPORARY: Step 2 SSE smoke（真机过 Cloudflare Tunnel 验收后整块删除）
_SSE_SMOKE_PING_INTERVAL = 15.0
_SSE_SMOKE_TICK_INTERVAL = 30.0
_SSE_SMOKE_HEADERS = {
    "Cache-Control": "no-cache, no-transform",
    "X-Accel-Buffering": "no",
    "X-Content-Type-Options": "nosniff",
}


def _parse_last_event_id(raw: str | None) -> int:
    # TEMPORARY: Step 2 SSE smoke
    if not raw:
        return 0
    text = raw.strip()
    if not text:
        return 0
    try:
        value = int(text)
    except ValueError:
        return 0
    return value if value >= 0 else 0


def cookie_name() -> str:
    """每次现读 config.WEB_COOKIE_SECURE：为真时使用 __Host- 前缀（强制 Secure、Path=/、无 Domain）。"""
    return f"__Host-{_COOKIE_BASE_NAME}" if config.WEB_COOKIE_SECURE else _COOKIE_BASE_NAME


def _is_loopback(host: str) -> bool:
    try:
        addr = ipaddress.ip_address(host)
    except ValueError:
        return False
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        return addr.ipv4_mapped.is_loopback
    return addr.is_loopback


def client_ip(request: Request) -> str:
    """仅当 WEB_TRUST_PROXY=true 且直连对端是回环地址时，才信任合法的 CF-Connecting-IP。"""
    peer = request.client.host if request.client is not None and request.client.host else ""
    if config.WEB_TRUST_PROXY and _is_loopback(peer):
        forwarded = (request.headers.get("cf-connecting-ip") or "").strip()
        if forwarded:
            try:
                return str(ipaddress.ip_address(forwarded))
            except ValueError:
                pass
    return peer or "unknown"


def _json(
    payload: dict[str, object], status_code: int = 200, extra_headers: dict[str, str] | None = None
) -> JSONResponse:
    headers = dict(_NO_STORE_HEADERS)
    if extra_headers:
        headers.update(extra_headers)
    return JSONResponse(content=payload, status_code=status_code, headers=headers)


def _unauthorized() -> JSONResponse:
    return _json({"error": "unauthorized"}, status_code=401)


def _check_csrf(request: Request) -> JSONResponse | None:
    """所有 POST 请求校验 Content-Type: application/json 与 Origin/Host 同源。

    拒绝缺失或 null 的 Origin；WEB_COOKIE_SECURE=true 时要求 Origin scheme 为 https。
    """
    content_type = (request.headers.get("content-type") or "").split(";", 1)[0].strip().lower()
    if content_type != "application/json":
        return _json({"error": "unsupported_media_type"}, status_code=415)

    origin = (request.headers.get("origin") or "").strip()
    if not origin or origin.lower() == "null":
        return _json({"error": "forbidden"}, status_code=403)

    host = (request.headers.get("host") or "").strip()
    if not host:
        return _json({"error": "forbidden"}, status_code=403)

    parsed = urlsplit(origin)
    allowed_schemes = ("https",) if config.WEB_COOKIE_SECURE else ("http", "https")
    if (
        parsed.scheme not in allowed_schemes
        or not parsed.netloc
        or parsed.username is not None
        or parsed.password is not None
        or parsed.path != ""
        or parsed.query != ""
        or parsed.fragment != ""
        or parsed.netloc.lower() != host.lower()
    ):
        return _json({"error": "forbidden"}, status_code=403)
    return None


def _make_static_handler(file_path: Path, media_type: str):
    def _serve() -> Response:
        return Response(content=file_path.read_bytes(), media_type=media_type, headers=_PAGE_HEADERS)

    return _serve


def build_router(
    *,
    limiter: web_auth.LoginRateLimiter | None = None,
    static_dir: Path | None = None,
    sse_smoke_ping_interval: float | None = None,
    sse_smoke_tick_interval: float | None = None,
) -> APIRouter:
    router = APIRouter()
    rate_limiter = limiter if limiter is not None else web_auth.LoginRateLimiter()
    static_root = static_dir if static_dir is not None else _DEFAULT_STATIC_DIR
    # TEMPORARY: Step 2 SSE smoke
    ping_interval = _SSE_SMOKE_PING_INTERVAL if sse_smoke_ping_interval is None else float(sse_smoke_ping_interval)
    tick_interval = _SSE_SMOKE_TICK_INTERVAL if sse_smoke_tick_interval is None else float(sse_smoke_tick_interval)

    @router.post("/api/login")
    async def api_login(request: Request) -> JSONResponse:
        csrf_err = _check_csrf(request)
        if csrf_err is not None:
            return csrf_err

        ip = client_ip(request)
        retry_after = rate_limiter.check(ip)
        if retry_after is not None:
            return _json(
                {"error": "too_many_requests"}, status_code=429, extra_headers={"Retry-After": str(retry_after)}
            )

        try:
            body = await request.json()
        except Exception:
            body = None
        code = body.get("code") if isinstance(body, dict) else None
        if not isinstance(code, str) or len(code) > _MAX_CODE_INPUT_LEN:
            rate_limiter.record_failure(ip)
            return _unauthorized()

        result = await asyncio.to_thread(web_auth.redeem_login_code, code)
        if result is None:
            rate_limiter.record_failure(ip)
            return _unauthorized()

        rate_limiter.record_success(ip)
        resp = _json({"role": result.role}, status_code=200)
        resp.set_cookie(
            key=cookie_name(),
            value=result.token,
            max_age=result.max_age,
            path="/",
            httponly=True,
            samesite="lax",
            secure=bool(config.WEB_COOKIE_SECURE),
        )
        return resp

    @router.post("/api/logout")
    async def api_logout(request: Request) -> JSONResponse:
        csrf_err = _check_csrf(request)
        if csrf_err is not None:
            return csrf_err

        token = request.cookies.get(cookie_name())
        await asyncio.to_thread(web_auth.logout_session, token)
        resp = _json({"ok": True}, status_code=200)
        resp.delete_cookie(
            key=cookie_name(),
            path="/",
            httponly=True,
            samesite="lax",
            secure=bool(config.WEB_COOKIE_SECURE),
        )
        return resp

    @router.get("/api/me")
    async def api_me(request: Request) -> JSONResponse:
        token = request.cookies.get(cookie_name())
        auth = await asyncio.to_thread(web_auth.authenticate_session, token)
        if auth.status == "unauthorized":
            return _unauthorized()
        if auth.status == "forbidden":
            return _json({"error": "forbidden"}, status_code=403)
        return _json({"role": auth.role}, status_code=200)

    # TEMPORARY: Step 2 SSE smoke（仅用于验证 Cloudflare Tunnel SSE 穿透；验收后整块删除）
    @router.get("/api/sse-smoke")
    async def api_sse_smoke(request: Request) -> Response:
        token = request.cookies.get(cookie_name())
        auth = await asyncio.to_thread(web_auth.authenticate_session, token)
        if auth.status == "unauthorized":
            return _unauthorized()
        if auth.status == "forbidden":
            return _json({"error": "forbidden"}, status_code=403)

        last_id = _parse_last_event_id(request.headers.get("last-event-id"))

        async def _stream():
            # TEMPORARY: Step 2 SSE smoke（仅发心跳与序号，不携带任何业务数据、用户信息或 ID）
            yield "retry: 3000\n\n"
            now = time.monotonic()
            next_ping = now + ping_interval
            next_tick = now + tick_interval
            seq = last_id
            try:
                while True:
                    if await request.is_disconnected():
                        return
                    now = time.monotonic()
                    wait = min(next_ping, next_tick) - now
                    if wait > 0:
                        await asyncio.sleep(wait)
                    if await request.is_disconnected():
                        return
                    now = time.monotonic()
                    if now >= next_ping:
                        yield ": ping\n\n"
                        next_ping = now + ping_interval
                    if now >= next_tick:
                        seq += 1
                        yield f'id: {seq}\nevent: tick\ndata: {{"n": {seq}}}\n\n'
                        next_tick = now + tick_interval
            except asyncio.CancelledError:
                return

        return StreamingResponse(
            _stream(),
            media_type="text/event-stream; charset=utf-8",
            headers=_SSE_SMOKE_HEADERS,
        )

    for route_path, (filename, media_type) in _STATIC_FILES.items():
        router.add_api_route(
            route_path,
            _make_static_handler(static_root / filename, media_type),
            methods=["GET"],
            include_in_schema=False,
        )

    return router


def mount_routes(
    app: FastAPI,
    *,
    limiter: web_auth.LoginRateLimiter | None = None,
    static_dir: Path | None = None,
    sse_smoke_ping_interval: float | None = None,
    sse_smoke_tick_interval: float | None = None,
) -> bool:
    """幂等挂载网页认证路由与静态占位页；已挂载过则返回 False。"""
    if getattr(app.state, _MOUNTED_ATTR, False):
        return False
    app.include_router(
        build_router(
            limiter=limiter,
            static_dir=static_dir,
            sse_smoke_ping_interval=sse_smoke_ping_interval,
            sse_smoke_tick_interval=sse_smoke_tick_interval,
        )
    )
    setattr(app.state, _MOUNTED_ATTR, True)
    return True


def build_app(
    *,
    limiter: web_auth.LoginRateLimiter | None = None,
    static_dir: Path | None = None,
    sse_smoke_ping_interval: float | None = None,
    sse_smoke_tick_interval: float | None = None,
) -> FastAPI:
    """构建独立 FastAPI 应用（关闭全部文档端点），供离线单测直接挂载调用。"""
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    mount_routes(
        app,
        limiter=limiter,
        static_dir=static_dir,
        sse_smoke_ping_interval=sse_smoke_ping_interval,
        sse_smoke_tick_interval=sse_smoke_tick_interval,
    )
    return app
