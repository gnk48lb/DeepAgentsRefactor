"""网页认证与聊天 FastAPI 薄路由（纯 FastAPI，不 import nonebot，便于单测）。

接口契约（第 0 步 + 第 3–4 步，完整定义见 docs/web_api_v1.md）：
- POST /api/login                         JSON {"code": "..."} -> 200 {"role"} + Set-Cookie；失败统一 401；限速 429
- POST /api/logout                        删会话、清 cookie，幂等 200 {"ok": true}
- GET  /api/me                            200 {"role": "owner" | "member"}（不返回 raw_id）；未登录 401，被封 403
- GET  /api/state                         活动会话与运行态摘要（无 awaiting_approval / started_at）
- GET  /api/sessions?limit=50             会话列表（脱敏：不含 user_id / archived_at）
- POST /api/sessions                      用户锁内创建并激活新会话（201 / 409 busy）
- POST /api/sessions/{sid}/activate       用户锁内切换活动会话（200 / 404 / 409 busy）
- GET  /api/sessions/{sid}/messages       历史消息 before_seq 分页（白名单过滤）
- GET  /api/sessions/{sid}/export         Markdown 附件下载（受 SESSION_EXPORT_MAX_BYTES 限制）
- GET  /api/files/{artifact_id}           安全产物下载（魔数决定 inline/attachment + sandbox CSP + nosniff + no-store）
- POST /api/stop                          按 session_id 作用域中止当前回合
- POST /api/messages                      JSON / multipart 流式限长图片上传 + client_msg_id 10 分钟去重（202）
- GET  /api/sessions/{sid}/stream         真实 SSE 会话流（hello、补推、turn_start/end、15s 心跳复查）
- GET  /、/index.html、/assets/*           web/dist 静态构建产物（严格 CSP、immutable 缓存、不暴露源码）
"""

import asyncio
import ipaddress
import json
import logging
import mimetypes
import os
import time
from pathlib import Path
from typing import Literal, TypeVar
from urllib.parse import quote, unquote, urlsplit

from fastapi import APIRouter, FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, ValidationError
from python_multipart import MultipartParser
from python_multipart.exceptions import MultipartParseError
from python_multipart.multipart import parse_options_header

from app import config
from app.services import chat_service, web_auth, web_chat, web_hub
from app.services.web_contract import (
    AuthRevokedEvent,
    CreateSessionRequest,
    SendMessageRequest,
    SessionGoneEvent,
    StopRequest,
    TurnEndEvent,
    TurnStartEvent,
)
from app.utils.identity import Identity

_ModelT = TypeVar("_ModelT", bound=BaseModel)

_COOKIE_BASE_NAME = "gnk48_web"
_MOUNTED_ATTR = "_gnk48_web_mounted"
_MAX_CODE_INPUT_LEN = 64
_MULTIPART_OVERHEAD_BYTES = 256 * 1024
_MAX_TEXT_FIELD_BYTES = 64 * 1024
_MAX_CONTROL_FIELD_BYTES = 256
_MAX_BOUNDARY_BYTES = 200
_DEFAULT_STATIC_DIR = Path(__file__).resolve().parent.parent / "web" / "dist"
logger = logging.getLogger(__name__)

_NO_STORE_HEADERS = {"Cache-Control": "no-store"}
_SSE_HEADERS = {
    "Cache-Control": "no-cache, no-store, no-transform",
    "X-Accel-Buffering": "no",
    "X-Content-Type-Options": "nosniff",
}
_PAGE_HEADERS = {
    "Content-Security-Policy": (
        "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' blob: data:; "
        "font-src 'self' data:; connect-src 'self'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'"
    ),
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "X-Frame-Options": "DENY",
    "Cache-Control": "no-store",
}
_ASSET_HEADERS = {
    "Cache-Control": "public, max-age=31536000, immutable",
    "X-Content-Type-Options": "nosniff",
}
_MIME_BY_EXT = {
    ".js": "application/javascript; charset=utf-8",
    ".mjs": "application/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".html": "text/html; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".ico": "image/x-icon",
    ".woff": "font/woff",
    ".woff2": "font/woff2",
    ".json": "application/json",
    ".txt": "text/plain; charset=utf-8",
}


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


async def _require_identity(request: Request) -> tuple[Identity | None, JSONResponse | None]:
    token = request.cookies.get(cookie_name())
    auth, identity = await asyncio.to_thread(web_auth.authenticate_identity, token)
    if auth.status == "unauthorized":
        return None, _unauthorized()
    if auth.status == "forbidden":
        return None, _json({"error": "forbidden"}, status_code=403)
    if identity is None:
        return None, _unauthorized()
    return identity, None


def _require_ready() -> JSONResponse | None:
    if not chat_service.is_initialized():
        return _json({"error": "not_ready"}, status_code=503)
    return None


def _web_chat_error_response(exc: web_chat.WebChatError) -> JSONResponse:
    payload: dict[str, object] = {"error": exc.error}
    if exc.extra:
        payload.update(exc.extra)
    if exc.message:
        payload["message"] = exc.message
    return _json(payload, status_code=exc.status_code)


async def _parse_json_model(
    request: Request,
    model_cls: type[_ModelT],
    *,
    allow_empty: bool = False,
) -> tuple[_ModelT | None, JSONResponse | None]:
    raw = await request.body()
    if allow_empty and not raw.strip():
        data: object = {}
    else:
        try:
            data = json.loads(raw)
        except Exception:
            return None, _json({"error": "validation_error", "message": "请求体必须是合法 JSON 对象"}, status_code=422)
    if not isinstance(data, dict):
        return None, _json({"error": "validation_error", "message": "请求体必须是 JSON 对象"}, status_code=422)
    try:
        return model_cls.model_validate(data), None
    except ValidationError:
        return None, _json({"error": "validation_error", "message": "请求参数不合法"}, status_code=422)


def _disposition(filename: str, *, inline: bool = False) -> str:
    mode = "inline" if inline else "attachment"
    return f"{mode}; filename*=UTF-8''{quote(filename, safe='')}"


def _attachment_disposition(filename: str) -> str:
    return _disposition(filename, inline=False)


def _parse_nonneg_int(raw: str | None) -> int | None:
    if not raw:
        return None
    text = raw.strip()
    if not text:
        return None
    try:
        value = int(text)
    except ValueError:
        return None
    return value if value >= 0 else None


def _format_sse(event: str, data: dict[str, object], *, event_id: int | None = None) -> str:
    prefix = f"id: {event_id}\n" if event_id is not None else ""
    return f"{prefix}event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


class _MultipartTooLarge(Exception):
    pass


class _MultipartInvalid(Exception):
    def __init__(self, message: str = "上传表单不合法") -> None:
        super().__init__(message)
        self.message = message


def _check_origin(request: Request) -> JSONResponse | None:
    """校验 Origin 与 Host 同源且拒绝缺失/null Origin；WEB_COOKIE_SECURE=true 时强制 https。"""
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


def _check_csrf(request: Request) -> JSONResponse | None:
    """所有 JSON POST 请求校验 Content-Type: application/json 与 Origin/Host 同源。"""
    content_type = (request.headers.get("content-type") or "").split(";", 1)[0].strip().lower()
    if content_type != "application/json":
        return _json({"error": "unsupported_media_type"}, status_code=415)
    return _check_origin(request)


def _check_message_csrf(request: Request) -> tuple[Literal["json", "multipart"] | None, JSONResponse | None]:
    """POST /api/messages 支持 application/json 与 multipart/form-data，并复用相同 Origin/Host/scheme 校验。"""
    content_type = (request.headers.get("content-type") or "").split(";", 1)[0].strip().lower()
    if content_type == "application/json":
        mode: Literal["json", "multipart"] = "json"
    elif content_type == "multipart/form-data":
        mode = "multipart"
    else:
        return None, _json({"error": "unsupported_media_type"}, status_code=415)
    origin_err = _check_origin(request)
    if origin_err is not None:
        return None, origin_err
    return mode, None


async def _parse_multipart_message(
    request: Request,
    *,
    max_body_bytes: int,
    max_image_bytes: int,
    max_images: int,
) -> tuple[SendMessageRequest | None, list[web_chat.UploadedImage], JSONResponse | None]:
    """流式分块解析 POST /api/messages 的 multipart/form-data，超限立即返回 413。"""
    declared = (request.headers.get("content-length") or "").strip()
    if declared.isdigit() and int(declared) > max_body_bytes:
        return None, [], _json({"error": "payload_too_large"}, status_code=413)

    _, options = parse_options_header(request.headers.get("content-type") or "")
    boundary = options.get(b"boundary") or b""
    if not boundary or len(boundary) > _MAX_BOUNDARY_BYTES:
        return (
            None,
            [],
            _json({"error": "validation_error", "message": "缺少合法的 multipart boundary"}, status_code=422),
        )

    fields: dict[str, bytearray] = {}
    images: list[web_chat.UploadedImage] = []
    max_parts = max_images + 3
    part_count = 0
    cur_headers: dict[bytes, bytes] = {}
    cur_header_field = bytearray()
    cur_header_value = bytearray()
    cur_field_name: str | None = None
    cur_filename: str = ""
    cur_is_image = False
    cur_buf = bytearray()

    def _on_part_begin() -> None:
        nonlocal part_count, cur_headers, cur_header_field, cur_header_value
        nonlocal cur_field_name, cur_filename, cur_is_image, cur_buf
        part_count += 1
        if part_count > max_parts:
            raise _MultipartInvalid("上传字段数量超过上限")
        cur_headers = {}
        cur_header_field = bytearray()
        cur_header_value = bytearray()
        cur_field_name = None
        cur_filename = ""
        cur_is_image = False
        cur_buf = bytearray()

    def _on_header_field(data: bytes, start: int, end: int) -> None:
        cur_header_field.extend(data[start:end])

    def _on_header_value(data: bytes, start: int, end: int) -> None:
        cur_header_value.extend(data[start:end])

    def _on_header_end() -> None:
        key = bytes(cur_header_field).strip().lower()
        cur_headers[key] = bytes(cur_header_value).strip()
        cur_header_field.clear()
        cur_header_value.clear()

    def _on_headers_finished() -> None:
        nonlocal cur_field_name, cur_filename, cur_is_image
        disp_raw = cur_headers.get(b"content-disposition", b"")
        disp, params = parse_options_header(disp_raw)
        if disp != b"form-data":
            raise _MultipartInvalid("不支持的表单段类型")
        try:
            name = (params.get(b"name") or b"").decode("utf-8")
        except UnicodeDecodeError as exc:
            raise _MultipartInvalid("表单字段名编码不合法") from exc
        has_filename = b"filename" in params or b"filename*" in params
        if name == "images":
            if len(images) >= max_images:
                raise _MultipartInvalid(f"一次最多发送 {max_images} 张图片，请分开发送。")
            cur_field_name = name
            cur_is_image = True
            cur_filename = (params.get(b"filename") or b"image").decode("utf-8", errors="replace")
        elif name in ("session_id", "client_msg_id", "text"):
            if has_filename:
                raise _MultipartInvalid("控制字段不能作为文件上传")
            if name in fields:
                raise _MultipartInvalid("表单字段重复")
            cur_field_name = name
            cur_is_image = False
            cur_filename = ""
        else:
            raise _MultipartInvalid("包含不允许的表单字段")

    def _on_part_data(data: bytes, start: int, end: int) -> None:
        chunk_len = end - start
        if chunk_len <= 0:
            return
        if cur_is_image:
            if len(cur_buf) + chunk_len > max_image_bytes:
                raise _MultipartTooLarge()
        else:
            limit = _MAX_TEXT_FIELD_BYTES if cur_field_name == "text" else _MAX_CONTROL_FIELD_BYTES
            if len(cur_buf) + chunk_len > limit:
                raise _MultipartInvalid("表单字段长度超过上限")
        cur_buf.extend(data[start:end])

    def _on_part_end() -> None:
        if cur_is_image:
            images.append(web_chat.UploadedImage(filename=cur_filename, data=bytes(cur_buf)))
        elif cur_field_name is not None:
            fields[cur_field_name] = bytearray(cur_buf)

    parser = MultipartParser(
        boundary,
        callbacks={
            "on_part_begin": _on_part_begin,
            "on_header_field": _on_header_field,
            "on_header_value": _on_header_value,
            "on_header_end": _on_header_end,
            "on_headers_finished": _on_headers_finished,
            "on_part_data": _on_part_data,
            "on_part_end": _on_part_end,
        },
        max_size=max_body_bytes,
        max_header_count=8,
        max_header_size=4224,
    )

    total_bytes = 0
    try:
        async for chunk in request.stream():
            if not chunk:
                continue
            total_bytes += len(chunk)
            if total_bytes > max_body_bytes:
                return None, [], _json({"error": "payload_too_large"}, status_code=413)
            parser.write(chunk)
        parser.finalize()
    except _MultipartTooLarge:
        return None, [], _json({"error": "payload_too_large"}, status_code=413)
    except _MultipartInvalid as exc:
        return None, [], _json({"error": "validation_error", "message": exc.message}, status_code=422)
    except MultipartParseError:
        return None, [], _json({"error": "validation_error", "message": "上传表单格式错误"}, status_code=422)

    try:
        payload = {
            "session_id": bytes(fields.get("session_id", b"")).decode("utf-8"),
            "client_msg_id": bytes(fields.get("client_msg_id", b"")).decode("utf-8"),
            "text": bytes(fields.get("text", b"")).decode("utf-8"),
        }
    except UnicodeDecodeError:
        return None, [], _json({"error": "validation_error", "message": "表单字段必须是合法 UTF-8"}, status_code=422)
    try:
        req_model = SendMessageRequest.model_validate(payload)
    except ValidationError:
        return None, [], _json({"error": "validation_error", "message": "请求参数不合法"}, status_code=422)
    return req_model, images, None


def _is_link(path: Path) -> bool:
    try:
        if path.is_symlink():
            return True
        is_junction = getattr(path, "is_junction", None)
        return bool(is_junction()) if is_junction is not None else False
    except OSError:
        return True


def _resolve_dist_file(root: Path, rel_path: str) -> Path | None:
    if not rel_path or "\x00" in rel_path or "\\" in rel_path:
        return None
    parts = rel_path.split("/")
    if any(not part or part in (".", "..") for part in parts):
        return None
    if not root.is_dir() or _is_link(root):
        return None
    candidate = root.joinpath(*parts)
    if _is_link(candidate) or not candidate.is_file():
        return None
    child_real = os.path.normcase(os.path.realpath(str(candidate)))
    parent_real = os.path.normcase(os.path.realpath(str(root)))
    if not child_real.startswith(parent_real.rstrip("\\/") + os.sep):
        return None
    return candidate


def _guess_static_mime(file_path: Path) -> str:
    ext = file_path.suffix.lower()
    return _MIME_BY_EXT.get(ext) or mimetypes.guess_type(file_path.name)[0] or "application/octet-stream"


def _serve_index(dist_root: Path) -> Response:
    index_file = _resolve_dist_file(dist_root, "index.html")
    if index_file is None:
        return Response(
            content="前端尚未构建（缺少 web/dist/index.html），请先执行构建。",
            status_code=503,
            media_type="text/plain; charset=utf-8",
            headers=_PAGE_HEADERS,
        )
    try:
        content = index_file.read_bytes()
    except OSError:
        return Response(
            content="前端页面暂时不可用。",
            status_code=503,
            media_type="text/plain; charset=utf-8",
            headers=_PAGE_HEADERS,
        )
    return Response(content=content, media_type="text/html; charset=utf-8", headers=_PAGE_HEADERS)


def _decode_part_filename(params: dict[bytes, bytes], fallback: bytes) -> str:
    ext_raw = params.get(b"filename*")
    if ext_raw:
        try:
            ext_text = ext_raw.decode("utf-8", errors="ignore")
            if "''" in ext_text:
                charset, encoded = ext_text.split("''", 1)
                if charset.strip().lower() in ("utf-8", "utf8"):
                    decoded = unquote(encoded, errors="replace").strip()
                    if decoded:
                        return decoded
        except Exception:
            pass
    return (params.get(b"filename") or fallback).decode("utf-8", errors="replace")


async def _parse_multipart_files(
    request: Request,
    *,
    max_body_bytes: int,
    max_file_bytes: int,
    max_files: int,
) -> tuple[list[web_chat.UploadedSessionFileInput], JSONResponse | None]:
    """流式分块解析 POST /api/sessions/{sid}/files 的 multipart/form-data，超限立即返回 413。"""
    declared = (request.headers.get("content-length") or "").strip()
    if declared.isdigit() and int(declared) > max_body_bytes:
        return [], _json({"error": "payload_too_large"}, status_code=413)

    _, options = parse_options_header(request.headers.get("content-type") or "")
    boundary = options.get(b"boundary") or b""
    if not boundary or len(boundary) > _MAX_BOUNDARY_BYTES:
        return [], _json({"error": "validation_error", "message": "缺少合法的 multipart boundary"}, status_code=422)

    files: list[web_chat.UploadedSessionFileInput] = []
    part_count = 0
    cur_headers: dict[bytes, bytes] = {}
    cur_header_field = bytearray()
    cur_header_value = bytearray()
    cur_filename = ""
    cur_buf = bytearray()

    def _on_part_begin() -> None:
        nonlocal part_count, cur_headers, cur_header_field, cur_header_value, cur_filename, cur_buf
        part_count += 1
        if part_count > max_files:
            raise _MultipartInvalid(f"一次最多上传 {max_files} 个文件，请分批上传。")
        cur_headers = {}
        cur_header_field = bytearray()
        cur_header_value = bytearray()
        cur_filename = ""
        cur_buf = bytearray()

    def _on_header_field(data: bytes, start: int, end: int) -> None:
        cur_header_field.extend(data[start:end])

    def _on_header_value(data: bytes, start: int, end: int) -> None:
        cur_header_value.extend(data[start:end])

    def _on_header_end() -> None:
        key = bytes(cur_header_field).strip().lower()
        cur_headers[key] = bytes(cur_header_value).strip()
        cur_header_field.clear()
        cur_header_value.clear()

    def _on_headers_finished() -> None:
        nonlocal cur_filename
        disp_raw = cur_headers.get(b"content-disposition", b"")
        disp, params = parse_options_header(disp_raw)
        if disp != b"form-data":
            raise _MultipartInvalid("不支持的表单段类型")
        try:
            name = (params.get(b"name") or b"").decode("utf-8")
        except UnicodeDecodeError as exc:
            raise _MultipartInvalid("表单字段名编码不合法") from exc
        if name != "files":
            raise _MultipartInvalid("包含不允许的表单字段")
        cur_filename = _decode_part_filename(params, b"file")

    def _on_part_data(data: bytes, start: int, end: int) -> None:
        chunk_len = end - start
        if chunk_len <= 0:
            return
        if len(cur_buf) + chunk_len > max_file_bytes:
            raise _MultipartTooLarge()
        cur_buf.extend(data[start:end])

    def _on_part_end() -> None:
        files.append(web_chat.UploadedSessionFileInput(filename=cur_filename, data=bytes(cur_buf)))

    parser = MultipartParser(
        boundary,
        callbacks={
            "on_part_begin": _on_part_begin,
            "on_header_field": _on_header_field,
            "on_header_value": _on_header_value,
            "on_header_end": _on_header_end,
            "on_headers_finished": _on_headers_finished,
            "on_part_data": _on_part_data,
            "on_part_end": _on_part_end,
        },
        max_size=max_body_bytes,
        max_header_count=8,
        max_header_size=4224,
    )

    total_bytes = 0
    try:
        async for chunk in request.stream():
            if not chunk:
                continue
            total_bytes += len(chunk)
            if total_bytes > max_body_bytes:
                return [], _json({"error": "payload_too_large"}, status_code=413)
            parser.write(chunk)
        parser.finalize()
    except _MultipartTooLarge:
        return [], _json({"error": "payload_too_large"}, status_code=413)
    except _MultipartInvalid as exc:
        return [], _json({"error": "validation_error", "message": exc.message}, status_code=422)
    except MultipartParseError:
        return [], _json({"error": "validation_error", "message": "上传表单格式错误"}, status_code=422)
    return files, None


def build_router(
    *,
    limiter: web_auth.LoginRateLimiter | None = None,
    static_dir: Path | None = None,
    sse_poll_interval: float | None = None,
    sse_ping_interval: float | None = None,
    max_upload_bytes: int | None = None,
    max_image_bytes: int | None = None,
    max_file_bytes: int | None = None,
    max_file_upload_bytes: int | None = None,
) -> APIRouter:
    router = APIRouter()
    rate_limiter = limiter if limiter is not None else web_auth.LoginRateLimiter()
    static_root = static_dir if static_dir is not None else _DEFAULT_STATIC_DIR
    poll_interval = web_chat.DEFAULT_SSE_POLL_INTERVAL if sse_poll_interval is None else float(sse_poll_interval)
    ping_interval = web_chat.DEFAULT_SSE_PING_INTERVAL if sse_ping_interval is None else float(sse_ping_interval)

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

    @router.get("/api/state")
    async def api_state(request: Request) -> JSONResponse:
        identity, err = await _require_identity(request)
        if err is not None or identity is None:
            return err if err is not None else _unauthorized()
        not_ready = _require_ready()
        if not_ready is not None:
            return not_ready
        state = await web_chat.get_state(identity.user_id)
        return _json(state.model_dump(mode="json"), status_code=200)

    @router.get("/api/sessions")
    async def api_sessions(request: Request, limit: int = web_chat.DEFAULT_SESSIONS_LIMIT) -> JSONResponse:
        identity, err = await _require_identity(request)
        if err is not None or identity is None:
            return err if err is not None else _unauthorized()
        not_ready = _require_ready()
        if not_ready is not None:
            return not_ready
        data = await web_chat.list_sessions(identity.user_id, limit=limit)
        return _json(data.model_dump(mode="json"), status_code=200)

    @router.get("/api/sessions/{sid}/messages")
    async def api_session_messages(
        request: Request,
        sid: str,
        before_seq: int | None = None,
        limit: int = web_chat.DEFAULT_MESSAGES_LIMIT,
    ) -> JSONResponse:
        identity, err = await _require_identity(request)
        if err is not None or identity is None:
            return err if err is not None else _unauthorized()
        not_ready = _require_ready()
        if not_ready is not None:
            return not_ready
        try:
            data = await web_chat.get_messages(identity.user_id, sid, before_seq=before_seq, limit=limit)
        except web_chat.WebChatError as exc:
            return _web_chat_error_response(exc)
        return _json(data.model_dump(mode="json"), status_code=200)

    @router.get("/api/sessions/{sid}/export")
    async def api_session_export(request: Request, sid: str) -> Response:
        identity, err = await _require_identity(request)
        if err is not None or identity is None:
            return err if err is not None else _unauthorized()
        not_ready = _require_ready()
        if not_ready is not None:
            return not_ready
        try:
            exported = await web_chat.export_session(identity.user_id, sid)
        except web_chat.WebChatError as exc:
            return _web_chat_error_response(exc)
        return Response(
            content=exported.data,
            media_type=exported.content_type,
            headers={
                "Content-Disposition": _attachment_disposition(exported.filename),
                "X-Content-Type-Options": "nosniff",
                "Cache-Control": "no-store",
            },
        )

    @router.get("/api/files/{artifact_id}")
    async def api_file_download(request: Request, artifact_id: str) -> Response:
        identity, err = await _require_identity(request)
        if err is not None or identity is None:
            return err if err is not None else _unauthorized()
        not_ready = _require_ready()
        if not_ready is not None:
            return not_ready
        try:
            art = await web_chat.get_download_artifact(identity.user_id, artifact_id)
        except web_chat.WebChatError as exc:
            return _web_chat_error_response(exc)
        return Response(
            content=art.data,
            media_type=art.media_type,
            headers={
                "Content-Disposition": _disposition(art.filename, inline=art.inline),
                "Content-Security-Policy": "sandbox",
                "X-Content-Type-Options": "nosniff",
                "Cache-Control": "no-store",
            },
        )

    @router.post("/api/sessions")
    async def api_create_session(request: Request) -> JSONResponse:
        identity, err = await _require_identity(request)
        if err is not None or identity is None:
            return err if err is not None else _unauthorized()
        csrf_err = _check_csrf(request)
        if csrf_err is not None:
            return csrf_err
        not_ready = _require_ready()
        if not_ready is not None:
            return not_ready
        body, parse_err = await _parse_json_model(request, CreateSessionRequest, allow_empty=True)
        if parse_err is not None or body is None:
            return parse_err if parse_err is not None else _json({"error": "validation_error"}, status_code=422)
        try:
            data = await web_chat.create_session(identity.user_id, title=body.title)
        except web_chat.WebChatError as exc:
            return _web_chat_error_response(exc)
        return _json(data.model_dump(mode="json"), status_code=201)

    @router.post("/api/sessions/{sid}/activate")
    async def api_activate_session(request: Request, sid: str) -> JSONResponse:
        identity, err = await _require_identity(request)
        if err is not None or identity is None:
            return err if err is not None else _unauthorized()
        csrf_err = _check_csrf(request)
        if csrf_err is not None:
            return csrf_err
        not_ready = _require_ready()
        if not_ready is not None:
            return not_ready
        try:
            data = await web_chat.activate_session(identity.user_id, sid)
        except web_chat.WebChatError as exc:
            return _web_chat_error_response(exc)
        return _json(data.model_dump(mode="json"), status_code=200)

    @router.post("/api/stop")
    async def api_stop(request: Request) -> JSONResponse:
        identity, err = await _require_identity(request)
        if err is not None or identity is None:
            return err if err is not None else _unauthorized()
        csrf_err = _check_csrf(request)
        if csrf_err is not None:
            return csrf_err
        not_ready = _require_ready()
        if not_ready is not None:
            return not_ready
        body, parse_err = await _parse_json_model(request, StopRequest)
        if parse_err is not None or body is None:
            return parse_err if parse_err is not None else _json({"error": "validation_error"}, status_code=422)
        data = await web_chat.stop_session_turn(identity.user_id, body.session_id)
        return _json(data.model_dump(mode="json"), status_code=200)

    @router.post("/api/sessions/{sid}/files")
    async def api_upload_session_files(request: Request, sid: str) -> JSONResponse:
        identity, err = await _require_identity(request)
        if err is not None or identity is None:
            return err if err is not None else _unauthorized()
        content_type = (request.headers.get("content-type") or "").split(";", 1)[0].strip().lower()
        if content_type != "multipart/form-data":
            return _json({"error": "unsupported_media_type"}, status_code=415)
        origin_err = _check_origin(request)
        if origin_err is not None:
            return origin_err
        not_ready = _require_ready()
        if not_ready is not None:
            return not_ready
        if not await web_chat.check_session_exists(identity.user_id, sid):
            return _json({"error": "not_found"}, status_code=404)

        max_files = config.QQ_FILE_MAX_PER_MESSAGE
        limit_mb = config.QQ_FILE_MAX_MB_OWNER if identity.is_owner else config.QQ_FILE_MAX_MB_MEMBER
        per_file_limit = (limit_mb * 1024 * 1024) if max_file_bytes is None else max(1, int(max_file_bytes))
        body_limit = (
            (max_files * per_file_limit + _MULTIPART_OVERHEAD_BYTES)
            if max_file_upload_bytes is None
            else max(1, int(max_file_upload_bytes))
        )
        uploaded, parse_err = await _parse_multipart_files(
            request,
            max_body_bytes=body_limit,
            max_file_bytes=per_file_limit,
            max_files=max_files,
        )
        if parse_err is not None:
            return parse_err
        try:
            saved = await web_chat.upload_session_files(identity, sid, uploaded, max_file_bytes=per_file_limit)
        except web_chat.WebChatError as exc:
            return _web_chat_error_response(exc)
        return _json({"files": [{"name": item.name, "size": item.size, "seq": item.seq} for item in saved]}, 201)

    @router.post("/api/messages")
    async def api_send_message(request: Request) -> JSONResponse:
        identity, err = await _require_identity(request)
        if err is not None or identity is None:
            return err if err is not None else _unauthorized()
        mode, csrf_err = _check_message_csrf(request)
        if csrf_err is not None or mode is None:
            return csrf_err if csrf_err is not None else _json({"error": "unsupported_media_type"}, status_code=415)
        not_ready = _require_ready()
        if not_ready is not None:
            return not_ready
        images: list[web_chat.UploadedImage] = []
        per_image_limit: int | None = None
        if mode == "json":
            body, parse_err = await _parse_json_model(request, SendMessageRequest)
            if parse_err is not None or body is None:
                return parse_err if parse_err is not None else _json({"error": "validation_error"}, status_code=422)
        else:
            max_images = config.QQ_IMAGE_MAX_PER_MESSAGE
            per_image_limit = (
                (config.QQ_IMAGE_MAX_MB * 1024 * 1024) if max_image_bytes is None else max(1, int(max_image_bytes))
            )
            body_limit = (
                (max_images * per_image_limit + _MULTIPART_OVERHEAD_BYTES)
                if max_upload_bytes is None
                else max(1, int(max_upload_bytes))
            )
            body, images, parse_err = await _parse_multipart_message(
                request,
                max_body_bytes=body_limit,
                max_image_bytes=per_image_limit,
                max_images=max_images,
            )
            if parse_err is not None or body is None:
                return parse_err if parse_err is not None else _json({"error": "validation_error"}, status_code=422)
        try:
            data = await web_chat.submit_message(identity, body, images=images, max_image_bytes=per_image_limit)
        except web_chat.WebChatError as exc:
            return _web_chat_error_response(exc)
        return _json(data.model_dump(mode="json"), status_code=202)

    @router.get("/api/sessions/{sid}/stream")
    async def api_session_stream(request: Request, sid: str, after_seq: int | None = None) -> Response:
        identity, err = await _require_identity(request)
        if err is not None or identity is None:
            return err if err is not None else _unauthorized()
        not_ready = _require_ready()
        if not_ready is not None:
            return not_ready
        uid = identity.user_id
        if not await web_chat.check_session_exists(uid, sid):
            return _json({"error": "not_found"}, status_code=404)

        token = request.cookies.get(cookie_name())
        sub = web_hub.get_hub().subscribe(uid, sid)
        try:
            hello = await web_chat.build_hello_event(uid, sid)
        except Exception:
            web_hub.get_hub().unsubscribe(sub)
            raise

        # 游标优先级：Last-Event-ID > after_seq > latest_seq（无补推）
        last_header_id = _parse_nonneg_int(request.headers.get("last-event-id"))
        if last_header_id is not None:
            replay_from: int | None = last_header_id
        elif after_seq is not None and after_seq >= 0:
            replay_from = int(after_seq)
        else:
            replay_from = None

        async def _stream():
            cursor = replay_from if replay_from is not None else hello.latest_seq
            was_running = hello.running is not None and hello.running.session_id == sid
            try:
                yield "retry: 3000\n\n"
                yield _format_sse("hello", hello.model_dump(mode="json"))
                if replay_from is not None:
                    for msg in await web_chat.read_new_display_events(sid, replay_from):
                        yield _format_sse("message", msg.model_dump(mode="json"), event_id=msg.seq)
                        cursor = msg.seq

                now = time.monotonic()
                next_poll = now + poll_interval
                next_ping = now + ping_interval
                while True:
                    if await request.is_disconnected():
                        return
                    now = time.monotonic()
                    wait = max(0.0, min(next_poll, next_ping) - now)
                    try:
                        item = await asyncio.wait_for(sub.queue.get(), timeout=wait)
                        item_received = True
                    except TimeoutError:
                        item = None
                        item_received = False

                    if item_received:
                        if item is None:
                            return
                        yield _format_sse(item.event, item.data, event_id=item.event_id)
                        if item.event in ("auth_revoked", "session_gone"):
                            return

                    if await request.is_disconnected():
                        return

                    now = time.monotonic()
                    if now >= next_poll:
                        for msg in await web_chat.read_new_display_events(sid, cursor):
                            yield _format_sse("message", msg.model_dump(mode="json"), event_id=msg.seq)
                            cursor = msg.seq
                        rt = web_chat.current_running_turn(uid)
                        is_running = rt is not None and rt.session_id == sid
                        if rt is not None and is_running and not was_running:
                            yield _format_sse(
                                "turn_start",
                                TurnStartEvent(session_id=sid, source=rt.source).model_dump(mode="json"),
                            )
                        elif was_running and not is_running:
                            # 先二次排空新落盘事件，再发 turn_end(latest_seq)
                            for msg in await web_chat.read_new_display_events(sid, cursor):
                                yield _format_sse("message", msg.model_dump(mode="json"), event_id=msg.seq)
                                cursor = msg.seq
                            latest_seq = await web_chat.get_last_seq(sid)
                            yield _format_sse(
                                "turn_end",
                                TurnEndEvent(session_id=sid, latest_seq=latest_seq).model_dump(mode="json"),
                            )
                        was_running = is_running
                        next_poll = time.monotonic() + poll_interval

                    if now >= next_ping:
                        auth, _ident = await asyncio.to_thread(web_auth.authenticate_identity, token)
                        if auth.status != "ok":
                            reason: Literal["unauthorized", "forbidden"] = (
                                "forbidden" if auth.status == "forbidden" else "unauthorized"
                            )
                            yield _format_sse("auth_revoked", AuthRevokedEvent(reason=reason).model_dump(mode="json"))
                            return
                        if not await web_chat.check_session_exists(uid, sid):
                            yield _format_sse(
                                "session_gone",
                                SessionGoneEvent(session_id=sid, reason="archived").model_dump(mode="json"),
                            )
                            return
                        yield ": ping\n\n"
                        next_ping = time.monotonic() + ping_interval
            except asyncio.CancelledError:
                return
            finally:
                web_hub.get_hub().unsubscribe(sub)

        return StreamingResponse(
            _stream(),
            media_type="text/event-stream; charset=utf-8",
            headers=_SSE_HEADERS,
        )

    index_path = _resolve_dist_file(static_root, "index.html")
    if index_path is None:
        logger.error("[plugins._web_app] 未找到前端构建产物 web/dist/index.html，网页入口将降级返回 503")

    @router.get("/", include_in_schema=False)
    def serve_root() -> Response:
        return _serve_index(static_root)

    @router.get("/index.html", include_in_schema=False)
    def serve_index_html() -> Response:
        return _serve_index(static_root)

    @router.get("/assets/{asset_path:path}", include_in_schema=False)
    def serve_asset(asset_path: str) -> Response:
        target = _resolve_dist_file(static_root / "assets", asset_path)
        if target is None:
            return Response(status_code=404, headers=_NO_STORE_HEADERS)
        try:
            content = target.read_bytes()
        except OSError:
            return Response(status_code=404, headers=_NO_STORE_HEADERS)
        return Response(content=content, media_type=_guess_static_mime(target), headers=_ASSET_HEADERS)

    return router


def mount_routes(
    app: FastAPI,
    *,
    limiter: web_auth.LoginRateLimiter | None = None,
    static_dir: Path | None = None,
    sse_poll_interval: float | None = None,
    sse_ping_interval: float | None = None,
    max_upload_bytes: int | None = None,
    max_image_bytes: int | None = None,
    max_file_bytes: int | None = None,
    max_file_upload_bytes: int | None = None,
) -> bool:
    """幂等挂载网页认证路由与静态占位页；已挂载过则返回 False。"""
    if getattr(app.state, _MOUNTED_ATTR, False):
        return False
    app.include_router(
        build_router(
            limiter=limiter,
            static_dir=static_dir,
            sse_poll_interval=sse_poll_interval,
            sse_ping_interval=sse_ping_interval,
            max_upload_bytes=max_upload_bytes,
            max_image_bytes=max_image_bytes,
            max_file_bytes=max_file_bytes,
            max_file_upload_bytes=max_file_upload_bytes,
        )
    )
    setattr(app.state, _MOUNTED_ATTR, True)
    return True


def build_app(
    *,
    limiter: web_auth.LoginRateLimiter | None = None,
    static_dir: Path | None = None,
    sse_poll_interval: float | None = None,
    sse_ping_interval: float | None = None,
    max_upload_bytes: int | None = None,
    max_image_bytes: int | None = None,
    max_file_bytes: int | None = None,
    max_file_upload_bytes: int | None = None,
) -> FastAPI:
    """构建独立 FastAPI 应用（关闭全部文档端点），供离线单测直接挂载调用。"""
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    mount_routes(
        app,
        limiter=limiter,
        static_dir=static_dir,
        sse_poll_interval=sse_poll_interval,
        sse_ping_interval=sse_ping_interval,
        max_upload_bytes=max_upload_bytes,
        max_image_bytes=max_image_bytes,
        max_file_bytes=max_file_bytes,
        max_file_upload_bytes=max_file_upload_bytes,
    )
    return app
