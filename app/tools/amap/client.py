import json
import re
from typing import Any

import httpx

from app import config

_BASE = "https://restapi.amap.com"
_client: httpx.AsyncClient | None = None
_KEY_RE = re.compile(r"(key=)[^&\s'\"`]+")


def redact(text: str) -> str:
    redacted = _KEY_RE.sub(r"\1***", text)
    key = getattr(config, "AMAP_API_KEY", None)
    if key and key in redacted:
        redacted = redacted.replace(key, "***")
    return redacted


def _get_client() -> httpx.AsyncClient:
    global _client
    if _client is None:
        _client = httpx.AsyncClient(
            base_url=_BASE,
            timeout=30.0,
            follow_redirects=True,
        )
    return _client


def set_client(client: httpx.AsyncClient | None) -> None:
    global _client
    _client = client


async def aclose() -> None:
    global _client
    if _client is not None:
        await _client.aclose()
        _client = None


def validate_config() -> None:
    key = getattr(config, "AMAP_API_KEY", None)
    if not key or str(key).startswith("${"):
        raise ValueError("AMAP_API_KEY 未配置或配置无效，请在 .env 中设置 AMAP_API_KEY。")


async def get(path: str, params: dict) -> tuple[dict[str, Any] | None, str | None]:
    """请求高德 REST 接口。成功返回 (响应 JSON 对象, None)，失败返回 (None, 错误信息)：两者恰好一个是 None。

    调用方用 if data is None 判失败（而不是 if err），这样 mypy 能把 data 收窄成 dict。
    响应能解析成 JSON 但不是对象（null、数组、字符串……）也算失败，否则调用方取 data["status"] 会抛 TypeError。
    """
    validate_config()
    key = config.AMAP_API_KEY
    try:
        resp = await _get_client().get(path, params={**params, "key": key})
        resp.raise_for_status()
        body = resp.json()
    except (httpx.HTTPError, json.JSONDecodeError) as e:
        return None, f"Request failed: {redact(str(e))}"
    if not isinstance(body, dict):
        return None, f"Request failed: unexpected response (expected a JSON object, got {type(body).__name__})"
    return body, None
