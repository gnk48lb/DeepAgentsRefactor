"""高德客户端与工具在「响应是合法 JSON、但不是对象」时的行为。

app/tools/amap/client.get 的约定：成功返回 (dict, None)，失败返回 (None, 错误信息)。
响应体是 null / 数组 / 字符串 / 数字时，以前 client 会把它当成功原样返回，调用方取 data["status"] 抛 TypeError，
最后变成「工具 'xxx' 执行出错: ...」这种外层包装；现在统一回成 {"error": "Request failed: ..."}，和 HTTP 错误、非法 JSON 一个口径。

离线：httpx.MockTransport，不发真实请求，不需要真实 AMAP_API_KEY。
"""

import json

import httpx
import pytest

import app.tools.amap as amap
import app.tools.amap.client as amap_client
from app import config

_NOT_OBJECT = "Request failed: unexpected response (expected a JSON object, got {})"


def _json_response(raw: bytes) -> httpx.Response:
    return httpx.Response(200, content=raw, headers={"content-type": "application/json"})


@pytest.fixture
async def install_handler(monkeypatch):
    """装一个 MockTransport 版的 httpx 客户端；用完关掉并恢复成默认（下次用到时懒加载真实客户端）。"""
    monkeypatch.setattr(config, "AMAP_API_KEY", "TEST_KEY_FOR_OFFLINE_TEST")
    clients: list[httpx.AsyncClient] = []

    def install(handler):
        c = httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="https://restapi.amap.com")
        clients.append(c)
        amap_client.set_client(c)

    yield install
    amap_client.set_client(None)
    for c in clients:
        await c.aclose()


@pytest.mark.parametrize(
    ("raw", "type_name"),
    [(b"null", "NoneType"), (b"[]", "list"), (b'"oops"', "str"), (b"123", "int")],
)
async def test_client_get_rejects_non_object_json(install_handler, raw, type_name):
    install_handler(lambda request: _json_response(raw))
    data, err = await amap_client.get("/v3/ip", {"ip": "1.1.1.1"})
    assert data is None
    assert err == _NOT_OBJECT.format(type_name)


async def test_client_get_object_ok(install_handler):
    install_handler(lambda request: _json_response(b'{"status": "1", "info": "OK"}'))
    data, err = await amap_client.get("/v3/ip", {"ip": "1.1.1.1"})
    assert data == {"status": "1", "info": "OK"}
    assert err is None


async def test_tool_null_body_returns_error_json(install_handler):
    install_handler(lambda request: _json_response(b"null"))
    tools = {t.name: t for t in amap.get_tools()}
    res = json.loads(await tools["maps_ip_location"].ainvoke({"ip": "1.1.1.1"}))
    assert res == {"error": _NOT_OBJECT.format("NoneType")}


async def test_route_geocode_null_body(install_handler):
    """文字起点地理编码拿到 null：路线工具回 geocode 失败的错误，不再去请求路线接口。"""
    paths = []

    def handler(request: httpx.Request) -> httpx.Response:
        paths.append(request.url.path)
        return _json_response(b"null")

    install_handler(handler)
    tools = {t.name: t for t in amap.get_tools()}
    res = json.loads(await tools["maps_route_walking"].ainvoke({"origin": "起点文字", "destination": "116.48,39.99"}))
    assert res == {"error": "Failed to geocode origin '起点文字': " + _NOT_OBJECT.format("NoneType")}
    assert paths == ["/v3/geocode/geo"]


async def test_weather_name_geocode_list_body(install_handler):
    """天气按城市名查询时先地理编码；编码接口回数组：直接报错，不拿空 adcode 去查天气。"""
    paths = []

    def handler(request: httpx.Request) -> httpx.Response:
        paths.append(request.url.path)
        return _json_response(b"[]")

    install_handler(handler)
    tools = {t.name: t for t in amap.get_tools()}
    res = json.loads(await tools["maps_weather"].ainvoke({"city": "北京"}))
    assert res == {"error": "Failed to geocode city '北京': " + _NOT_OBJECT.format("list")}
    assert paths == ["/v3/geocode/geo"]
