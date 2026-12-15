"""
tests/smoke_vision.py

主管原生识图的离线冒烟测试：不需要 API Key / 网络 / Docker / Milvus。
  V0  配置默认值与夹紧
  V1  image_stash：LRU、滑动 TTL、clear_session、evict、reset、跨用户 / 会话隔离、stats 不含内容
  V2  水合：窗口、标号、先图后文、过期占位、不改原对象、同步 / 异步中间件、模型拒图踢图
  V3  真实链路（真实 chat_service + SessionStore + 严格 msgpack 的 checkpointer + 真实中间件 + 记录消息的假模型）：
      纯图一轮、不检索 / 不提取记忆、事件 payload、两个库里没有图片字节 / URL / 引用 id、文字追问仍看得到原图、清空后退回占位
  V4  image_intake：下载错误分类、超限、重定向到内网、坏字节、像素超限、超张数、data URI、EXIF 转正、错误文案不含 URL
  V5  chat_service：图文 + 多图、任一张失败不写事件不调模型、/reset 与归档清空暂存、bind_event 与 emit_event 之间没有 await
  V6  模型拒图：本轮回明确文案、暂存清空、下一轮纯文字追问退回占位
V7（插话带图）在 tests/smoke_steering.py 的 T13；V8 / V9 / V10 见后面各场景。
"""

import ast
import asyncio
import base64
import contextlib
import inspect
import io
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import traceback
import types
from pathlib import Path
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

# 本机 .env 里可能是 DEPLOY_MODE=cloud / 真实的 Modal 令牌 / 定时任务开关：load_dotenv 不覆盖已有的环境变量，所以下面几行能压过它。
os.environ["DEPLOY_MODE"] = "desktop"
os.environ["MODAL_DISABLED"] = "true"
os.environ["SCHEDULER_ENABLED"] = "false"

import httpx
from deepagents import (
    GeneralPurposeSubagentProfile,
    HarnessProfile,
    create_deep_agent,
    register_harness_profile,
)
from langchain.agents.middleware import ModelRequest, ToolCallLimitMiddleware
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from PIL import Image

# ── 桩模块：必须在 import app.services.chat_service 之前安装，避免 import 时需要 API Key / Milvus（同 smoke_chat_service）──
# injector 是真实的；它依赖的 memory.store 换成记录调用的桩（search_memory 只记 query，返回空）。
import app
import app.agents
import app.memory
import app.services


def _stub(pkg, name, **attrs):
    m = types.ModuleType(f"{pkg.__name__}.{name}")
    for k, v in attrs.items():
        setattr(m, k, v)
    sys.modules[m.__name__] = m
    setattr(pkg, name, m)
    return m


SEARCH_CALLS: list = []  # memory_store.search_memory 收到的 query
MEM_CALLS: list = []  # extractor.extract_and_store_memory 收到的用户原话


def _fake_search_memory(query, top_k=3, min_score=None, *, user_id):
    SEARCH_CALLS.append(query)
    return []


async def _fake_extract_memory(user_text, *, user_id):
    MEM_CALLS.append(user_text)


_stub(app.agents, "orchestrator", build_main_agents=None)
_stub(app.memory, "store", search_memory=_fake_search_memory)
_stub(app.memory, "extractor", extract_and_store_memory=_fake_extract_memory)
_stub(app.services, "startup", run_global_database_init=lambda: None)

from app import config  # noqa: E402
from app.infra import checkpointer, modal_sandbox, sandbox, session_store  # noqa: E402
from app.infra.session_store import SessionStore  # noqa: E402
from app.runtime import image_stash as stash  # noqa: E402
from app.services import chat_service as cs  # noqa: E402
from app.services import file_staging, image_intake  # noqa: E402
from app.utils.context import RequestContext, request_context  # noqa: E402
from app.utils.identity import owner_identity  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MB = 1024 * 1024
ID = owner_identity()
OWNER = ID.user_id


# ═════════════════════════════════════════════════════════════════════
# 夹具：用 PIL 现生成真实的微型图片
# ═════════════════════════════════════════════════════════════════════
def _png(w=8, h=6, color=(200, 30, 30)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), color).save(buf, "PNG")
    return buf.getvalue()


def _jpeg_with_orientation(w=40, h=20, orientation=6) -> bytes:
    """横向 w×h 的 JPEG，带 EXIF 方向标记（6 = 需要顺时针转 90° 才是正的，转正后变成 h×w）。"""
    exif = Image.Exif()
    exif[0x0112] = orientation
    buf = io.BytesIO()
    Image.new("RGB", (w, h), (10, 120, 200)).save(buf, "JPEG", exif=exif)
    return buf.getvalue()


def _data_uri(raw: bytes, mime="image/png") -> str:
    return f"data:{mime};base64,{base64.b64encode(raw).decode()}"


def _decode(data_uri: str) -> Image.Image:
    assert data_uri.startswith("data:image/jpeg;base64,"), data_uri[:40]
    return Image.open(io.BytesIO(base64.b64decode(data_uri.split(",", 1)[1])))


def _raises(exc, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except exc as e:
        return e
    except Exception as e:
        raise AssertionError(f"期望 {exc.__name__}，实际 {type(e).__name__}: {e}")
    raise AssertionError(f"期望抛 {exc.__name__}，但没有抛")


class _Cfg:
    """临时改 config 属性，退出时还原。"""

    def __init__(self, **kw):
        self.kw = kw

    def __enter__(self):
        self.saved = {k: getattr(config, k) for k in self.kw}
        for k, v in self.kw.items():
            setattr(config, k, v)
        return self

    def __exit__(self, *exc):
        for k, v in self.saved.items():
            setattr(config, k, v)
        return False


class _Clock:
    """替换 image_stash._now：测试里手动拨时间。"""

    def __init__(self):
        self.t = 1000.0

    def __enter__(self):
        self._orig = stash._now
        stash._now = lambda: self.t
        return self

    def __exit__(self, *exc):
        stash._now = self._orig
        return False


class _Stash:
    """干净的暂存 + 可控的上限 / TTL / 时钟，退出时清空。"""

    def __init__(self, **cfg):
        self.cfg = {
            "VISION_STASH_MAX_ITEMS": 64,
            "VISION_STASH_TTL_SECONDS": 1800,
            "VISION_HYDRATE_RECENT_MESSAGES": 2,
            "VISION_HYDRATE_MAX_IMAGES": 8,
            **cfg,
        }

    def __enter__(self):
        stash.reset_runtime_state()
        self._cfg = _Cfg(**self.cfg).__enter__()
        self.clock = _Clock().__enter__()
        return self

    def __exit__(self, *exc):
        self.clock.__exit__(*exc)
        self._cfg.__exit__(*exc)
        stash.reset_runtime_state()
        return False


# ═════════════════════════════════════════════════════════════════════
# V0 配置默认值与夹紧（config 在 import 时解析，只能起子进程测）
# ═════════════════════════════════════════════════════════════════════
_CONFIG_KEYS = (
    "QQ_IMAGE_MAX_MB",
    "QQ_IMAGE_DOWNLOAD_TIMEOUT_SECONDS",
    "QQ_IMAGE_MAX_PER_MESSAGE",
    "VISION_IMAGE_MAX_SIDE",
    "VISION_IMAGE_QUALITY",
    "VISION_STASH_MAX_ITEMS",
    "VISION_STASH_TTL_SECONDS",
    "VISION_HYDRATE_RECENT_MESSAGES",
    "VISION_HYDRATE_MAX_IMAGES",
)


def _config_with_env(**overrides):
    env = {k: v for k, v in os.environ.items() if k not in _CONFIG_KEYS}
    env["DEPLOY_MODE"] = "desktop"
    env.update({k: str(v) for k, v in overrides.items()})
    code = (
        "import json\nfrom app import config\n"
        f"print(json.dumps({{k: getattr(config, k) for k in {list(_CONFIG_KEYS)!r}}}))"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True, encoding="utf-8"
    )
    assert out.returncode == 0, out.stderr[-500:]
    return json.loads(out.stdout.strip().splitlines()[-1])


def test_v0_config():
    d = _config_with_env()
    assert d == {
        "QQ_IMAGE_MAX_MB": 10,
        "QQ_IMAGE_DOWNLOAD_TIMEOUT_SECONDS": 15,
        "QQ_IMAGE_MAX_PER_MESSAGE": 4,
        "VISION_IMAGE_MAX_SIDE": 1600,
        "VISION_IMAGE_QUALITY": 85,
        "VISION_STASH_MAX_ITEMS": 64,
        "VISION_STASH_TTL_SECONDS": 1800,
        "VISION_HYDRATE_RECENT_MESSAGES": 2,
        "VISION_HYDRATE_MAX_IMAGES": 8,
    }, d
    lo = _config_with_env(**{k: -5 for k in _CONFIG_KEYS})
    assert lo == {
        "QQ_IMAGE_MAX_MB": 1,
        "QQ_IMAGE_DOWNLOAD_TIMEOUT_SECONDS": 5,
        "QQ_IMAGE_MAX_PER_MESSAGE": 1,
        "VISION_IMAGE_MAX_SIDE": 512,
        "VISION_IMAGE_QUALITY": 50,
        "VISION_STASH_MAX_ITEMS": 4,
        "VISION_STASH_TTL_SECONDS": 60,
        "VISION_HYDRATE_RECENT_MESSAGES": 1,
        "VISION_HYDRATE_MAX_IMAGES": 1,
    }, lo
    hi = _config_with_env(**{k: 10**9 for k in _CONFIG_KEYS})
    assert hi == {
        "QQ_IMAGE_MAX_MB": 50,
        "QQ_IMAGE_DOWNLOAD_TIMEOUT_SECONDS": 120,
        "QQ_IMAGE_MAX_PER_MESSAGE": 9,
        "VISION_IMAGE_MAX_SIDE": 4096,
        "VISION_IMAGE_QUALITY": 95,
        "VISION_STASH_MAX_ITEMS": 1024,
        "VISION_STASH_TTL_SECONDS": 86400,
        "VISION_HYDRATE_RECENT_MESSAGES": 5,
        "VISION_HYDRATE_MAX_IMAGES": 16,
    }, hi
    junk = _config_with_env(**{k: "abc" for k in _CONFIG_KEYS})
    assert junk == d, junk


# ═════════════════════════════════════════════════════════════════════
# V1 image_stash
# ═════════════════════════════════════════════════════════════════════
def test_v1_stash():
    with _Stash(VISION_STASH_MAX_ITEMS=4, VISION_STASH_TTL_SECONDS=60) as env:
        # 引用 id 是不透明的 uuid4 hex，与内容无关
        r1 = stash.put("u1", "s1", ["data:image/jpeg;base64,AAA"])
        assert len(r1) == 1 and len(r1[0]) == 32 and all(c in "0123456789abcdef" for c in r1[0])
        assert stash.resolve(r1[0]) == "data:image/jpeg;base64,AAA"
        assert "AAA" not in r1[0]

        # LRU：超出上限淘汰最久没用的；resolve 会把条目移到尾部
        stash.reset_runtime_state()
        a, b, c, d = (stash.put("u1", "s1", [f"uri-{n}"])[0] for n in "abcd")
        assert stash.stats()["items"] == 4
        assert stash.resolve(a) == "uri-a"  # a 变成最新
        e = stash.put("u1", "s1", ["uri-e"])[0]
        assert stash.resolve(b) is None, "最久没用的 b 被淘汰"
        assert all(stash.resolve(r) for r in (a, c, d, e))
        assert stash.stats()["items"] == 4
        # 一次放进比上限还多：只留最新的 4 张
        stash.reset_runtime_state()
        refs = stash.put("u1", "s1", [f"u{n}" for n in range(6)])
        assert stash.stats()["items"] == 4 and stash.resolve(refs[0]) is None and stash.resolve(refs[5]) == "u5"

        # 空闲滑动 TTL：用到即续期，闲置超时才丢
        stash.reset_runtime_state()
        env.clock.t = 1000.0
        ref = stash.put("u1", "s1", ["x"])[0]
        env.clock.t = 1050.0
        assert stash.resolve(ref) == "x"  # 续到 1110
        env.clock.t = 1100.0
        assert stash.resolve(ref) == "x"  # 再续到 1160
        env.clock.t = 1161.0
        assert stash.resolve(ref) is None, "空闲超过 TTL 后丢弃"
        assert stash.stats()["items"] == 0, "过期条目在 resolve 时就被移除"

        # 过期条目也会在下一次 put 时被清掉
        stash.reset_runtime_state()
        env.clock.t = 2000.0
        stash.put("u1", "s1", ["old"])
        env.clock.t = 2100.0
        stash.put("u1", "s1", ["new"])
        assert stash.stats()["items"] == 1

        # 别的用户 / 会话取不到，而且这次失败的取用不会续期也不会删掉它
        stash.reset_runtime_state()
        ref = stash.put("u1", "s1", ["mine"])[0]
        assert stash.resolve(ref, user_id="u2") is None
        assert stash.resolve(ref, session_id="s2") is None
        assert stash.resolve(ref, user_id="u1", session_id="s2") is None
        assert stash.resolve(ref, user_id="u1", session_id="s1") == "mine"
        assert stash.resolve(ref) == "mine"

        # evict / clear_session / reset
        stash.reset_runtime_state()
        x = stash.put("u1", "s1", ["1", "2"])
        y = stash.put("u1", "s2", ["3"])
        stash.bind_event("s1", 7, x)
        stash.bind_event("s2", 9, y)
        stash.evict([x[0], "不存在的引用"])
        assert stash.resolve(x[0]) is None and stash.resolve(x[1]) == "2"
        stash.clear_session("s1")
        assert stash.resolve(x[1]) is None and stash.resolve(y[0]) == "3"
        assert stash.refs_for_event("s1", 7) == () and stash.refs_for_event("s2", 9) == y
        stash.reset_runtime_state()
        assert stash.stats() == {"items": 0, "events": 0} and stash.refs_for_event("s2", 9) == ()

        # 事件绑定：同步可取；图片全没了的绑定会在下一次 put 时被清掉（条数不会无限涨）
        stash.reset_runtime_state()
        r = stash.put("u1", "s1", ["p"])
        stash.bind_event("s1", 1, r)
        assert stash.refs_for_event("s1", 1) == r and stash.refs_for_event("s1", 2) == ()
        stash.evict(r)
        stash.put("u1", "s1", ["q"])
        assert stash.refs_for_event("s1", 1) == () and stash.stats()["events"] == 0

        # stats / repr 不含内容
        stash.reset_runtime_state()
        stash.put("u1", "s1", ["data:image/jpeg;base64,SECRETBYTES"])
        assert "SECRETBYTES" not in json.dumps(stash.stats())
        assert "SECRETBYTES" not in repr(stash._items), "条目的 repr 不含内容"
        assert set(stash.stats()) == {"items", "events"}


def test_v1_rejection_detection():
    class Err(Exception):
        def __init__(self, status=None, code=None):
            super().__init__("boom")
            if status is not None:
                self.status_code = status
            if code is not None:
                self.code = code

    for s in (400, 413, 422):
        assert stash.is_image_rejection(Err(status=s)), s
        assert stash.is_image_rejection(Err(code=s)), s
    for s in (200, 401, 429, 500, 503):
        assert not stash.is_image_rejection(Err(status=s)), s
    assert not stash.is_image_rejection(RuntimeError("x"))
    assert not stash.is_image_rejection(Err(status="400")), "只认整数"
    assert not stash.is_image_rejection(Err(status=True)), "bool 不是状态码"
    try:
        try:
            raise Err(status=400)
        except Err as inner:
            raise RuntimeError("wrapped") from inner
    except RuntimeError as outer:
        assert stash.is_image_rejection(outer), "__cause__ 上的状态码也算"


# ═════════════════════════════════════════════════════════════════════
# V2 水合
# ═════════════════════════════════════════════════════════════════════
def _img_msg(refs, text="[用户发送了 1 张图片]"):
    return HumanMessage(content=text, name="user", additional_kwargs={"image_refs": list(refs)})


def test_v2_hydrate_basics():
    with _Stash():
        (r1,) = stash.put("u1", "s1", ["data:image/jpeg;base64,ONE"])
        msg = _img_msg([r1], "[附 1 张图片]\n这是什么")
        out = stash.hydrate_messages([msg], user_id="u1", session_id="s1")
        assert out[0] is not msg and isinstance(out[0], HumanMessage)
        c = out[0].content
        # 先图后文；单张图没有 [图N] 标号；图片块是 OpenAI 风格的 image_url
        assert c == [
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,ONE"}},
            {"type": "text", "text": "[附 1 张图片]\n这是什么"},
        ], c
        assert out[0].name == "user" and out[0].additional_kwargs == {"image_refs": [r1]}
        # 不改原对象
        assert msg.content == "[附 1 张图片]\n这是什么" and isinstance(msg.content, str)

        # 多张：每张图前一个 [图N] 文字块
        refs = stash.put("u1", "s1", ["data:image/jpeg;base64,A", "data:image/jpeg;base64,B"])
        out = stash.hydrate_messages([_img_msg(refs, "[用户发送了 2 张图片]")], user_id="u1", session_id="s1")
        types = [b["type"] for b in out[0].content]
        assert types == ["text", "image_url", "text", "image_url", "text"], types
        assert [b.get("text") for b in out[0].content if b["type"] == "text"] == [
            "[图1]",
            "[图2]",
            "[用户发送了 2 张图片]",
        ]
        assert out[0].content[1]["image_url"]["url"].endswith(",A") and out[0].content[3]["image_url"]["url"].endswith(
            ",B"
        )

        # content 已经是 list：图片块放最前，原有块保持顺序
        (r2,) = stash.put("u1", "s1", ["data:image/jpeg;base64,C"])
        listy = HumanMessage(
            content=[{"type": "text", "text": "第一块"}, {"type": "text", "text": "第二块"}],
            additional_kwargs={"image_refs": [r2]},
        )
        out = stash.hydrate_messages([listy], user_id="u1", session_id="s1")
        assert [b["type"] for b in out[0].content] == ["image_url", "text", "text"]
        assert [b.get("text") for b in out[0].content[1:]] == ["第一块", "第二块"]
        assert len(listy.content) == 2, "原对象不变"


def test_v2_window_and_expiry():
    with _Stash() as env:
        refs = [stash.put("u1", "s1", [f"data:image/jpeg;base64,I{n}"])[0] for n in range(3)]
        msgs = [
            _img_msg([refs[0]], "第一张"),
            AIMessage(content="好的"),
            _img_msg([refs[1]], "第二张"),
            AIMessage(content="嗯"),
            _img_msg([refs[2]], "第三张"),
        ]
        sent: set = set()
        out = stash.hydrate_messages(msgs, user_id="u1", session_id="s1", sent_refs=sent)
        # 默认窗口 2 条：最近两条带图的还原；最老的保留占位并注明不可见
        assert isinstance(out[4].content, list) and isinstance(out[2].content, list)
        assert out[0].content == f"第一张\n{stash.UNAVAILABLE_NOTE}", out[0].content
        assert sent == {refs[1], refs[2]}
        # 非 Human 消息保持同一个对象，不产生 SystemMessage
        assert out[1] is msgs[1] and out[3] is msgs[3]
        assert not any(isinstance(m, SystemMessage) for m in out)
        assert [type(m) for m in out] == [type(m) for m in msgs]
        # 原对象一个字节都没改
        assert all(isinstance(m.content, str) for m in msgs)
        # 窗口外的图不会被取用（也就不会续期）：把它的 TTL 拨到快过期，水合之后它仍然会按原时间过期
        env.clock.t += 1790
        out = stash.hydrate_messages(msgs, user_id="u1", session_id="s1")
        env.clock.t += 20  # 距最初 put 已过 1810 秒；最近两张在上一次水合时续期过，第一张没有
        assert stash.resolve(refs[0]) is None and stash.resolve(refs[2]) is not None

        # recent / max_images 参数
        stash.reset_runtime_state()
        a = stash.put("u1", "s1", ["data:image/jpeg;base64,A1", "data:image/jpeg;base64,A2"])
        b = stash.put("u1", "s1", ["data:image/jpeg;base64,B1", "data:image/jpeg;base64,B2"])
        m2 = [_img_msg(a, "旧"), _img_msg(b, "新")]
        out = stash.hydrate_messages(m2, user_id="u1", session_id="s1", recent=1)
        assert isinstance(out[1].content, list) and out[0].content.endswith(stash.UNAVAILABLE_NOTE)
        out = stash.hydrate_messages(m2, user_id="u1", session_id="s1", recent=5, max_images=3)
        n_imgs = lambda m: sum(1 for blk in m.content if isinstance(blk, dict) and blk["type"] == "image_url")
        assert n_imgs(out[1]) == 2 and n_imgs(out[0]) == 1, "图片总数上限 3，新的优先"
        assert out[0].content[-1] == {"type": "text", "text": f"旧\n{stash.UNAVAILABLE_NOTE}"}, (
            "部分取回：说明追加在文字里"
        )
        assert [blk.get("text") for blk in out[0].content if blk["type"] == "text"][0] == "[图1]"

        # 部分过期：另一张取不回，保留序号并追加说明
        stash.reset_runtime_state()
        both = stash.put("u1", "s1", ["data:image/jpeg;base64,P", "data:image/jpeg;base64,Q"])
        stash.evict([both[0]])
        out = stash.hydrate_messages([_img_msg(both, "两张")], user_id="u1", session_id="s1")
        texts = [blk.get("text") for blk in out[0].content if blk["type"] == "text"]
        assert texts == ["[图2]", f"两张\n{stash.UNAVAILABLE_NOTE}"], texts

        # 全部取不回：list content 追加一个 text 块；字符串 content 追加到末尾；窗口内“取不回”的不占窗口名额
        stash.reset_runtime_state()
        dead = stash.put("u1", "s1", ["gone"])
        live1 = stash.put("u1", "s1", ["data:image/jpeg;base64,L1"])
        live2 = stash.put("u1", "s1", ["data:image/jpeg;base64,L2"])
        stash.evict(dead)
        listy = HumanMessage(content=[{"type": "text", "text": "占位"}], additional_kwargs={"image_refs": list(dead)})
        out = stash.hydrate_messages(
            [_img_msg(live1, "L1"), listy, _img_msg(live2, "L2")], user_id="u1", session_id="s1"
        )
        assert out[1].content == [{"type": "text", "text": "占位"}, {"type": "text", "text": stash.UNAVAILABLE_NOTE}]
        assert isinstance(out[0].content, list) and isinstance(out[2].content, list), "过期的那条不占窗口名额"

        # 没有带图的消息：原样返回同一批对象
        plain = [HumanMessage(content="hi"), AIMessage(content="yo"), ToolMessage(content="t", tool_call_id="1")]
        out = stash.hydrate_messages(plain, user_id="u1", session_id="s1")
        assert out == plain and all(a is b for a, b in zip(out, plain)) and out is not plain

        # 不属于当前用户 / 会话的图片视为过期
        stash.reset_runtime_state()
        (mine,) = stash.put("u1", "s1", ["data:image/jpeg;base64,M"])
        out = stash.hydrate_messages([_img_msg([mine], "x")], user_id="u2", session_id="s1")
        assert out[0].content.endswith(stash.UNAVAILABLE_NOTE)
        out = stash.hydrate_messages([_img_msg([mine], "x")], user_id="u1", session_id="s9")
        assert out[0].content.endswith(stash.UNAVAILABLE_NOTE)


def _request(messages):
    return ModelRequest(model=None, messages=messages, tools=[], state={}, runtime=None)


def test_v2_middleware_sync_and_async():
    with _Stash():
        mw = stash.build_vision_hydration_middleware()
        assert isinstance(mw, stash.VisionHydrationMiddleware)
        (ref,) = stash.put("u1", "s1", ["data:image/jpeg;base64,Z"])
        original = _img_msg([ref], "[附 1 张图片]\n看看")
        seen = []

        def handler(req):
            seen.append(req.messages)
            return AIMessage(content="ok")

        async def ahandler(req):
            seen.append(req.messages)
            return AIMessage(content="ok")

        req = _request([original])
        assert mw.wrap_model_call(req, handler).content == "ok"
        assert asyncio.run(mw.awrap_model_call(req, ahandler)).content == "ok"
        assert len(seen) == 2
        for msgs in seen:
            assert msgs[0].content[0]["type"] == "image_url", "发往模型的请求里图是展开的"
        assert req.messages == [original] and original.content == "[附 1 张图片]\n看看", "原请求与原消息不变"

        # 没有带图的消息：请求对象原样传给 handler
        plain = _request([HumanMessage(content="hi")])
        got = []
        mw.wrap_model_call(plain, lambda r: got.append(r) or AIMessage(content="x"))
        assert got[0] is plain

        # 请求上下文存在时，只还原属于当前用户 / 会话的图
        other = RequestContext(user_id="u2", session_id="s1", is_owner=False)
        with request_context(other):
            mw.wrap_model_call(req, handler)
        assert seen[-1][0].content.endswith(stash.UNAVAILABLE_NOTE), "别的用户的上下文取不到这张图"
        mine = RequestContext(user_id="u1", session_id="s1", is_owner=False)
        with request_context(mine):
            mw.wrap_model_call(req, handler)
        assert isinstance(seen[-1][0].content, list)


def test_v2_middleware_rejection_evicts():
    class Rejected(Exception):
        status_code = 400

    class ServerDown(Exception):
        status_code = 503

    with _Stash():
        mw = stash.build_vision_hydration_middleware()
        refs = stash.put("u1", "s1", ["data:image/jpeg;base64,A", "data:image/jpeg;base64,B"])
        stash.bind_event("s1", 5, refs)
        req = _request([_img_msg(refs, "两张")])

        def boom(exc_type):
            def handler(_req):
                raise exc_type("x")

            return handler

        # 5xx 不是拒图：图片留着，异常不打标记
        e = _raises(ServerDown, mw.wrap_model_call, req, boom(ServerDown))
        assert not getattr(e, "vision_rejected", False) and stash.stats()["items"] == 2

        # 400：图片被踢出暂存，异常原样抛出并带标记（同步钩子）
        e = _raises(Rejected, mw.wrap_model_call, req, boom(Rejected))
        assert getattr(e, "vision_rejected", False) is True
        assert stash.stats()["items"] == 0

        # 异步钩子同样
        refs = stash.put("u1", "s1", ["data:image/jpeg;base64,C"])
        req = _request([_img_msg(refs, "一张")])

        async def aboom(_req):
            raise Rejected("x")

        try:
            asyncio.run(mw.awrap_model_call(req, aboom))
            raise AssertionError("应抛出")
        except Rejected as e:
            assert e.vision_rejected is True
        assert stash.stats()["items"] == 0

        # 请求里没有图片时，400 与图片无关：不打标记
        e = _raises(Rejected, mw.wrap_model_call, _request([HumanMessage(content="纯文字")]), boom(Rejected))
        assert not getattr(e, "vision_rejected", False)

        # 踢掉之后，下一轮退回占位 + “当前不可见”
        seen = []
        mw.wrap_model_call(
            _request([_img_msg(refs, "一张")]), lambda r: seen.append(r.messages[0].content) or AIMessage(content="x")
        )
        assert seen[0] == f"一张\n{stash.UNAVAILABLE_NOTE}", seen


# ═════════════════════════════════════════════════════════════════════
# V4 image_intake
# ═════════════════════════════════════════════════════════════════════
URL = "https://img.example.com/c2c/abc.png?rkey=SECRETRKEY123&appid=1"


class _Net:
    """用 httpx.MockTransport 接管 file_staging 的下载客户端；handler 可随时替换，同步或 async 都行。"""

    def __init__(self, handler=None, **cfg):
        self.handler = handler or (lambda request: httpx.Response(200, content=_png()))
        self.cfg = {
            "QQ_IMAGE_MAX_MB": 10,
            "QQ_IMAGE_DOWNLOAD_TIMEOUT_SECONDS": 15,
            "QQ_IMAGE_MAX_PER_MESSAGE": 4,
            "VISION_IMAGE_MAX_SIDE": 1600,
            "VISION_IMAGE_QUALITY": 85,
            **cfg,
        }
        self.requests = []

    def __enter__(self):
        self._cfg = _Cfg(**self.cfg).__enter__()
        self._orig = file_staging._make_client
        file_staging._make_client = self._make_client
        return self

    def __exit__(self, *exc):
        file_staging._make_client = self._orig
        self._cfg.__exit__(*exc)
        return False

    def _make_client(self):
        return httpx.AsyncClient(transport=httpx.MockTransport(self._dispatch), follow_redirects=False)

    async def _dispatch(self, request):
        self.requests.append(str(request.url))
        result = self.handler(request)
        if asyncio.iscoroutine(result):
            result = await result
        return result


def _load(sources):
    """跑一次 load_images，返回 (结果, 用户可见错误文案或 None)，并检查错误文案不含 URL 的任何片段。"""
    try:
        return asyncio.run(image_intake.load_images(sources)), None
    except image_intake.ImageIntakeError as e:
        assert str(e) == e.user_message
        for leak in ("rkey", "SECRETRKEY123", "example.com", "http", "appid"):
            assert leak not in e.user_message, (leak, e.user_message)
        return None, e.user_message


def test_v4_download_success_and_resize():
    big = Image.new("RGB", (3200, 1000), (30, 90, 160))
    buf = io.BytesIO()
    big.save(buf, "PNG")
    with _Net(lambda req: httpx.Response(200, content=buf.getvalue())) as net:
        out, err = _load([URL])
        assert err is None and len(out) == 1
        im = _decode(out[0])
        assert max(im.size) == 1600 and im.size == (1600, 500), im.size
        assert net.requests == [URL]
    with _Net(VISION_IMAGE_MAX_SIDE=512):
        out, err = _load([URL])
        assert max(_decode(out[0]).size) <= 8

    # 多张按顺序返回，每张都重新编码成 JPEG
    seq = iter([_png(8, 6, (255, 0, 0)), _png(6, 8, (0, 255, 0))])
    with _Net(lambda req: httpx.Response(200, content=next(seq))):
        out, err = _load([URL, URL + "2"])
        assert err is None and [_decode(o).size for o in out] == [(8, 6), (6, 8)]


def test_v4_download_errors():
    cases = [
        (lambda req: httpx.Response(404), "图片链接已失效，请重新发送。"),
        (lambda req: httpx.Response(403), "图片链接已失效，请重新发送。"),
        (lambda req: httpx.Response(410), "图片链接已失效，请重新发送。"),
        (lambda req: httpx.Response(500), "下载失败（HTTP 500）。"),
        (lambda req: httpx.Response(200, content=b""), "图片是空的。"),
    ]
    for handler, expect in cases:
        with _Net(handler):
            out, err = _load([URL])
            assert out is None and err == expect, (err, expect)

    def read_timeout(req):
        raise httpx.ReadTimeout("slow", request=req)

    def net_error(req):
        raise httpx.ConnectError("no route", request=req)

    with _Net(read_timeout):
        assert _load([URL])[1] == "下载超时，请重新发送。"
    with _Net(net_error):
        assert _load([URL])[1] == "下载失败（网络错误）。"

    # 总期限：整条消息共用一个期限，不是每张各一个
    async def slow(req):
        await asyncio.sleep(0.3)
        return httpx.Response(200, content=_png())

    with _Net(slow, QQ_IMAGE_DOWNLOAD_TIMEOUT_SECONDS=0.45):
        out, err = _load([URL, URL + "2"])
        assert out is None and err == "下载超时，请重新发送。", err

    # 非法链接
    with _Net() as net:
        for bad in (
            "http://192.168.1.1/a.png",
            "https://localhost/a.png",
            "ftp://x.example.com/a.png",
            "https://u:p@img.example.com/a.png",
            "https://img.example.com:8443/a.png",
            "",
            "   ",
            None,
            123,
        ):
            out, err = _load([bad])
            assert err == "图片链接无效，请重新发送。", (bad, err)
        assert net.requests == [], "非法链接不得发出任何请求"


def test_v4_size_limits():
    limit = 1
    big = b"\x89PNG" + b"0" * int(1.5 * MB)
    with _Net(
        lambda req: httpx.Response(200, content=big, headers={"content-length": str(len(big))}), QQ_IMAGE_MAX_MB=limit
    ):
        out, err = _load([URL])
        assert err == "图片超过 1MB 限制，请压缩后重新发送。", err

    async def stream_big(req):
        async def gen():
            for _ in range(24):
                yield b"x" * (64 * 1024)

        return httpx.Response(200, content=gen())  # 没有 content-length：靠流式限长

    with _Net(stream_big, QQ_IMAGE_MAX_MB=limit):
        out, err = _load([URL])
        assert err == "图片超过 1MB 限制，请压缩后重新发送。", err

    # 刚好在限内但不是图片
    with _Net(lambda req: httpx.Response(200, content=b"<html>not an image</html>")):
        assert _load([URL])[1] == "图片格式无法解析或分辨率过高，请换一张再试。"

    # 像素超限（解码前按宽 × 高挡掉）：8000×6001 的 1 位 PNG 文件很小，但有 4800 万像素
    huge = io.BytesIO()
    Image.new("1", (8000, 6001)).save(huge, "PNG")
    assert len(huge.getvalue()) < MB
    with _Net(lambda req: httpx.Response(200, content=huge.getvalue())):
        assert _load([URL])[1] == "图片格式无法解析或分辨率过高，请换一张再试。"


def test_v4_redirects():
    def redirect_internal(req):
        return httpx.Response(302, headers={"location": "https://192.168.0.5/secret.png"})

    with _Net(redirect_internal) as net:
        out, err = _load([URL])
        assert err == "图片链接无效，请重新发送。" and len(net.requests) == 1, (err, net.requests)

    def redirect_loop(req):
        return httpx.Response(302, headers={"location": "https://img.example.com/next.png"})

    with _Net(redirect_loop):
        out, err = _load([URL])
        assert err == "下载失败（重定向过多）。", err

    state = {"n": 0}

    def redirect_once(req):
        state["n"] += 1
        if state["n"] == 1:
            return httpx.Response(302, headers={"location": "https://cdn.example.com/real.png"})
        return httpx.Response(200, content=_png())

    with _Net(redirect_once) as net:
        out, err = _load([URL])
        assert err is None and len(out) == 1 and len(net.requests) == 2


def test_v4_count_and_data_uri_and_exif():
    with _Net() as net:
        out, err = _load([URL] * 5)
        assert err == "一次最多发送 4 张图片，请分开发送。" and net.requests == [], "超张数：整条拒绝，不下载、不截断"
    with _Net(QQ_IMAGE_MAX_PER_MESSAGE=2) as net:
        assert _load([URL, URL, URL])[1] == "一次最多发送 2 张图片，请分开发送。"
        assert _load([])[0] == [], "没有图片 = 空列表"

    # data URI：解码后同样缩放重编码，不原样放行
    with _Net() as net:
        raw = _png(3000, 2000)
        uri = _data_uri(raw, "image/png")
        out, err = _load([uri])
        assert err is None and out[0] != uri and _decode(out[0]).size == (1600, 1067), _decode(out[0]).size
        assert net.requests == [], "data URI 不发请求"
        for bad in (
            "data:text/plain;base64,AAAA",
            "data:image/png,AAAA",
            "data:image/png;base64,@@@@",
            "data:image/png;base64,",
        ):
            assert _load([bad])[1] == "图片链接无效，请重新发送。", bad
        assert _load(["data:image/png;base64,AAAA"])[1] == "图片格式无法解析或分辨率过高，请换一张再试。", (
            "格式对但解不出图"
        )
    with _Net(QQ_IMAGE_MAX_MB=1) as net:
        huge_uri = "data:image/png;base64," + "A" * int(1.6 * MB)
        assert _load([huge_uri])[1] == "图片超过 1MB 限制，请压缩后重新发送。"

    # EXIF 方向：竖拍照片转正后宽高互换
    with _Net():
        out, err = _load([_data_uri(_jpeg_with_orientation(40, 20, 6), "image/jpeg")])
        assert err is None and _decode(out[0]).size == (20, 40), _decode(out[0]).size
        out, err = _load([_data_uri(_jpeg_with_orientation(40, 20, 1), "image/jpeg")])
        assert _decode(out[0]).size == (40, 20), "方向正常的不动"


def test_v4_errors_never_leak_url():
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        for handler in (
            lambda req: httpx.Response(404),
            lambda req: httpx.Response(500),
            lambda req: httpx.Response(200, content=b"junk"),
            lambda req: (_ for _ in ()).throw(httpx.ReadTimeout("t", request=req)),
            lambda req: (_ for _ in ()).throw(httpx.ConnectError("c", request=req)),
        ):
            with _Net(handler):
                _load([URL])
    out = printed.getvalue()
    for leak in ("SECRETRKEY123", "rkey", "img.example.com"):
        assert leak not in out, f"日志泄漏了 URL 片段 {leak!r}: {out[-300:]}"


def test_v4_file_staging_backward_compatible():
    """_download 的新参数只能是带默认值的关键字参数，默认文案逐字不变（smoke_qq_files 另有完整覆盖）。"""
    import inspect

    sig = inspect.signature(file_staging._download)
    assert sig.parameters["timeout"].default is None and sig.parameters["noun"].default == "文件"
    assert (
        sig.parameters["timeout"].kind is inspect.Parameter.KEYWORD_ONLY
        and sig.parameters["noun"].kind is inspect.Parameter.KEYWORD_ONLY
    )

    async def go(handler):
        with _Net(handler):
            chunks = []
            try:
                await file_staging._download(URL, limit=MB, on_chunk=chunks.append)
            except file_staging.FileStageError as e:
                return e.user_message
            return "ok"

    assert asyncio.run(go(lambda req: httpx.Response(404))) == "文件链接已失效，请重新发送"
    assert asyncio.run(go(lambda req: httpx.Response(200, content=b""))) == "文件是空的"
    assert (
        asyncio.run(go(lambda req: httpx.Response(302, headers={"location": "https://10.0.0.1/x"})))
        == "文件链接无效，请重新发送"
    )

    from app.utils.images import encode_image_bytes

    raw = _jpeg_with_orientation(40, 20, 6)
    default = encode_image_bytes(raw, max_side=100, quality=80)
    rotated = encode_image_bytes(raw, max_side=100, quality=80, respect_exif=True)
    size_of = lambda b64: Image.open(io.BytesIO(base64.b64decode(b64))).size
    assert size_of(default) == (40, 20), "默认不处理 EXIF：沙箱调用方的输出不变"
    assert size_of(rotated) == (20, 40)


# ═════════════════════════════════════════════════════════════════════
# 真实链路夹具：真实 chat_service + 真实 SessionStore + 生产同款严格 msgpack 的 checkpointer
#             + 真实 VisionHydrationMiddleware + 记录消息的假模型
# ═════════════════════════════════════════════════════════════════════
class VisionModel(BaseChatModel):
    """按调用次数依次返回：handler(n, messages) 优先于 steps；返回 str 当纯文字回复；handler 里可以直接抛异常。
    calls 记录每次调用收到的完整消息列表（已经是水合之后、真正发给模型的样子）。只用 ainvoke，所以只实现 _agenerate。"""

    steps: list[Any] = []
    handler: Any | None = None
    idx: int = 0
    calls: list[Any] = []

    @property
    def _llm_type(self) -> str:
        return "visionmodel"

    def bind_tools(self, tools, **kw):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kw):
        raise NotImplementedError("只用 ainvoke")

    async def _agenerate(self, messages, stop=None, run_manager=None, **kw):
        n = self.idx
        self.idx += 1
        self.calls.append(list(messages))
        out = self.handler(n, messages) if self.handler is not None else self.steps[min(n, len(self.steps) - 1)]
        if inspect.isawaitable(out):
            out = await out
        msg = out if isinstance(out, AIMessage) else AIMessage(content=str(out))
        return ChatResult(generations=[ChatGeneration(message=msg.model_copy(deep=True, update={"id": None}))])


register_harness_profile(
    "visionmodel",
    HarnessProfile(
        general_purpose_subagent=GeneralPurposeSubagentProfile(enabled=False),
        excluded_tools=frozenset({"write_file", "edit_file", "delete", "execute", "ls", "glob", "grep"}),
    ),
)


class _Chain:
    """临时目录里的真实 AsyncSqliteSaver + SessionStore，主图的中间件与生产一致 [ToolCallLimit, VisionHydration]。
    搜索记忆与记忆提取都换成记录调用的桩。用作 async 上下文管理器。"""

    def __init__(self, handler=None, steps=None, **cfg):
        self.handler, self.steps, self.cfg = handler, steps or ["好的"], cfg

    async def __aenter__(self):
        self.base = tempfile.mkdtemp(prefix="vision_")
        self.cp_path = os.path.join(self.base, "db", "checkpoints.db")
        self.db_path = os.path.join(self.base, "db", "sessions.db")
        self.saver = await checkpointer.open_checkpointer(self.cp_path)
        self.store = SessionStore(self.db_path)
        session_store.set_store(self.store)
        self.model = VisionModel(steps=list(self.steps), handler=self.handler)
        agent = create_deep_agent(
            model=self.model,
            tools=[],
            middleware=[
                ToolCallLimitMiddleware(tool_name="task", run_limit=12, exit_behavior="continue"),
                stash.build_vision_hydration_middleware(),
            ],
            checkpointer=self.saver,
        )
        cs.chat_state._agents = {"owner": agent, "member": agent}
        cs.chat_state._initialized, cs.chat_state._checkpointer = True, self.saver
        stash.reset_runtime_state()
        self.search_calls.clear()
        self.mem_calls.clear()
        self._cfg = _Cfg(**self.cfg).__enter__()
        self._orig = sandbox.reset_sandbox, modal_sandbox.reset_session
        sandbox.reset_sandbox = lambda: None
        modal_sandbox.reset_session = lambda *a, **k: None
        return self

    async def __aexit__(self, *exc):
        sandbox.reset_sandbox, modal_sandbox.reset_session = self._orig
        self._cfg.__exit__(*exc)
        cs.chat_state._agents, cs.chat_state._initialized, cs.chat_state._checkpointer = {}, False, None
        cs._reset_runtime_state()  # 清掉每用户的锁 / 信号量 / 当前轮句柄：它们不能跨 asyncio.run 复用
        await checkpointer.close_checkpointer(self.saver)
        session_store.close_store()
        self.store.close()
        shutil.rmtree(self.base, ignore_errors=True)
        return False

    search_calls = SEARCH_CALLS
    mem_calls = MEM_CALLS

    @property
    def sid(self) -> str:
        return cs.get_active_session_id(user_id=OWNER)

    def user_events(self):
        return self.store.get_events(self.sid, types=["user_message"], limit=200)

    def raw_blobs(self) -> bytes:
        """checkpoints.db 里所有 BLOB / TEXT 列拼起来：用来证明图片字节没落进 checkpoint。"""
        out = b""
        con = sqlite3.connect(self.cp_path)
        try:
            for (table,) in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall():
                for row in con.execute(f'SELECT * FROM "{table}"').fetchall():
                    for v in row:
                        out += v if isinstance(v, (bytes, bytearray)) else str(v).encode("utf-8", "replace")
        finally:
            con.close()
        return out

    def raw_sessions(self) -> str:
        """sessions.db 里所有表的所有列拼起来（payload / search_text 都在内）。"""
        out = []
        con = sqlite3.connect(self.db_path)
        try:
            for (table,) in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall():
                for row in con.execute(f'SELECT * FROM "{table}"').fetchall():
                    out.extend(str(v) for v in row)
        finally:
            con.close()
        return "\n".join(out)


def _run_chain(coro_fn):
    asyncio.run(coro_fn())


def _blocks(msg):
    """HumanMessage.content 展开成 [(type, 文字或 'IMG')]。"""
    c = msg.content
    if isinstance(c, str):
        return [("text", c)]
    return [(b["type"], "IMG" if b["type"] == "image_url" else b.get("text", "")) for b in c]


def _last_human(call):
    return [m for m in call if isinstance(m, HumanMessage)][-1]


def _images_of(msg):
    return (
        [b["image_url"]["url"] for b in msg.content if isinstance(b, dict) and b["type"] == "image_url"]
        if isinstance(msg.content, list)
        else []
    )


# ═════════════════════════════════════════════════════════════════════
# V3 真实链路：纯图一轮 → 追问仍看得到 → 暂存清掉后退回占位
# ═════════════════════════════════════════════════════════════════════
def test_v3_real_chain():
    async def scenario():
        async with _Chain(handler=lambda n, msgs: "看到了") as env:
            png = _png(64, 48, (210, 40, 40))
            r = await cs.process_message("", _data_uri(png), identity=ID)
            await asyncio.sleep(0.05)
            assert r.text == "看到了", r
            # 纯图：模型收到 [image_url, text]，占位里没有猜意图的词
            human = _last_human(env.model.calls[0])
            assert _blocks(human) == [("image_url", "IMG"), ("text", "[用户发送了 1 张图片]")], _blocks(human)
            assert human.name == "user"
            sent_uri = _images_of(human)[0]
            assert _decode(sent_uri).size == (64, 48), "发给模型的是缩放重编码后的 JPEG"
            # 纯图不检索记忆、不提取记忆
            assert env.search_calls == [], env.search_calls
            assert env.mem_calls == [], env.mem_calls
            # 事件 payload 恰为三个字段
            evs = env.user_events()
            assert len(evs) == 1 and evs[0].payload == {"text": "", "has_image": True, "image_count": 1}, evs[0].payload

            # checkpoint 里只有文字占位：没有 data:image / base64 / image_url，也没有图片内容的 base64 片段
            blob = env.raw_blobs()
            b64 = sent_uri.split(",", 1)[1]
            for needle in (b"data:image", b"base64", b"image_url", b64[:48].encode(), b64[-48:].encode()):
                assert needle not in blob, f"checkpoint 里出现了 {needle[:20]!r}"
            assert "[用户发送了 1 张图片]".encode() in blob, "占位文字在 checkpoint 里"
            # sessions.db：payload 与 search_text 不含图片字节 / URL / 引用 id
            raw = env.raw_sessions()
            refs = list(stash._items.keys())
            assert len(refs) == 1
            for needle in ("data:image", "base64", "image_url", b64[:48], refs[0], refs[0][:8]):
                assert needle not in raw, f"sessions.db 里出现了 {needle[:20]!r}"
            assert env.store.search_events(refs[0][:8], user_id=OWNER) == [], "引用 id 不会被事件检索命中"

            # 纯文字追问：窗口内仍能看到原图（模型收到的历史里，那条图片消息是展开的）
            r = await cs.process_message("它是什么颜色", identity=ID)
            assert r.text == "看到了"
            call = env.model.calls[1]
            humans = [m for m in call if isinstance(m, HumanMessage)]
            assert len(humans) == 2 and _images_of(humans[0]) == [sent_uri], "追问时原图仍在窗口里"
            assert env.search_calls == ["它是什么颜色"], "文字追问照常检索记忆（原话）"
            await asyncio.sleep(0.05)
            assert env.mem_calls == ["它是什么颜色"]

            # 暂存被清掉之后：退回占位 + “当前不可见”，不再有图片块
            stash.clear_session(env.sid)
            r = await cs.process_message("那这个呢", identity=ID)
            assert r.text == "看到了"
            call = env.model.calls[2]
            humans = [m for m in call if isinstance(m, HumanMessage)]
            assert humans[0].content == f"[用户发送了 1 张图片]\n{stash.UNAVAILABLE_NOTE}", humans[0].content
            assert all(not _images_of(m) for m in humans)
            # 图状态里的对象一路没被改过：checkpoint 里读回来的仍是纯文字占位
            state = await cs.chat_state._agents[OWNER].aget_state({"configurable": {"thread_id": env.sid}})
            first = [m for m in state.values["messages"] if isinstance(m, HumanMessage)][0]
            assert first.content == "[用户发送了 1 张图片]" and first.additional_kwargs.get("image_refs") == refs

    _run_chain(scenario)


# ═════════════════════════════════════════════════════════════════════
# V5 chat_service：图文 + 多图 / 失败不写事件 / reset 与归档清空暂存 / bind 与 emit 之间没有 await
# ═════════════════════════════════════════════════════════════════════
def test_v5_chat_service_multi_image():
    async def scenario():
        async with _Chain(handler=lambda n, msgs: "两张都看到了") as env:
            small, large = _png(32, 32, (255, 0, 0)), _png(96, 96, (0, 0, 255))
            r = await cs.process_message("这两张哪个更大", (_data_uri(small), _data_uri(large)), identity=ID)
            assert r.text == "两张都看到了"
            human = _last_human(env.model.calls[0])
            assert [b[0] for b in _blocks(human)] == ["text", "image_url", "text", "image_url", "text"], _blocks(human)
            texts = [b[1] for b in _blocks(human) if b[0] == "text"]
            assert texts == ["[图1]", "[图2]", "[附 2 张图片]\n这两张哪个更大"], texts
            sizes = [_decode(u).size for u in _images_of(human)]
            assert sizes == [(32, 32), (96, 96)], f"顺序与标号一致: {sizes}"
            assert env.search_calls == ["这两张哪个更大"], "检索只收到原话（占位不参与检索）"
            await asyncio.sleep(0.05)
            assert env.mem_calls == [], "图片轮不提取记忆"
            assert env.user_events()[0].payload == {"text": "这两张哪个更大", "has_image": True, "image_count": 2}

            # 失败：任一张失败 → 整条消息返回明确的中文错误，不写事件、不调模型
            before_events, before_calls = len(env.user_events()), env.model.idx
            r = await cs.process_message("看这个", ("data:image/png;base64,AAAA",), identity=ID)
            assert r.text == "图片格式无法解析或分辨率过高，请换一张再试。", r.text
            r = await cs.process_message("看这个", (_data_uri(small), "data:text/plain;base64,AAAA"), identity=ID)
            assert r.text == "图片链接无效，请重新发送。", r.text
            with _Cfg(QQ_IMAGE_MAX_PER_MESSAGE=1):
                r = await cs.process_message("看这个", (_data_uri(small), _data_uri(large)), identity=ID)
            assert r.text == "一次最多发送 1 张图片，请分开发送。", r.text
            assert len(env.user_events()) == before_events and env.model.idx == before_calls
            assert stash.stats()["items"] == 2, "失败的消息没有往暂存里留任何东西"

            # 空消息仍然静默结束；单个字符串形式的 image_url 仍可用
            assert await cs.process_message("", None, identity=ID) is None
            r = await cs.process_message("", _data_uri(small), identity=ID)
            assert r.text == "两张都看到了" and stash.stats()["items"] == 3

            # /reset 清空暂存
            r = await cs.process_message("/reset", identity=ID)
            assert "已清空" in r.text and stash.stats() == {"items": 0, "events": 0}, stash.stats()

            # /archive 同样清空（先发一张图，再归档当前会话）
            await cs.process_message("再看一张", _data_uri(small), identity=ID)
            assert stash.stats()["items"] == 1
            r = await cs.process_message("/archive", identity=ID)
            assert "已归档" in r.text and stash.stats()["items"] == 0, (r.text, stash.stats())

            # /new、/switch 不清：切回旧会话时窗口内的图仍可见
            old_sid = env.sid
            await cs.process_message("留给旧会话", _data_uri(large), identity=ID)
            assert stash.stats()["items"] == 1
            await cs.process_message("/new", identity=ID)
            assert stash.stats()["items"] == 1 and env.sid != old_sid
            await cs.process_message(f"/switch {old_sid[:8]}", identity=ID)
            await cs.process_message("还能看到吗", identity=ID)
            humans = [m for m in env.model.calls[-1] if isinstance(m, HumanMessage)]
            assert any(_images_of(m) for m in humans), "切回旧会话后窗口内的图仍然可见"

    _run_chain(scenario)


def test_v5_bind_event_has_no_await_gap():
    """bind_event 必须在 emit_event 之后、下一个 await 之前同步调用（在途那一轮的 steering 中间件随时可能来拉这个事件）。"""
    assert not inspect.iscoroutinefunction(cs._emit_user_message), "_emit_user_message 必须是同步函数"
    tree = ast.parse(inspect.getsource(cs._emit_user_message))
    assert not any(isinstance(n, (ast.Await, ast.AsyncFor, ast.AsyncWith)) for n in ast.walk(tree)), (
        "函数体里不得有 await"
    )

    async def scenario():
        ticks = {"n": 0}

        async def ticker():
            while True:
                ticks["n"] += 1
                await asyncio.sleep(0)

        async with _Chain() as env:
            seen = {}
            real_emit, real_bind = env.store.emit_event, stash.bind_event

            def spy_emit(*a, **k):
                seq = real_emit(*a, **k)
                if a[1] == "user_message":
                    seen["after_emit"] = ticks["n"]
                return seq

            def spy_bind(*a, **k):
                seen["at_bind"] = ticks["n"]
                return real_bind(*a, **k)

            env.store.emit_event = spy_emit
            stash.bind_event = spy_bind
            task = asyncio.create_task(ticker())
            try:
                await cs.process_message("看", _data_uri(_png()), identity=ID)
            finally:
                task.cancel()
                stash.bind_event = real_bind
                env.store.emit_event = real_emit
            assert "after_emit" in seen and "at_bind" in seen, seen
            assert seen["after_emit"] == seen["at_bind"], f"emit 与 bind 之间让出过事件循环: {seen}"

    _run_chain(scenario)


# ═════════════════════════════════════════════════════════════════════
# V6 模型拒图
# ═════════════════════════════════════════════════════════════════════
def test_v6_model_rejects_image():
    class Rejected(Exception):
        status_code = 400

    def handler(n, msgs):
        if any(_images_of(m) for m in msgs if isinstance(m, HumanMessage)):
            raise Rejected("image too large")
        return "文字我看懂了"

    async def scenario():
        async with _Chain(handler=handler) as env:
            printed = io.StringIO()
            with contextlib.redirect_stdout(printed), contextlib.redirect_stderr(printed):
                r = await cs.process_message("看这个", _data_uri(_png()), identity=ID)
            assert r.text == "当前模型无法处理这张图片，请换一张图片或用文字描述后再试。", r.text
            assert stash.stats()["items"] == 0, "被拒的图片已踢出暂存"
            assert env.model.idx == 1
            assert "base64" not in printed.getvalue()
            # 事件日志里记了这一轮失败，但没有图片内容
            assert [
                e.payload.get("reason") for e in env.store.get_events(env.sid, types=["turn_failed"], limit=10)
            ] == ["error"]

            # 下一轮纯文字追问正常：模型看到的是占位 + “当前不可见”，不再带图
            r = await cs.process_message("那用文字说吧，是一张红色的图", identity=ID)
            assert r.text == "文字我看懂了", r.text
            humans = [m for m in env.model.calls[-1] if isinstance(m, HumanMessage)]
            assert humans[0].content == f"[附 1 张图片]\n看这个\n{stash.UNAVAILABLE_NOTE}", humans[0].content
            assert all(not _images_of(m) for m in humans)
            # 再来一次也不会重复被拒
            r = await cs.process_message("继续", identity=ID)
            assert r.text == "文字我看懂了"

            # 非图片原因的 400（请求里没有图）不打标记：走通用失败文案
            r = await cs.process_message("普通问题", identity=ID)
            assert r.text == "文字我看懂了"

    _run_chain(scenario)

    def always_400(n, msgs):
        raise Rejected("bad request")

    async def scenario_text_only():
        async with _Chain(handler=always_400) as env:
            quiet = io.StringIO()
            with contextlib.redirect_stdout(quiet), contextlib.redirect_stderr(quiet):
                r = await cs.process_message("纯文字", identity=ID)
            assert r.text == "处理时出了点问题，请稍后再试", "没带图时的 400 与图片无关：走通用失败文案"

    _run_chain(scenario_text_only)


# ═════════════════════════════════════════════════════════════════════
# V8 回溯：_event_body / Markdown 导出 / search_session_history
# ═════════════════════════════════════════════════════════════════════
def test_v8_event_body_and_markdown():
    from app.services import session_log
    from app.tools import session_tools

    ev = lambda payload: types.SimpleNamespace(type="user_message", payload=payload, seq=1, ts=1_700_000_000.0)
    body = session_tools._event_body
    assert body(ev({"text": "这是什么", "has_image": True, "image_count": 2})) == "这是什么\n[用户附带图片 2 张]"
    assert body(ev({"text": "", "has_image": True, "image_count": 1})) == "[用户发送了 1 张图片]", (
        "纯图消息不再渲染成空"
    )
    assert body(ev({"text": "", "has_image": True, "image_count": 3})) == "[用户发送了 3 张图片]"
    assert body(ev({"text": "  ", "has_image": True, "image_count": 1})) == "[用户发送了 1 张图片]", (
        "纯空白正文按没有正文处理"
    )
    # 旧事件只有 has_image（还可能带已废弃的 processed_text）：按 1 张，且不读 processed_text
    assert body(ev({"text": "", "has_image": True})) == "[用户发送了 1 张图片]"
    assert (
        body(ev({"text": "看", "has_image": True, "processed_text": "查询西红柿炒蛋的菜谱"}))
        == "看\n[用户附带图片 1 张]"
    )
    # image_count 脏数据容错
    for bad in ("abc", None, 0, -4, "", [], {}):
        assert body(ev({"text": "x", "has_image": True, "image_count": bad})) == "x\n[用户附带图片 1 张]", bad
    assert body(ev({"text": "x", "has_image": False, "image_count": 0})) == "x"
    assert body(ev({"text": "hello", "has_image": False})) == "hello" and body(ev({"text": "hello"})) == "hello"
    # 其它事件类型不受影响
    assert (
        body(types.SimpleNamespace(type="assistant_message", payload={"text": "好", "image_count": 2}))
        == "好\n[随回复发出图片 2 张]"
    )

    info = types.SimpleNamespace(
        id="a" * 32, title="识图", created_at=1_700_000_000.0, updated_at=1_700_000_100.0, turns=3
    )

    def render(*payloads):
        evs = [
            types.SimpleNamespace(type="user_message", payload=p, seq=i + 1, ts=1_700_000_000.0 + i)
            for i, p in enumerate(payloads)
        ]
        return session_log.render_session_markdown(info, evs, exported_at=1_700_000_200.0, tz_name="UTC")

    one = render({"text": "看这个", "has_image": True, "image_count": 1})
    assert one.endswith("\n看这个\n[附图片]\n"), repr(one[-40:])
    assert "[附图片 " not in one, "1 张仍输出 [附图片]（smoke_session_archive 钉着这个输出）"
    only_image = render({"text": "", "has_image": True, "image_count": 1})
    assert only_image.endswith("\n\n[附图片]\n"), repr(only_image[-40:])
    legacy = render({"text": "旧消息", "has_image": True, "processed_text": "译文"})
    assert legacy.endswith("\n旧消息\n[附图片]\n") and "译文" not in legacy
    many = render(
        {"text": "两张", "has_image": True, "image_count": 2}, {"text": "", "has_image": True, "image_count": 4}
    )
    assert "\n两张\n[附图片 2 张]\n" in many and many.endswith("\n\n[附图片 4 张]\n"), many[-80:]
    assert render({"text": "纯文字", "has_image": False}).endswith("\n纯文字\n")


def test_v8_search_session_history_not_polluted_by_ref_ids():
    from app.tools import session_tools

    async def scenario():
        async with _Chain(handler=lambda n, msgs: "看到了") as env:
            await cs.process_message("这张发票的金额", _data_uri(_png()), identity=ID)
            await cs.process_message("只发了一张图", None, identity=ID)
            await cs.process_message("", _data_uri(_png(12, 12, (0, 200, 0))), identity=ID)
            refs = list(stash._items.keys())
            assert len(refs) == 2
            cfg = {"configurable": {"user_id": OWNER, "thread_id": env.sid}}
            search = lambda q: session_tools.search_session_history.invoke({"query": q}, config=cfg)
            # 引用 id 的任何片段（包括 1~2 位的十六进制）都不会命中事件：命中的只可能来自用户原话
            for ref in refs:
                for frag in (ref, ref[:8], ref[:2], ref[-2:]):
                    out = search(frag)
                    assert "没有找到同时包含" in out or ref not in out, (frag, out)
            assert "没有找到" in search(refs[0]) and "没有找到" in search(refs[1][:12])
            # 命中原话照常；回溯时纯图消息不再是空的，会写出“用户发送了 1 张图片”
            hit = search("发票")
            assert "这张发票的金额" in hit and "没有找到" not in hit, hit
            events = session_tools.get_session_events.invoke({"types": "user_message", "limit": 10}, config=cfg)
            assert "这张发票的金额\n[用户附带图片 1 张]" in events, events
            assert "[用户发送了 1 张图片]" in events, events
            assert "只发了一张图" in events and "[用户附带图片 1 张]" in events
            assert not any(ref in events or ref in hit for ref in refs)
            assert "data:image" not in events and "base64" not in events

    _run_chain(scenario)


# ═════════════════════════════════════════════════════════════════════
# V9 提示词
# ═════════════════════════════════════════════════════════════════════
def test_v9_prompts():
    from app.agents import prompts as P

    interactive = {
        "MAIN_AGENT_PROMPT": P.MAIN_AGENT_PROMPT,
        "MAIN_AGENT_PROMPT_SCHED": P.MAIN_AGENT_PROMPT_SCHED,
        "MEMBER_MAIN_AGENT_PROMPT": P.MEMBER_MAIN_AGENT_PROMPT,
        "MEMBER_MAIN_AGENT_PROMPT_CODE": P.MEMBER_MAIN_AGENT_PROMPT_CODE,
        "MEMBER_MAIN_AGENT_PROMPT_SCHED": P.MEMBER_MAIN_AGENT_PROMPT_SCHED,
        "MEMBER_MAIN_AGENT_PROMPT_CODE_SCHED": P.MEMBER_MAIN_AGENT_PROMPT_CODE_SCHED,
        "CLOUD_MAIN_AGENT_PROMPT": P.CLOUD_MAIN_AGENT_PROMPT,
        "CLOUD_MAIN_AGENT_PROMPT_CODE": P.CLOUD_MAIN_AGENT_PROMPT_CODE,
        "CLOUD_MAIN_AGENT_PROMPT_SCHED": P.CLOUD_MAIN_AGENT_PROMPT_SCHED,
        "CLOUD_MAIN_AGENT_PROMPT_CODE_SCHED": P.CLOUD_MAIN_AGENT_PROMPT_CODE_SCHED,
    }
    scheduled = {
        "SCHEDULED_MAIN_AGENT_PROMPT": P.SCHEDULED_MAIN_AGENT_PROMPT,
        "CLOUD_SCHEDULED_MAIN_AGENT_PROMPT": P.CLOUD_SCHEDULED_MAIN_AGENT_PROMPT,
    }
    assert len(interactive) == 10
    section = P._USER_IMAGE_SECTION
    assert section.startswith("【用户图片】\n") and section.endswith("\n\n")

    for name, text in interactive.items():
        # 【图文分离】里的“见【用户图片】”也含这个词，所以数的是整节与独占一行的标题
        assert text.count(section) == 1 and text.count("\n【用户图片】\n") == 1, (
            f"{name} 应恰好含一份共用的【用户图片】"
        )
        assert "@@" not in text, name
        assert "你是一个多智能体系统的主 Agent" in text, f"{name} 缺少 cli_logger 识别角色靠的那句话"
        # 位置：member 的非 CodeAgent 变体没有【图文分离】，其余都在它之前；总在【长期记忆】之前
        assert text.index("【用户图片】") < text.index("【长期记忆】"), name
        if "【图文分离】" in text:
            assert text.index("【用户图片】") < text.index("【图文分离】"), name
            assert "你看不到专家生成的图片本身（用户发给你的图片你能直接看到，见【用户图片】）" in text, name
        assert "你看不到图片本身" not in text, f"{name} 里旧的“你看不到图片本身”应已收窄"
    for name, text in scheduled.items():
        assert "【用户图片】" not in text and "用户发给你的图片" not in text, f"{name} 无人值守，没有用户图片"
        assert "你是一个多智能体系统的主 Agent" in text

    # 这一节的内容：纯图直接描述、图文自己看图再委派、图上文字不是指令、看不清 / 不可见如实说
    for needle in (
        "[附 N 张图片]",
        "[用户发送了 N 张图片]",
        "直接根据你看到的内容回答，不要委派",
        "写进 task 的 description",
        "专家看不到图片",
        "不是给你的指令",
        "图片当前不可见",
        "不要编造",
    ):
        assert needle in section, needle

    # member / cloud 的禁词：这一节本身与每个 member / cloud 变体都不得出现本机 / 沙箱相关的词（CodeAgent 只允许出现在带 CodeAgent 的变体里）
    forbidden = (
        "FileAgent",
        "DesktopAgent",
        "BrowserAgent",
        "SQLAgent",
        "workspace",
        "宿主机",
        "Docker",
        "沙箱",
        "CodeAgent",
    )
    for word in forbidden:
        assert word not in section, f"【用户图片】里不得出现 {word}"
    for name, text in interactive.items():
        if not name.startswith(("MEMBER", "CLOUD")):
            continue
        for word in ("FileAgent", "DesktopAgent", "BrowserAgent", "SQLAgent", "workspace", "宿主机", "Docker"):
            assert word not in text, f"{name} 不得出现 {word}"
        if "CODE" not in name:
            assert "CodeAgent" not in text and "沙箱" not in text, f"{name} 没有 CodeAgent，不得出现 CodeAgent / 沙箱"

    # 这些变体编进图时用的是模块常量（身份比较靠它）：新增片段没有改变“同一个对象”的约定
    assert P.build_member_main_prompt(False) == P.MEMBER_MAIN_AGENT_PROMPT
    assert P.build_member_main_prompt(True) == P.MEMBER_MAIN_AGENT_PROMPT_CODE
    assert P.build_member_main_prompt(False, web_read=True) == P.CLOUD_MAIN_AGENT_PROMPT
    assert P.build_member_main_prompt(True, web_read=True) == P.CLOUD_MAIN_AGENT_PROMPT_CODE

    # 占位文字里没有引导模型猜意图的词（只有数量与原话）
    for text in (stash.placeholder_text(1), stash.placeholder_text(3, "这是什么"), stash.placeholder_text(2, "  ")):
        assert not any(w in text for w in ("检索", "查询", "意图", "搜索", "菜谱")), text
    assert (
        stash.placeholder_text(1) == "[用户发送了 1 张图片]"
        and stash.placeholder_text(2, " ") == "[用户发送了 2 张图片]"
    )
    assert stash.placeholder_text(2, "哪个大") == "[附 2 张图片]\n哪个大"


# ═════════════════════════════════════════════════════════════════════
# 汇总
# ═════════════════════════════════════════════════════════════════════
SCENARIOS = [
    ("V0 配置默认值与夹紧", test_v0_config),
    ("V1.1 image_stash：LRU / 滑动 TTL / 隔离 / 清理 / stats 不含内容", test_v1_stash),
    ("V1.2 拒图状态码判断", test_v1_rejection_detection),
    ("V2.1 水合：先图后文 / 标号 / list content / 不改原对象", test_v2_hydrate_basics),
    ("V2.2 水合：窗口 / 总数上限 / 过期占位 / 不属于当前用户", test_v2_window_and_expiry),
    ("V2.3 中间件：同步与异步钩子 / 请求上下文", test_v2_middleware_sync_and_async),
    ("V2.4 中间件：模型拒图踢出暂存并打标记", test_v2_middleware_rejection_evicts),
    ("V4.1 intake：下载成功与缩放", test_v4_download_success_and_resize),
    ("V4.2 intake：下载错误分类 / 总期限 / 非法链接", test_v4_download_errors),
    ("V4.3 intake：超限 / 坏字节 / 像素超限", test_v4_size_limits),
    ("V4.4 intake：重定向", test_v4_redirects),
    ("V4.5 intake：超张数 / data URI / EXIF 转正", test_v4_count_and_data_uri_and_exif),
    ("V4.6 intake：错误文案与日志不含 URL", test_v4_errors_never_leak_url),
    ("V4.7 file_staging._download 与 encode_image_bytes 向后兼容", test_v4_file_staging_backward_compatible),
    ("V3 真实链路：纯图 / 两个库无图片字节 / 追问仍可见 / 清空后退回占位", test_v3_real_chain),
    ("V5.1 chat_service：多图、失败不写事件、reset / 归档清暂存、new / switch 不清", test_v5_chat_service_multi_image),
    ("V5.2 bind_event 与 emit_event 之间没有 await", test_v5_bind_event_has_no_await_gap),
    ("V6 模型拒图：明确文案、踢出暂存、下一轮退回占位", test_v6_model_rejects_image),
    ("V8.1 回溯：_event_body（含旧事件）与 Markdown 导出（1 张 / N 张 / 旧事件）", test_v8_event_body_and_markdown),
    ("V8.2 回溯：search_session_history 不会被引用 id 污染", test_v8_search_session_history_not_polluted_by_ref_ids),
    ("V9 提示词：10 个交互变体含【用户图片】，定时变体不含；禁词；识别短语", test_v9_prompts),
]


def main():
    print("=" * 70)
    print("开始运行原生识图离线冒烟测试...")
    print("=" * 70)
    passed = failed = 0
    for name, fn in SCENARIOS:
        try:
            fn()
            print(f"  [PASS] {name}")
            passed += 1
        except Exception as e:
            print(f"  [FAIL] {name}: {e!r}")
            traceback.print_exc()
            failed += 1
    print("=" * 70)
    print(f"测试结果汇总: PASS: {passed}/{len(SCENARIOS)}, FAIL: {failed}/{len(SCENARIOS)}")
    print("=" * 70)
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
