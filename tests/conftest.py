"""pytest 全局配置。只依赖标准库与 pytest；模块顶层不要 import app.*（环境变量必须先钉好）。"""
import inspect
import os

import pytest

# 与 smoke_orchestrator.py 一致：本机 .env 里可能有真实 DEPLOY_MODE / SCHEDULER_ENABLED /
# MODAL_* / 模型配置，而 load_dotenv 不覆盖已有环境变量。必须在任何测试模块 import app.config 之前钉死，
# 避免共享道中靠前的测试先导入 app.config 导致后续 smoke_orchestrator 等被污染。
for _k in (
    "GEMINI_API_KEY",
    "SILICON_FLOW_API_KEY",
    "HUGGINGFACEHUB_API_TOKEN",
    "AMAP_API_KEY",
    "MAGPIE_API_KEY",
    "TAVILY_API_KEY",
):
    os.environ[_k] = "dummy"
os.environ["MODAL_DISABLED"] = "true"
os.environ["SCHEDULER_ENABLED"] = "false"
os.environ["DEPLOY_MODE"] = "desktop"
# 阶段性进度汇报默认开（cloud 下才生效）。旧的 cloud 图装配 / 提示词断言（smoke_cloud_mode 等）的基线是“没有进度”，这里钉成关；
# 进度本身由 test_progress_*.py 用 monkeypatch.setattr(config, "PROGRESS_ENABLED", True) 打开
os.environ["PROGRESS_ENABLED"] = "false"
for _role in ("WORKER_LLM", "ORCHESTRATOR_LLM", "KNOWLEDGE_LLM", "INGESTION_VLM", "BROWSER_VLM", "DESKTOP_VLM"):
    os.environ[f"{_role}_PROVIDER"] = "magpie"
    os.environ.pop(f"{_role}_MODEL", None)

import _lanes  # noqa: E402  tests/ 在 sys.path 里，和 _support 的用法一样

# 隔离道与忽略的文件不进默认收集；显式指定路径（pytest tests/smoke_xxx.py）时不受此限，可以单独跑。
collect_ignore = list(_lanes.ISOLATED) + list(_lanes.IGNORED)


def pytest_report_header(config):
    return (f"隔离道 {len(_lanes.ISOLATED)} 个文件不在默认收集里，每个要单独起进程；"
            f"跑全量请用 tests/run_tests.py")


# ---------------------------------------------------------------------------
# 旧 runner 兼容层：复刻旧 main() 隐式做的事。某个文件原生化之后，删掉它对应的条目。
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
async def _legacy_teardown(request):
    """旧 _run() 在每个场景后 `await _teardown()`（清事件循环绑定的锁、关 sqlite、删临时目录）。"""
    yield
    td = getattr(request.module, "_teardown", None)
    if td is not None:
        result = td()
        if inspect.isawaitable(result):
            await result


# 旧 main() 用 `with owner_context(): fn()` 包住每个场景
_OWNER_CONTEXT_MODULES = {"smoke_file_agent", "smoke_budget"}


@pytest.fixture(autouse=True)
def _legacy_owner_context(request):
    if request.module.__name__ in _OWNER_CONTEXT_MODULES:
        from _support import owner_context
        with owner_context():
            yield
    else:
        yield


@pytest.fixture(autouse=True, scope="module")
def _legacy_build_prelude(request):
    """smoke_orchestrator：旧 main() 先调一次 _build()。它会永久替换真实模块里的函数，
    模块结束时必须还原，否则后面的 smoke_cloud_mode 会拿到被替换的 create_deep_agent。"""
    if request.module.__name__ == "smoke_orchestrator":
        from app.agents import orchestrator
        from app.infra import mcp_service
        saved = (orchestrator.create_deep_agent, mcp_service.initialize_mcp, mcp_service.get_tools_by_server)
        request.module._build()
        yield
        orchestrator.create_deep_agent, mcp_service.initialize_mcp, mcp_service.get_tools_by_server = saved
    else:
        yield


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item):
    """旧 runner 用自定义的 Skip 异常表示跳过（smoke_cloud_assets / smoke_lite_paths / smoke_delivery_tools）；翻译成 pytest.skip。"""
    try:
        return (yield)
    except Exception as exc:
        if type(exc).__name__ == "Skip":
            pytest.skip(f"{item.nodeid} — {exc}")
        raise
