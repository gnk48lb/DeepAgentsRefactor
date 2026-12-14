"""防漂移：app/config.py 读取的每个环境变量，都必须出现在 .env.example 里（AGENTS.md 第 4 节第 5 条）。

只做静态分析（ast + 正则），不 import app.config，所以不受环境变量、.env 的影响，也不需要放进隔离道。
"""

import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PY = ROOT / "app" / "config.py"
ENV_EXAMPLE = ROOT / ".env.example"

# 读了、但有意不写进 .env.example 的变量：只能往这里加，并写明原因。
ALLOWLIST: dict[str, str] = {}


def _is_environ(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Attribute)
        and node.attr == "environ"
        and isinstance(node.value, ast.Name)
        and node.value.id == "os"
    )


def _env_arg(node: ast.AST, readers: set[str]) -> ast.expr | None:
    """node 若是一次环境变量读取（os.getenv / os.environ.get / os.environ[...] / 已知的读取辅助函数），返回"变量名"那个表达式。"""
    if isinstance(node, ast.Call) and node.args:
        f = node.func
        if isinstance(f, ast.Attribute) and f.attr == "getenv" and isinstance(f.value, ast.Name) and f.value.id == "os":
            return node.args[0]
        if isinstance(f, ast.Attribute) and f.attr == "get" and _is_environ(f.value):
            return node.args[0]
        if isinstance(f, ast.Name) and f.id in readers:
            return node.args[0]
    if isinstance(node, ast.Subscript) and _is_environ(node.value) and isinstance(node.ctx, ast.Load):
        return node.slice
    return None


def _reader_functions(tree: ast.Module) -> set[str]:
    """config.py 里"把参数当变量名去读环境"的辅助函数（_env_int / _llm_provider / _role_model ……），不固定名字，不断迭代到不再增加。"""
    funcs = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]
    readers: set[str] = set()
    changed = True
    while changed:
        changed = False
        for fn in funcs:
            if fn.name in readers:
                continue
            params = {a.arg for a in fn.args.args}
            for node in ast.walk(fn):
                arg = _env_arg(node, readers)
                if isinstance(arg, ast.Name) and arg.id in params:
                    readers.add(fn.name)
                    changed = True
                    break
    return readers


def config_env_names() -> set[str]:
    tree = ast.parse(CONFIG_PY.read_text(encoding="utf-8"))
    readers = _reader_functions(tree)
    names: set[str] = set()
    for node in ast.walk(tree):
        arg = _env_arg(node, readers)
        if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
            names.add(arg.value)
    return names


def documented_names() -> set[str]:
    """.env.example 里出现的变量名：含被注释掉的 "# NAME=默认值"（可选变量的写法）。"""
    text = ENV_EXAMPLE.read_text(encoding="utf-8")
    return set(re.findall(r"^[ \t]*#?[ \t]*([A-Z][A-Z0-9_]*)[ \t]*=", text, re.M))


def test_scanner_sanity():
    """扫描器自检：防止 config.py 写法一变、扫描结果悄悄变成空集，让下面的断言形同虚设。"""
    names = config_env_names()
    assert len(names) > 100, f"只扫到 {len(names)} 个变量，扫描器可能失效了"
    # 分别覆盖：os.getenv 直读、_env_int 辅助函数、_llm_provider / _role_model 辅助函数
    assert {"DEPLOY_MODE", "MODAL_MAX_SANDBOXES_PER_USER", "WORKER_LLM_PROVIDER", "WORKER_LLM_MODEL"} <= names


def test_every_config_env_var_is_in_env_example():
    missing = sorted(config_env_names() - documented_names() - set(ALLOWLIST))
    assert not missing, (
        f"app/config.py 读取了这些环境变量，但 .env.example 里没有（AGENTS.md 第 4 节第 5 条）：{missing}\n"
        f"请在 .env.example 里补上（含默认值与取值范围注释）；确实不该公开的，加进本文件的 ALLOWLIST 并写明原因。"
    )


def test_allowlist_has_no_stale_entries():
    stale = sorted(set(ALLOWLIST) - config_env_names())
    assert not stale, f"ALLOWLIST 里这些变量 config.py 已经不读了，请删掉：{stale}"
