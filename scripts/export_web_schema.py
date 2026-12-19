"""离线导出网页聊天 v1 契约模型的 JSON Schema（供前端生成 TypeScript 类型）。

用法：
  uv run python scripts/export_web_schema.py
  uv run python scripts/export_web_schema.py --output web/src/schema/web_contract_v1.json

不影响线上 FastAPI 关闭 /openapi.json 的安全策略。
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from pydantic.json_schema import models_json_schema

ROOT = Path(__file__).resolve().parents[1]


def build_schema() -> dict[str, Any]:
    """生成包含全部契约模型 $defs 与常量表的 JSON Schema（Draft 2020-12）。"""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    # 延迟导入确保以脚本方式直接运行（sys.path[0] == scripts/）时也能找到 app 包
    from app.services import web_contract

    _, top_level = models_json_schema(
        [(model, "validation") for model in web_contract.CONTRACT_MODELS],
        ref_template="#/$defs/{model}",
        title="GNK48 Web Chat API v1",
    )
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": "https://gnk48-agent.local/schemas/web_contract_v1.json",
        "title": "GNK48 Web Chat API v1",
        "x-contract-version": web_contract.CONTRACT_VERSION,
        "x-web-contract-constants": {
            "DISPLAY_EVENT_TYPES": list(web_contract.DISPLAY_EVENT_TYPES),
            "TURN_FAILED_REASONS": list(web_contract.TURN_FAILED_REASONS),
            "TURN_FAILED_TEXT_MAP": dict(web_contract.TURN_FAILED_TEXT_MAP),
            "TURN_FAILED_FALLBACK_TEXT": web_contract.TURN_FAILED_FALLBACK_TEXT,
            "API_ERROR_CODES": list(web_contract.API_ERROR_CODES),
            "SSE_EVENT_NAMES": list(web_contract.SSE_EVENT_NAMES),
            "V2_RESERVED_SSE_EVENTS": list(web_contract.V2_RESERVED_SSE_EVENTS),
        },
        "$defs": top_level.get("$defs", {}),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="离线导出网页聊天 v1 契约 JSON Schema")
    parser.add_argument("--output", type=Path, default=None, help="输出文件路径；省略时打印到 stdout")
    args = parser.parse_args(argv)

    rendered = json.dumps(build_schema(), ensure_ascii=False, indent=2) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
        return 0

    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if callable(reconfigure):
        reconfigure(encoding="utf-8")
    print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
