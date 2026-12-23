"""日志与轨迹共用的脱敏函数与 git 短 sha 查询 (所在层: L0，不依赖第三方库)

从 app/logging_config.py 抽出，供 app/logging_config.py 与 app/runtime/trace_recorder.py 共用
（app/ 内部禁止 import app.logging_config，见 tests/smoke_architecture.py）。
"""

import os
import re
import subprocess
from functools import cache

from app import config

# 与 app/runtime/cli_logger.py 的 DATA_URI_REGEX / BASE64_LONG_REGEX 相同；
# tests/test_logging_config.py 断言 logging_config 重新导出的两边 .pattern 相等。
_DATA_URI_REGEX = re.compile(r"data:image/[^;]+;base64,[A-Za-z0-9+/=\s]+")
_BASE64_LONG_REGEX = re.compile(r"^[A-Za-z0-9+/=\r\n\s]{200,}$")
_BEARER_REGEX = re.compile(r"Bearer\s+\S+")
_SK_KEY_REGEX = re.compile(r"sk-[A-Za-z0-9_-]{16,}")
_KV_SECRET_REGEX = re.compile(r"(api[_-]?key|token|secret|password)=\S+", re.IGNORECASE)
# openid 只做"锚定前缀"的脱敏：紧跟在 "平台 ID：/ 平台 ID= / 内部 ID：/ 内部 ID=" 后面的保留前 8 位。
# 不做裸 32 位匹配（会误伤同为 32 位十六进制的 session_id）；owner / cli / cli-xxx 不足 9 位字母数字，原样保留。
_OPENID_REGEX = re.compile(r"((?:平台|内部) ?ID[ \t]*[：=][ \t]*)([A-Za-z0-9]{9,})")
_SECRET_ENV_SUFFIXES = ("_KEY", "_TOKEN", "_SECRET", "_PASSWORD")
_SECRET_ENV_MIN_LEN = 8


def _secret_env_values() -> list[str]:
    """环境变量里名字以 _KEY / _TOKEN / _SECRET / _PASSWORD 结尾且长度 >= 8 的值；长的在前，避免短值先替换把长值切碎。"""
    values = {
        v for k, v in os.environ.items() if k.upper().endswith(_SECRET_ENV_SUFFIXES) and len(v) >= _SECRET_ENV_MIN_LEN
    }
    return sorted(values, key=len, reverse=True)


def redact(text: str) -> str:
    """日志与轨迹的统一脱敏：base64 图片、常见密钥写法、环境变量里的密钥原值、锚定前缀的 openid。绝不抛异常。"""
    try:
        text = _DATA_URI_REGEX.sub("<Base64 Image>", text)
        # 整串都是一段很长的 base64（没有任何空白）：和 cli_logger._desensitize_str 一样整体替换
        if len(text) > 200 and not any(c.isspace() for c in text) and _BASE64_LONG_REGEX.match(text):
            return f"<Base64 Data, len={len(text)}>"
        text = _BEARER_REGEX.sub("Bearer ***", text)
        text = _SK_KEY_REGEX.sub("sk-***", text)
        text = _KV_SECRET_REGEX.sub(lambda m: f"{m.group(1)}=***", text)
        for value in _secret_env_values():
            text = text.replace(value, "***")
        return _OPENID_REGEX.sub(lambda m: m.group(1) + m.group(2)[:8], text)
    except Exception:
        return "<日志脱敏失败，内容已丢弃>"  # 宁可丢内容，也不能把没脱敏的原文写出去


@cache
def git_short_sha() -> str | None:
    """返回当前仓库短 commit sha；git 不可用或不在仓库里返回 None（结果缓存）。"""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=config.PROJECT_ROOT,
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
        sha = result.stdout.strip()
        return sha if result.returncode == 0 and sha else None
    except Exception:
        return None
