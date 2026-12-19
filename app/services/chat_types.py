"""chat_service 的数据类型与共用文案 (所在层: L5)"""

import asyncio
import time
from dataclasses import dataclass, field
from typing import Any

from app.runtime import cli_logger


@dataclass(frozen=True)
class OutgoingFile:
    """随回复一起发给用户的文件（目前只有 /export 的 Markdown）。内容在内存里、不落盘；怎么发由 QQ 插件 / CLI 各自负责。"""

    filename: str
    data: bytes
    mime: str = "text/markdown; charset=utf-8"


@dataclass
class ChatReply:
    text: str
    images: list  # [{"type": "image_url", "image_url": {"url": "data:image/..."}}]
    awaiting_approval: bool = False
    files: list = field(
        default_factory=list
    )  # [OutgoingFile]；改写回复文字时一律用 dataclasses.replace，别按位置重建，否则文件会悄悄丢掉
    # True：全部文件上传成功才发（/export 的语义，默认）；False：对话里交付的成品，能发几个发几个，失败的降级成一句提示（只有 _finalize_round 会设成 False）
    atomic_files: bool = True
    # True：本轮结果已写入事件日志（只有 _finalize_round 的三处返回置 True）；非 persisted 回复由网页端经 notice 提示
    persisted: bool = field(default=False, compare=False)


_BLOCKED_TEXT = "你当前无法使用本机器人。"


@dataclass
class _TurnHandle:
    """正在运行的那一轮对话的句柄：/stop 靠它 cancel 内层 task（不能 cancel 调用方自己的 task）。"""

    task: asyncio.Task
    session_id: str
    user_id: str
    started_at: float  # time.monotonic()
    stop_requested: bool = False
    cancel_sent_at: float = 0.0
    source: str = "chat"  # chat：用户的一轮对话；scheduled：无人值守的定时任务（没有宿主机命令 / 沙箱要终止）
    steer: Any = None  # wake 里开启运行中插话时的 steering.SteerSession；/stop 靠它判断哪些补充还没被并入


def _command_reply(text: str, turn_start: float, awaiting: bool = False, files: list | None = None) -> ChatReply:
    cli_logger.log_turn_end(text, 0, awaiting, time.perf_counter() - turn_start)
    return ChatReply(text, [], awaiting_approval=awaiting, files=list(files or []))
