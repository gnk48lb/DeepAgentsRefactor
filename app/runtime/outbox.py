"""发件箱队列与多模态消息缓存 (L1)

图片发件箱（begin / push / current / resume）之外并行一个文件发件箱（cloud 的文件交付）：条目是纯 dict
{"name", "data", "mime"}，不依赖 L5 的 OutgoingFile；同名后者覆盖前者（新版本替换旧版本，并移到末尾）。
"""

import contextvars
from typing import Optional

_outbox: contextvars.ContextVar[Optional[list]] = contextvars.ContextVar("image_outbox", default=None)
_file_outbox: contextvars.ContextVar[Optional[dict]] = contextvars.ContextVar("file_outbox", default=None)   # name -> {"name", "data", "mime"}

def begin() -> list:
    """处理每条用户消息前调用，返回本轮的图片收集列表（文件发件箱同时清空）。"""
    lst: list = []
    _outbox.set(lst)
    _file_outbox.set({})
    return lst

def push(item: dict) -> None:
    """没有调用过 begin() 的上下文（旧入口、单元测试）里是空操作。"""
    lst = _outbox.get()
    if lst is not None:
        lst.append(item)

def resume(lst: list) -> None:
    """同一条用户请求跨越 HITL 中断时，要把之前的发件箱重新绑定回当前上下文。
    文件发件箱不随挂起态落库（cloud 下没有会触发人工授权的专家）：这里只保证恢复后它是可用的，否则 push_file 会静默变成空操作。"""
    _outbox.set(lst)
    if _file_outbox.get() is None:
        _file_outbox.set({})

def current() -> list:
    """返回当前上下文的发件箱列表，没有则返回 []。"""
    lst = _outbox.get()
    return lst if lst is not None else []

def push_file(item: dict) -> None:
    """推一个待交付文件；同名先删后插（后者覆盖，并移到末尾）。没有调用过 begin() 的上下文里是空操作。"""
    box = _file_outbox.get()
    if box is not None:
        box.pop(item["name"], None)
        box[item["name"]] = item

def current_files() -> list[dict]:
    """本轮待交付的文件（按推入顺序），没有则返回 []。"""
    box = _file_outbox.get()
    return list(box.values()) if box else []
