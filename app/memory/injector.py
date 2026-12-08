"""对话历史与长期记忆注入器 (所在层: L2)

用户图片：进入图状态的消息是纯文字，图片字节不在这里。带图的轮，消息内容是 [记忆块] + 占位（“[附 N 张图片]”或“[用户发送了 N 张图片]”，
措辞由 runtime/image_stash.placeholder_text 统一）+ 原话，引用 id 放在 additional_kwargs["image_refs"]；
真正的图片只在发给模型的那一瞬间由 VisionHydrationMiddleware 还原。
"""

import re
from typing import List, Optional, Sequence
from langchain_core.messages import HumanMessage, BaseMessage
from app import config
from app.memory import store as memory_store
from app.runtime import image_stash

# 长期记忆块标签常量
MEMORY_TAG_OPEN = "<long_term_memory>"
MEMORY_TAG_CLOSE = "</long_term_memory>"
_MEMORY_BLOCK_REGEX = re.compile(
    rf"{re.escape(MEMORY_TAG_OPEN)}\s*[\s\S]*?\s*{re.escape(MEMORY_TAG_CLOSE)}\s*",
    re.MULTILINE,
)


def strip_memory_block(text: str) -> str:
    """去除文本中由系统注入的 <long_term_memory> 块，还原用户原话。"""
    return _MEMORY_BLOCK_REGEX.sub("", text)


def build_initial_messages(
    user_query: str,
    history_messages: Optional[List[BaseMessage]] = None,
    *,
    user_id: str,
    image_refs: Sequence[str] = (),
) -> List[BaseMessage]:
    """
    构造 deepagents 的初始消息列表。长期记忆只从 user_id 自己的集合里检索。

    前缀静态原则（为了 Gemini 前缀缓存命中）：
    - 绝不在此产生任何 SystemMessage。若在历史中引入 SystemMessage，langchain-google-genai
      会在多轮中把中间的 SystemMessage extend 进 system_instruction，导致系统指令动态变长、
      请求前缀每轮改变，前缀缓存整段失效。
    - 检索到的长期记忆（最多 MEMORY_TOP_K 条）固定以 <long_term_memory> 块拼在当轮 HumanMessage 开头；
      未检索到记忆时保持纯 user_query。

    image_refs：这条消息带的图片的引用 id（见 runtime/image_stash）。非空时内容变成 占位 + 原话，并附
    additional_kwargs={"image_refs": [...]}；只有 user_query 非空才检索记忆（纯图不检索：拿空串或占位去搜向量库只会召回无关记忆；
    图文用用户原话检索，占位不参与检索）。
    """
    messages: List[BaseMessage] = []
    memories: List[str] = []
    if user_query.strip():
        memories = memory_store.search_memory(user_query, top_k=config.MEMORY_TOP_K, user_id=user_id)
    body = image_stash.placeholder_text(len(image_refs), user_query) if image_refs else user_query
    if memories:
        query_content = f"{MEMORY_TAG_OPEN}\n" + "\n".join(memories) + f"\n{MEMORY_TAG_CLOSE}\n{body}"
    else:
        query_content = body

    if history_messages:
        messages.extend(history_messages)
    extra = {"additional_kwargs": {"image_refs": list(image_refs)}} if image_refs else {}
    messages.append(HumanMessage(content=query_content, name="user", **extra))
    return messages
