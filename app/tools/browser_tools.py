"""网页抓取与浏览器自动化工具 (所在层: L3)"""

import logging

from langchain_core.tools import tool

from app import config
from app.infra.browser_service import fetch_generic_webpage_content, run_browser_task
from app.utils.context import get_request_context, require_owner

logger = logging.getLogger(__name__)


@tool
async def read_webpage_content(url: str) -> str:
    """用于分析普通网页、读取新闻/文章内容、总结网页。当用户扔来一个网页链接并要求“总结这个网页”、“这个网页说了什么”时，必须优先调用此工具。注意：输入必须是完整的 URL。"""
    content = await fetch_generic_webpage_content(url)
    max_chars = getattr(config, "WEBPAGE_MAX_CHARS", 30000)
    if len(content) > max_chars:
        return f"{content[:max_chars]}\n…（内容过长，已截断至前 {max_chars} 字符）"
    return content


@tool
async def execute_complex_browser_action(instruction: str) -> str:
    """用于需要模拟真人操作浏览器的复杂网页任务，例如：在网页上点击按钮、输入文字搜索、登录、翻页，或是处理极度复杂的动态交互网页。仅当普通的网页内容读取(read_webpage_content)无法满足需求，或用户明确要求“操作”、“点击”时才使用此工具。"""
    # 纵深防御：这会操作用户电脑上真实的浏览器（带登录态），只有 owner 能用（member 的图里本来就没有 BrowserAgent）
    try:
        require_owner()
    except (PermissionError, RuntimeError) as e:
        ctx = get_request_context()
        logger.warning(
            f"🚫 [execute_complex_browser_action] 已拒绝（用户 {ctx.user_id if ctx else '无请求上下文'}）: {e}"
        )
        return "Error: execute_complex_browser_action 仅管理员可用，已拒绝执行。"
    # 这里直接调用原有的服务函数，传入配置好的 VLM
    return await run_browser_task(instruction)


TOOLS = [read_webpage_content, execute_complex_browser_action]
