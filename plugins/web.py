"""NoneBot 网页入口胶水与 cloud 挂载守卫（逻辑与纯 FastAPI 路由在 plugins/_web_app.py）。"""

import logging

from nonebot import get_app, get_driver

from app import config
from app.infra import web_store
from app.services import web_auth
from plugins import _web_app

# 显式取名：与 plugins/chat.py 一致，保证按文件路径加载的测试也能收到日志
logger = logging.getLogger("plugins.web")

driver = get_driver()


def mount_if_enabled() -> bool:
    """按 WEB_ENABLED 与 DEPLOY_MODE 守卫挂载路由（fail-closed，不崩溃）。"""
    if not config.WEB_ENABLED:
        return False
    if not config.is_cloud_mode():
        logger.error("[plugins.web] WEB_ENABLED=true 但 DEPLOY_MODE 不是 cloud，拒绝挂载网页路由（fail-closed）")
        return False
    mounted = _web_app.mount_routes(get_app())
    if mounted:
        logger.info("[plugins.web] 已挂载网页登录路由（cloud）")
    return mounted


mount_if_enabled()


@driver.on_startup
async def _web_startup() -> None:
    if not (config.WEB_ENABLED and config.is_cloud_mode()):
        return
    try:
        web_auth.purge_expired()
    except Exception as e:
        logger.warning(f"[plugins.web] 启动清理过期网页会话失败 (非致命): {type(e).__name__}")


@driver.on_shutdown
async def _web_shutdown() -> None:
    web_store.close_web_store()
