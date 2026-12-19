from app import bootstrap

bootstrap.apply()

import asyncio

from app import logging_config

logging_config.setup_logging("server")

import nonebot
from nonebot.adapters.qq import Adapter as QQAdapter

# 初始化 NoneBot（显式关闭 FastAPI 文档端点，防止 .env 误配暴露 /docs、/openapi.json、/redoc）
nonebot.init(fastapi_docs_url=None, fastapi_redoc_url=None, fastapi_openapi_url=None)

# 注册 QQ 适配器
driver = nonebot.get_driver()
driver.register_adapter(QQAdapter)


@driver.on_startup
async def _log_unhandled_asyncio_errors() -> None:
    """asyncio 任务里未处理的异常 sys.excepthook 抓不到：在运行中的 loop 上装一个先记 CRITICAL（带栈）再走默认处理的 handler。
    钩子写在这里而不是 logging_config 里：后者不 import nonebot。"""
    logging_config.install_asyncio_exception_handler(asyncio.get_running_loop())


# 加载 plugins 文件夹中的插件
nonebot.load_plugins("plugins")

if __name__ == "__main__":
    nonebot.run()
