"""Milvus 客户端单例管理 (所在层: L1)"""

import logging
import os
import threading

from pymilvus import MilvusClient

from app import config
from app.infra import lite_manifest

logger = logging.getLogger(__name__)

client = None
_lock = threading.Lock()


def get_client() -> MilvusClient:
    global client
    if client is None:
        with _lock:
            if client is None:
                # Ensure the parent directory of config.MILVUS_DB_PATH exists before initialization
                if not config.MILVUS_DB_PATH.startswith("http://") and not config.MILVUS_DB_PATH.startswith("https://"):
                    db_dir = os.path.dirname(config.MILVUS_DB_PATH)
                    if db_dir:
                        os.makedirs(db_dir, exist_ok=True)
                # 守卫（只在非 Windows 上启用）：Windows 生成的 Lite 目录复制过来后，manifest.json 里是反斜杠路径，
                # 没修复就打开会读出 0 条，Lite 的恢复流程还会把真实数据文件当成孤儿文件清走。不自动修复，也不吞异常；单例保持 None，下次调用会再检查。
                if (
                    not config.MILVUS_DB_PATH.startswith("http://")
                    and not config.MILVUS_DB_PATH.startswith("https://")
                    and not lite_manifest.host_is_windows()
                    and os.path.isdir(config.MILVUS_DB_PATH)
                ):
                    unfixed = lite_manifest.find_unfixed(config.MILVUS_DB_PATH)
                    if unfixed:
                        raise lite_manifest.LiteManifestError(lite_manifest.unfixed_message(unfixed))
                # Use local Milvus DB Path from config, and disable keep_alive to prevent gRPC too_many_pings on Windows
                client = MilvusClient(uri=config.MILVUS_DB_PATH, keep_alive=False)
    return client


def close_client() -> None:
    """幂等关闭 Milvus 客户端单例并释放资源。"""
    global client
    if client is not None:
        with _lock:
            if client is not None:
                try:
                    client.close()
                except Exception as e:
                    logger.warning(f"[MilvusClient] ❌ 关闭客户端异常: {e}", exc_info=True)
                finally:
                    client = None
