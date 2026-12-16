"""专有媒体库的 Neo4j 图谱重建（只写 Neo4j）

场景：把 Windows 上的 Milvus Lite 目录整个复制到云主机后，av_works 已经有数据，
启动时的 init_av_graph_rag 只在 av_works 为空才建图，非空只补约束，于是新机器上的 Neo4j 是空的，
MediaAgent 的图谱查询全空却不报错。本脚本按 work.jsonl 重新写一遍图：约束 → 分批 MERGE → 共演与标签权重。

只写 Neo4j，并且只用 MERGE 与 SET，重复运行结果不变；不碰 Milvus、不调嵌入模型、不读写 BM25 文件。
没有清库选项。想从头来，是清掉 Neo4j 容器的数据目录，那属于运行手册，不是这个脚本的事。

用法：
    uv run python scripts/rebuild_av_graph.py [--file PATH] [--batch-size N]
退出码：0 成功；1 任何异常（只打印一行）；2 源文件不存在。
"""

from app import bootstrap

bootstrap.apply()

from app import logging_config

logging_config.setup_logging("script")

import argparse
import json
import os
import sys

from app import config


def _brief(e: Exception) -> str:
    """异常的一行描述：类名加截断到 200 字符的信息；信息里若带了 Neo4j 密码，先抹掉再截断。"""
    msg = str(e)
    if config.NEO4J_PASSWORD:
        msg = msg.replace(config.NEO4J_PASSWORD, "***")
    return f"{type(e).__name__}: {msg[:200]}"


def count_valid_rows(path: str) -> int:
    """源文件里有非空 code 的行数（与 rebuild_graph_from_file 的取舍一致）。某行不是合法 JSON 抛 ValueError，只带行号。"""
    n = 0
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError:
                raise ValueError(f"第 {lineno} 行不是合法的 JSON") from None
            if isinstance(row, dict) and row.get("code"):
                n += 1
    return n


def _parse_args(argv):
    parser = argparse.ArgumentParser(
        description="按 work.jsonl 重建 Neo4j 图谱（只写 Neo4j：MERGE 与 SET，可重复运行）。"
    )
    parser.add_argument(
        "--file",
        default=config.MEDIA_SOURCE_FILE,
        help="作品源文件（JSONL），默认 config.MEDIA_SOURCE_FILE（data/graphrag/work.jsonl）",
    )
    parser.add_argument("--batch-size", type=int, default=500, help="每批写入的行数，默认 500")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = _parse_args(argv)
    path = args.file
    if not os.path.isfile(path):
        print(f"❌ 源文件不存在: {path}")
        return 2

    driver = None
    try:
        from neo4j import GraphDatabase  # 重依赖放到用到时才 import，--help 才快

        from app.knowledge.media import builder

        print(f"目标 Neo4j: {config.NEO4J_URI}（用户 {config.NEO4J_USER}）")
        print(f"源文件: {path}")
        print(f"有效行数（有非空 code）: {count_valid_rows(path)}")

        driver = GraphDatabase.driver(config.NEO4J_URI, auth=(config.NEO4J_USER, config.NEO4J_PASSWORD))
        stats = builder.rebuild_graph_from_file(path, batch_size=args.batch_size, driver=driver)
        print(f"✅ 重建完成: rows={stats['rows']} skipped={stats['skipped']} batches={stats['batches']}")

        with driver.session() as session:
            nodes = session.run("MATCH (n) RETURN count(n) AS c").single()[0]
            rels = session.run("MATCH ()-[r]->() RETURN count(r) AS c").single()[0]
        print(f"当前库内: 节点 {nodes} 个，关系 {rels} 条")
        return 0
    except Exception as e:
        print(f"❌ 图谱重建失败: {_brief(e)}")
        return 1
    finally:
        if driver is not None:
            try:
                driver.close()
            except Exception:
                pass


if __name__ == "__main__":
    sys.exit(main())
