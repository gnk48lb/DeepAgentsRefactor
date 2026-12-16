"""修复 Windows 生成的 Milvus Lite 目录里 manifest.json 的反斜杠路径（默认只预演，不写）

Windows 生成的 Milvus Lite 目录复制到 Linux 之后，必须先跑本脚本：每个集合的 manifest.json 里，数据文件清单写的是
反斜杠路径，在 Linux 上解析不到文件，Lite 会报 manifest references missing data file、所有集合读出 0 行；
没修复就打开一次，Lite 的恢复流程还会把真实数据文件当成孤儿文件清走（实测）。

运行前确认没有任何进程在用这个 Lite（bot.py、main.py、gnk48-bot 服务、校验脚本都算）；跑完再运行 verify_cloud_data.py 校验。

只处理名叫 manifest.json 的文件（manifest.json.prev 等不动）；任何一个 manifest 有问题就整批都不写；
写之前先把原文件按相对路径备份到 --backup-dir；不会删除任何文件。不加 --write 只预演。

用法：
    uv run python scripts/fix_lite_paths.py [--db PATH]                            # 预演，只读
    uv run python scripts/fix_lite_paths.py [--db PATH] --backup-dir DIR --write   # 备份后写入
退出码：0 预演无问题 / 没有需要转换的 / 写入完成；1 有问题已拒绝（或写入中途失败）；2 用法错误或目录不存在。
"""

from app import bootstrap

bootstrap.apply()

from app import logging_config

logging_config.setup_logging("script")

import argparse
import os
import sys

from app import config
from app.infra import lite_manifest

MAX_EXAMPLES = 3
EXAMPLE_WIDTH = 80


def _brief(e: Exception) -> str:
    """异常的一行描述：类名加截断到 200 字符的信息。"""
    return f"{type(e).__name__}: {str(e)[:200]}"


def _rel(path: str) -> str:
    """能相对仓库根目录就用相对路径显示。"""
    try:
        rel = os.path.relpath(path, config.PROJECT_ROOT)
    except ValueError:
        return path
    return path if rel.startswith("..") else rel


def _examples(report) -> str:
    """有问题就举问题字符串的例子，没问题就举要转换的；最多几条，每条截短。"""
    pool = report.missing or report.unwritable or report.others or [value for value, _ in report.to_convert]
    shown = []
    for value in pool:
        if value not in shown:
            shown.append(value)
        if len(shown) >= MAX_EXAMPLES:
            break
    return "[" + ", ".join(v if len(v) <= EXAMPLE_WIDTH else v[:EXAMPLE_WIDTH] + "…" for v in shown) + "]"


def _report_line(report) -> str:
    if report.error and not report.to_convert:
        return f"{report.rel}: {report.error}，没有检查"
    line = (
        f"{report.rel}: 需转换 {len(report.to_convert)} 条, 转换后找不到文件 {len(report.missing)} 条, "
        f"原文里找不到写法 {len(report.unwritable)} 条, 其它含反斜杠 {len(report.others)} 条, 例: {_examples(report)}"
    )
    if report.error:
        line += f"；{report.error}"
    return line


def _parse_args(argv):
    parser = argparse.ArgumentParser(
        description="修复 Windows 生成的 Milvus Lite 目录里 manifest.json 的反斜杠路径。默认只预演；运行前确认没有任何进程在用 Lite。"
    )
    parser.add_argument("--db", default=config.MILVUS_DB_PATH, help="Lite 目录，默认 config.MILVUS_DB_PATH")
    parser.add_argument(
        "--backup-dir", default=None, help="备份目录（写入时必须给；不能放在 Lite 目录里面，目标已存在会拒绝）"
    )
    parser.add_argument("--write", action="store_true", help="真的写入（先备份再原子替换）；不加只预演")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = _parse_args(argv)
    if args.write and not args.backup_dir:
        print("用法错误: --write 必须同时给 --backup-dir（写之前要先备份原文件）。什么都没做。", file=sys.stderr)
        return 2
    if not os.path.isdir(args.db):
        print(f"❌ Lite 目录不存在: {_rel(args.db)}（--db 要指向 Lite 目录本身）。什么都没做。")
        return 2

    print(f"Lite 目录: {_rel(args.db)}（{'写入' if args.write else '预演'}）")
    reports = lite_manifest.scan_lite_dir(args.db)
    if not reports:
        print("没有找到任何 manifest.json（确认 --db 指向 Lite 目录本身）")
    for report in reports:
        print(_report_line(report))

    if any(r.has_problem for r in reports):
        print("未修改任何文件（有问题，已拒绝写入）")
        return 1
    if not any(r.needs_fix for r in reports):
        print("未修改任何文件（没有需要转换的）")
        return 0
    if not args.write:
        print("未修改任何文件（预演，确认无误后加 --write）")
        return 0

    try:
        converted = lite_manifest.apply_fixes(args.db, args.backup_dir, reports)
    except lite_manifest.LiteManifestError as e:
        print(f"❌ {e}")
        for rel in e.converted:
            print(f"已转换 {rel}")
        if e.converted:
            print("⚠️ 写入中途失败：上面是已经转换的，其余的没改；先别打开 Lite，备份在上面提到的备份目录里。")
        else:
            print("未修改任何文件（已拒绝写入）")
        return 1
    except Exception as e:
        print(f"❌ 出错: {_brief(e)}")
        return 1
    for rel in converted:
        print(f"已转换 {rel}")
    print(f"备份目录: {args.backup_dir}")
    print("完成。再预演一次应是「没有需要转换的」；然后运行 scripts/verify_cloud_data.py 校验。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
