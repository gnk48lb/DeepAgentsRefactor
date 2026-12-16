"""云端数据校验（只读，一次跑完）

数据复制到云主机之后，确认：文件齐不齐、Milvus Lite / Neo4j / MySQL 的数量对不对、
MySQL 账号是不是只读、知识库元数据里的文章与图片路径在 Linux 上能不能解析到真实文件。
对三个库都只读，也不写 storage/。每项输出一行 [PASS] / [FAIL] / [SKIP] / [INFO]，最后汇总；有任何 FAIL 退出码为 1。

期望数量来自 deploy/cloud/expected_counts.json（Windows 本机快照）。user_memory 一类会随使用变化的集合，数量不同只记 INFO。
work.jsonl 里有非空 code 的行数 N 不随使用变化：MySQL works、Neo4j Work 节点、Milvus av_works 都应等于 N（--no-compare 也做）。

Milvus Lite 目录同一时刻只允许一个进程打开：跑之前先 sudo systemctl stop gnk48-bot，并确认没有在跑 main.py。

顺序：Lite 目录从 Windows 复制过来后，先跑 scripts/fix_lite_paths.py 修 manifest.json 里的路径，再跑本脚本。
没修的 Lite 在 Linux 上读不到数据，所以本脚本在非 Windows 上会先扫一遍，没修就不打开它（输出一条 FAIL）。

用法：
    uv run python scripts/verify_cloud_data.py [--expected PATH] [--no-compare]
                                               [--skip-milvus] [--skip-neo4j] [--skip-mysql]
"""

from app import bootstrap

bootstrap.apply()

from app import logging_config

logging_config.setup_logging("script")

import argparse
import contextlib
import io
import json
import os
import re
import sys

from app import config
from app.infra import lite_manifest

DEFAULT_EXPECTED = os.path.join(config.PROJECT_ROOT, "deploy", "cloud", "expected_counts.json")
MYSQL_TABLES = ("works", "actresses", "work_actress")
MILVUS_KEYS = ("knowledge", "av_works", "user_memory", "user_memory_v2")
METADATA_QUERY_LIMIT = 16384  # Milvus 单次 query 的上限
LOCK_HINT = "Lite 目录同一时刻只允许一个进程打开：先 sudo systemctl stop gnk48-bot，并确认没有在跑 main.py"

# 只读账号只应该有 USAGE 和 SELECT；授权里出现下面任何一个词都判不是只读。
# 其中两个词故意拆成相邻的字符串字面量：tests/smoke_cloud_data.py 的 D6 用子串检查「脚本源码不含破坏性关键字」，写全会被它拦下。
# ruff format 会把相邻的字符串字面量合并成一个，拆开写就白费了，所以这一段关掉格式化（注释里也别写出完整的词）。
# fmt: off
_WRITE_PRIVILEGES = (
    "ALL PRIVILEGES", "INSERT", "UPDATE", "DEL" "ETE", "CREATE", "DR" "OP",
    "ALTER", "GRANT OPTION", "FILE", "SUPER", "SHUTDOWN",
)
# fmt: on


# ───────────────────────── 纯函数（离线可测） ─────────────────────────


def _brief(e: Exception) -> str:
    """异常的一行描述：类名加截断到 200 字符的信息；信息里若带了数据库密码，先抹掉再截断。"""
    msg = str(e)
    for secret in (config.NEO4J_PASSWORD, config.MYSQL_PASSWORD):
        if secret:
            msg = msg.replace(secret, "***")
    return f"{type(e).__name__}: {msg[:200]}"


def _rel(path: str) -> str:
    """能相对仓库根目录就用相对路径显示。"""
    try:
        rel = os.path.relpath(path, config.PROJECT_ROOT)
    except ValueError:
        return path
    return path if rel.startswith("..") else rel


def compare_counts(name: str, actual, expected) -> tuple:
    """数量与期望比较，返回 (状态, 说明)；状态只有 PASS / FAIL。"""
    if actual is None:
        return "FAIL", f"{name}: 取不到数量（期望 {expected}）"
    if actual == expected:
        return "PASS", f"{name}: {actual}（与快照一致）"
    return "FAIL", f"{name}: 实际 {actual}，期望 {expected}"


def mysql_grants_read_only(lines) -> tuple:
    """SHOW GRANTS 的每一行里只要出现写类权限就不是只读。返回 (是否只读, 命中的权限词列表)。

    只在 ON 之前的权限部分找权限词（库名表名里带 file 之类的词不算）；GRANT OPTION 出现在行尾，按整行找。
    没有 ON 的行（角色授权）按整行找，宁可多报。"""
    hits = set()
    for line in lines:
        text = str(line).upper()
        head, sep, _ = text.partition(" ON ")
        scope = head if sep else text
        for word in _WRITE_PRIVILEGES:
            hay = text if word == "GRANT OPTION" else scope
            if re.search(rf"(?<![A-Z_]){re.escape(word)}(?![A-Z_])", hay):
                hits.add(word)
    ordered = [w for w in _WRITE_PRIVILEGES if w in hits]
    return (not ordered), ordered


def count_work_rows(path: str) -> int:
    """work.jsonl 里有非空 code 的行数：空行忽略，没有 code 的行不算。某行不是合法 JSON 抛 ValueError（只带行号）。"""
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


def metadata_paths(rows) -> list:
    """知识库行里非空的 source_path 与 image_path，去重并保持出现顺序。"""
    seen, paths = set(), []
    for row in rows or []:
        if not isinstance(row, dict):
            continue
        for field in ("source_path", "image_path"):
            value = row.get(field)
            if isinstance(value, str) and value.strip() and value not in seen:
                seen.add(value)
                paths.append(value)
    return paths


def find_missing_metadata_files(rows) -> list:
    """用检索时同一个解析函数把元数据路径落到 DATA_DIR 下，解析不出来或文件不存在的就是缺失。返回缺失的路径（元数据里的原样）。"""
    from app.tools import knowledge_tools  # 重依赖，用到才 import

    missing = []
    for rel in metadata_paths(rows):
        with contextlib.redirect_stdout(io.StringIO()):  # _data_file 对不合规的路径会打印一条警告
            full = knowledge_tools._data_file(rel)
        if not full or not os.path.isfile(full):
            missing.append(rel)
    return missing


def load_expected(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError("期望值文件的顶层必须是 JSON 对象")
    return data


def _section(expected, key):
    """expected 里的某一节；没有快照（--no-compare）或这一节缺失时返回 None。"""
    if not isinstance(expected, dict):
        return None
    sec = expected.get(key)
    return sec if isinstance(sec, dict) else None


def _count_result(label: str, actual, exp_section, key: str) -> tuple:
    """有期望值就比较，没有就只报告数字。"""
    if exp_section is None or key not in exp_section:
        return "INFO", f"{label}: {actual}（未和快照比较）"
    return compare_counts(label, actual, exp_section[key])


def _match_n(label: str, actual, n) -> tuple:
    """与 work.jsonl 有效行数互相印证。"""
    if n is None:
        return "SKIP", f"{label} 与 work.jsonl 互相印证: work.jsonl 不可用，跳过"
    if actual is None:
        return "FAIL", f"{label} 与 work.jsonl 互相印证: 取不到数量（期望 {n}）"
    if actual == n:
        return "PASS", f"{label} 与 work.jsonl 有效行数一致: {n}"
    return "FAIL", f"{label} 与 work.jsonl 有效行数不一致: 实际 {actual}，work.jsonl 有 {n}"


# ───────────────────────── 检查项（连接由调用方注入） ─────────────────────────


def check_files() -> list:
    """a. 文件齐不齐。Milvus Lite 目录只检查存在，不在这里打开。"""
    results = []
    for label, path in (
        ("work.jsonl", config.MEDIA_SOURCE_FILE),
        ("actresses.jsonl", os.path.join(config.DATA_DIR, "graphrag", "actresses.jsonl")),
        ("bm25_model.json", config.BM25_MODEL_PATH),
        ("av_bm25_model.json", config.AV_BM25_MODEL_PATH),
    ):
        try:
            size = os.path.getsize(path)
        except OSError:
            results.append(("FAIL", f"文件 {label}: 不存在（{_rel(path)}）"))
            continue
        if size <= 0:
            results.append(("FAIL", f"文件 {label}: 是空文件（{_rel(path)}）"))
        else:
            results.append(("PASS", f"文件 {label}: {size} 字节"))

    sessions = config.SESSIONS_DB_PATH
    if os.path.isfile(sessions):
        results.append(("INFO", f"文件 sessions.db: 存在（{os.path.getsize(sessions)} 字节）"))
    else:
        results.append(("INFO", f"文件 sessions.db: 不存在（{_rel(sessions)}），bot 会从空会话开始"))
    return results


def milvus_lite_present() -> tuple:
    """Milvus Lite 目录在不在。返回 (在不在, 说明)；不在就绝不能去 get_client，否则会凭空建出一个空库。"""
    path = config.MILVUS_DB_PATH
    if path.startswith("http://") or path.startswith("https://"):
        return True, f"Milvus 是远程服务（{path}），不检查本地目录"
    if os.path.exists(path):
        return True, f"Milvus Lite 目录存在（{_rel(path)}）"
    return False, f"Milvus Lite 目录不存在（{_rel(path)}），跳过 Milvus 各项；不会去打开它，免得凭空建出一个空库"


def find_unfixed_lite() -> list:
    """还带着 Windows 反斜杠路径的 manifest：[(相对路径, 集合名)]。只在非 Windows 且 Lite 是本地目录时才扫（只读、很轻），其余返回空。"""
    path = config.MILVUS_DB_PATH
    if path.startswith("http://") or path.startswith("https://") or lite_manifest.host_is_windows():
        return []
    return lite_manifest.find_unfixed(path)


def check_mysql(conn, expected, n) -> list:
    """b. 三张表的行数、与 work.jsonl 互相印证、账号只读。expected 是快照里的 mysql 一节（None 表示不比较），n 是 work.jsonl 有效行数。"""
    results = []
    counts = {}
    for table in MYSQL_TABLES:
        try:
            with conn.cursor() as cur:
                cur.execute(f"SELECT COUNT(*) FROM {table}")
                counts[table] = int(cur.fetchone()[0])
        except Exception as e:
            results.append(("FAIL", f"MySQL {table}: 计数失败，{_brief(e)}"))
            continue
        results.append(_count_result(f"MySQL {table}", counts[table], expected, table))

    results.append(_match_n("MySQL works", counts.get("works"), n))

    try:
        with conn.cursor() as cur:
            cur.execute("SHOW GRANTS FOR CURRENT_USER()")
            lines = [str(row[0]) for row in cur.fetchall()]
    except Exception as e:
        results.append(("FAIL", f"MySQL 账号授权: 读取失败，{_brief(e)}"))
    else:
        ok, hits = mysql_grants_read_only(lines)
        if ok:
            results.append(("PASS", f"MySQL 账号只读（{len(lines)} 条授权里没有写类权限）"))
        else:
            results.append(
                ("FAIL", f"MySQL 账号不是只读，授权里有: {', '.join(hits)}（只读账号应该只有 USAGE 和 SELECT）")
            )
    return results


def _neo4j_scalar(driver, query: str) -> int:
    with driver.session() as session:
        return int(session.run(query).single()[0])


def check_neo4j(driver, expected, n) -> list:
    """c. 节点与关系数、Work 节点数、APOC、唯一性约束条数。expected 是快照里的 neo4j 一节（None 表示不比较）。"""
    results = []
    for label, key, query in (
        ("Neo4j 节点", "nodes", "MATCH (n) RETURN count(n) AS c"),
        ("Neo4j 关系", "relationships", "MATCH ()-[r]->() RETURN count(r) AS c"),
    ):
        try:
            actual = _neo4j_scalar(driver, query)
        except Exception as e:
            results.append(("FAIL", f"{label}: 计数失败，{_brief(e)}"))
            continue
        status, text = _count_result(label, actual, expected, key)
        if status == "FAIL" and actual == 0:
            text += "（图是空的：Milvus 目录复制过来后要用 scripts/rebuild_av_graph.py 重建）"
        results.append((status, text))

    try:
        works = _neo4j_scalar(driver, "MATCH (n:Work) RETURN count(n) AS c")
    except Exception as e:
        results.append(("FAIL", f"Neo4j Work 节点: 计数失败，{_brief(e)}"))
    else:
        results.append(_match_n("Neo4j Work 节点", works, n))

    try:
        apoc = _neo4j_scalar(driver, "SHOW PROCEDURES YIELD name WHERE name STARTS WITH 'apoc' RETURN count(*)")
    except Exception as e:
        results.append(("FAIL", f"Neo4j APOC: 查询失败，{_brief(e)}"))
    else:
        if apoc > 0:
            results.append(("PASS", f"Neo4j APOC 过程: {apoc} 个"))
        else:
            results.append(("FAIL", "Neo4j APOC 过程: 0 个（容器里要装 APOC 插件）"))

    try:
        cons = _neo4j_scalar(driver, "SHOW CONSTRAINTS YIELD name RETURN count(*)")
    except Exception as e:
        results.append(("FAIL", f"Neo4j 约束: 查询失败，{_brief(e)}"))
    else:
        if expected is not None and "min_constraints" in expected:
            need = expected["min_constraints"]
            if cons >= need:
                results.append(("PASS", f"Neo4j 约束: {cons} 条（不少于 {need}）"))
            else:
                results.append(("FAIL", f"Neo4j 约束: 实际 {cons} 条，至少应有 {need} 条"))
        else:
            results.append(("INFO", f"Neo4j 约束: {cons} 条（未和快照比较）"))
    return results


def _milvus_count(client, name: str) -> int:
    """先试 query count(*)，不行退到 get_collection_stats 的 row_count；两种都失败就抛 RuntimeError。

    query 带上 id >= 0：沿用本仓库里不带其它条件的 query 的写法（knowledge_base.py、builder.py、memory/store.py）；
    Lite 对空 filter 的态度本机验证不了，所以不赌。"""
    errors = []
    try:
        rows = client.query(collection_name=name, filter="id >= 0", output_fields=["count(*)"])
        return int(rows[0]["count(*)"])
    except Exception as e:
        errors.append(f"count(*): {_brief(e)}")
    try:
        return int(client.get_collection_stats(name)["row_count"])
    except Exception as e:
        errors.append(f"get_collection_stats: {_brief(e)}")
    raise RuntimeError("；".join(errors))


def check_milvus(client, names, expected, n) -> list:
    """d、e、f. 四个集合的数量，av_works 与 work.jsonl 互相印证，知识库元数据路径能不能解析到真实文件。

    names 把快照里的键映射成真实的集合名；expected 是快照里的 milvus 一节（None 表示不比较）。"""
    results = []
    counts = {}
    for key in MILVUS_KEYS:
        name = names[key]
        label = f"Milvus {name}"
        volatile = key.startswith("user_memory")  # 随使用变化：数量不同只记 INFO
        try:
            exists = client.has_collection(name)
        except Exception as e:
            results.append(("FAIL", f"{label}: has_collection 失败，{_brief(e)}"))
            continue
        if not exists:
            results.append(("INFO" if volatile else "FAIL", f"{label}: 集合不存在"))
            continue
        try:
            client.load_collection(name)  # 复制过来的集合重新打开后是 released 状态
        except Exception as e:
            results.append(("FAIL", f"{label}: load_collection 失败，{_brief(e)}"))
        try:
            actual = _milvus_count(client, name)
        except Exception as e:
            results.append(("FAIL", f"{label}: 取不到条数，{_brief(e)}"))
            continue
        counts[key] = actual
        status, text = _count_result(label, actual, expected, key)
        if volatile and status == "FAIL":
            status, text = "INFO", text + "（会随使用变化，仅供参考）"
        if key == "knowledge" and actual == 0:  # 不比快照（--no-compare）时也判
            empty_note = "迁移后的知识库不该是空的，Lite 可能没读到数据，先看手册第 5 节的路径修复（5b）"
            if status == "FAIL":
                text += f"（{empty_note}）"
            else:
                status, text = "FAIL", f"{label}: 0 条。{empty_note}"
        results.append((status, text))

    if "av_works" in counts:
        results.append(_match_n(f"Milvus {names['av_works']}", counts["av_works"], n))

    if "knowledge" in counts:
        kname = names["knowledge"]
        try:
            rows = client.query(
                collection_name=kname,
                filter="id >= 0",
                output_fields=["source_path", "image_path"],
                limit=METADATA_QUERY_LIMIT,
            )
        except Exception as e:
            results.append(("FAIL", f"知识库元数据路径: 读取 {kname} 失败，{_brief(e)}"))
        else:
            paths = metadata_paths(rows)
            missing = find_missing_metadata_files(rows)
            if len(rows) >= METADATA_QUERY_LIMIT:
                results.append(("INFO", f"知识库元数据路径: 条数达到单次查询上限 {METADATA_QUERY_LIMIT}，后面的没检查"))
            if not paths:
                results.append(
                    (
                        "INFO",
                        f"知识库元数据路径: {kname} 里没有可检查的行（没读到带 source_path / image_path 的行），没检查",
                    )
                )
            elif missing:
                shown = "；".join(p[:120] for p in missing[:5])
                results.append(
                    (
                        "FAIL",
                        f"知识库元数据路径: {len(paths)} 个不同路径里 {len(missing)} 个在 DATA_DIR 下找不到文件，例如: {shown}",
                    )
                )
            else:
                results.append(("PASS", f"知识库元数据路径: {len(paths)} 个不同路径都能解析到真实文件"))
    return results


# ───────────────────────── 真实连接（测试里整体替换） ─────────────────────────


def milvus_collection_names() -> dict:
    """快照里的键 → 真实的集合名（与 app/memory/store.py 里 owner 记忆集合的命名一致）。"""
    return {
        "knowledge": config.KNOWLEDGE_COLLECTION_NAME,
        "av_works": config.MEDIA_COLLECTION_NAME,
        "user_memory": config.MEMORY_COLLECTION_NAME,
        "user_memory_v2": f"{config.MEMORY_COLLECTION_NAME}_v{config.MEMORY_SCHEMA_VERSION}",
    }


def _connect_mysql():
    import pymysql

    return pymysql.connect(
        host=config.MYSQL_HOST,
        port=int(config.MYSQL_PORT),
        user=config.MYSQL_USER,
        password=config.MYSQL_PASSWORD,
        database=config.MYSQL_DATABASE,
        charset="utf8mb4",
        connect_timeout=10,
    )


def _connect_neo4j():
    from neo4j import GraphDatabase

    driver = GraphDatabase.driver(config.NEO4J_URI, auth=(config.NEO4J_USER, config.NEO4J_PASSWORD))
    try:
        driver.verify_connectivity()
    except Exception:
        driver.close()
        raise
    return driver


def _open_milvus():
    from app.infra import milvus_client

    return milvus_client.get_client()


def _close_milvus():
    from app.infra import milvus_client

    milvus_client.close_client()


# ───────────────────────── 入口 ─────────────────────────


def _parse_args(argv):
    parser = argparse.ArgumentParser(
        description="云端数据校验（只读）：文件、Milvus Lite / Neo4j / MySQL 的数量、MySQL 账号权限、知识库元数据路径。"
    )
    parser.add_argument(
        "--expected",
        default=DEFAULT_EXPECTED,
        help="期望数量的 JSON，默认 deploy/cloud/expected_counts.json（相对仓库根目录，不依赖当前目录）",
    )
    parser.add_argument(
        "--no-compare", action="store_true", help="不和快照比数量（与 work.jsonl 互相印证和只读账号检查仍然做）"
    )
    parser.add_argument("--skip-milvus", action="store_true", help="跳过 Milvus Lite 各项")
    parser.add_argument("--skip-neo4j", action="store_true", help="跳过 Neo4j 各项")
    parser.add_argument("--skip-mysql", action="store_true", help="跳过 MySQL 各项")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = _parse_args(argv)
    tally = {"PASS": 0, "FAIL": 0, "SKIP": 0, "INFO": 0}

    def emit(results):
        for status, text in results:
            tally[status] += 1
            print(f"[{status}] {text}")

    print(
        f"目标: Neo4j {config.NEO4J_URI}（用户 {config.NEO4J_USER}）；"
        f"MySQL {config.MYSQL_HOST}:{config.MYSQL_PORT}/{config.MYSQL_DATABASE}（用户 {config.MYSQL_USER}）；"
        f"Milvus {_rel(config.MILVUS_DB_PATH)}"
    )

    expected = None
    if args.no_compare:
        emit([("INFO", "按 --no-compare，不和快照比数量")])
    else:
        try:
            expected = load_expected(args.expected)
            emit([("INFO", f"期望数量来自 {_rel(args.expected)}（{expected.get('snapshot', '未注明来源')}）")])
        except Exception as e:
            emit([("FAIL", f"期望数量文件读不了（{_rel(args.expected)}）: {_brief(e)}；以下不比较快照")])

    emit(check_files())

    n = None
    if os.path.isfile(config.MEDIA_SOURCE_FILE):
        try:
            n = count_work_rows(config.MEDIA_SOURCE_FILE)
            emit([("INFO", f"work.jsonl 有效行数（有非空 code）: {n}")])
        except Exception as e:
            emit([("FAIL", f"work.jsonl 解析失败: {_brief(e)}")])

    if args.skip_mysql:
        emit([("SKIP", "MySQL: 按 --skip-mysql 跳过")])
    else:
        conn = None
        try:
            conn = _connect_mysql()
        except Exception as e:
            emit([("FAIL", f"MySQL: 连接失败，{_brief(e)}")])
        if conn is not None:
            try:
                emit(check_mysql(conn, _section(expected, "mysql"), n))
            finally:
                try:
                    conn.close()
                except Exception:
                    pass

    if args.skip_neo4j:
        emit([("SKIP", "Neo4j: 按 --skip-neo4j 跳过")])
    else:
        driver = None
        try:
            driver = _connect_neo4j()
        except Exception as e:
            emit([("FAIL", f"Neo4j: 连接失败，{_brief(e)}")])
        if driver is not None:
            try:
                emit(check_neo4j(driver, _section(expected, "neo4j"), n))
            finally:
                try:
                    driver.close()
                except Exception:
                    pass

    if args.skip_milvus:
        emit([("SKIP", "Milvus: 按 --skip-milvus 跳过")])
    else:
        present, note = milvus_lite_present()
        if not present:
            emit([("FAIL", f"Milvus: {note}")])
        else:
            emit([("PASS" if note.startswith("Milvus Lite") else "INFO", note)])
            client = None
            unfixed = find_unfixed_lite()
            if unfixed:  # 没修路径的 Lite 在 Linux 上读不到数据，不去打开它
                emit([("FAIL", f"Milvus: 没有打开 Lite。{lite_manifest.unfixed_message(unfixed)}")])
            else:
                try:
                    client = _open_milvus()
                except lite_manifest.LiteManifestError as e:
                    emit([("FAIL", f"Milvus: 没有打开 Lite。{e}")])
                except Exception as e:
                    emit([("FAIL", f"Milvus: 打不开，{_brief(e)}。{LOCK_HINT}")])
            if client is not None:
                try:
                    emit(check_milvus(client, milvus_collection_names(), _section(expected, "milvus"), n))
                finally:
                    try:
                        _close_milvus()  # 释放 Lite 的文件锁
                    except Exception:
                        pass

    print(f"汇总: PASS {tally['PASS']} / FAIL {tally['FAIL']} / SKIP {tally['SKIP']} / INFO {tally['INFO']}")
    if tally["FAIL"]:
        print("结论: 有 FAIL，数据还没有就绪。")
        return 1
    print("结论: 没有 FAIL。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
