"""统一 pytest 测试入口（纯标准库 + _lanes，不依赖 app.*）。

用法示例：
  uv run --group test python tests/run_tests.py                     # 共享道 + 隔离道全量运行
  uv run --group test python tests/run_tests.py --cov               # 带覆盖率的全量运行
  uv run --group test python tests/run_tests.py --check-collection  # 逐文件收集对账（不跑测试）
  uv run --group test python tests/run_tests.py --lane shared --shuffle-files
  uv run --group test python tests/run_tests.py --lane isolated --jobs 4
"""

import argparse
import concurrent.futures
import json
import os
import random
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

TESTS_DIR = Path(__file__).resolve().parent
ROOT = TESTS_DIR.parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

import _lanes  # noqa: E402

SHARED_TIMEOUT_SECONDS = 1200
ISOLATED_TIMEOUT_SECONDS = 600
COLLECTION_TIMEOUT_SECONDS = 120
DEFAULT_WORKERS = min(4, os.cpu_count() or 1)
_AUTO_SEED = object()

# 覆盖率：每个 pytest 调用各写各的数据文件（隔离道并发时不能共用一个 .coverage），跑完再合并。
COV_PARTS_DIR = ROOT / ".coverage_parts"
_COV_ENABLED = False

_PROCS_LOCK = threading.Lock()
_ACTIVE_PROCS: set[subprocess.Popen] = set()
_PRINT_LOCK = threading.Lock()
_CANCEL_EVENT = threading.Event()


@dataclass
class RunResult:
    """单次 pytest 子进程执行结果。"""

    name: str
    lane: str
    returncode: int
    passed: int
    failed: int
    skipped: int
    errors: int
    elapsed: float
    timed_out: bool
    output: str

    @property
    def ok(self) -> bool:
        # pytest 退出码 5（未收集到用例）、超时、崩溃均视为失败
        return (not self.timed_out) and self.returncode == 0


def _child_env(cov_name: str | None = None) -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    if _COV_ENABLED and cov_name:
        safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", cov_name).strip("_")
        env["COVERAGE_FILE"] = str(COV_PARTS_DIR / f".coverage.{safe}")
    return env


def _discover_test_files() -> tuple[list[str], list[str]]:
    """发现 tests/ 下排除 IGNORED 后的 smoke_*.py 与 test_*.py（返回相对 tests/ 的 POSIX 路径）。"""
    ignored = set(_lanes.IGNORED)
    smoke_files: list[str] = []
    plain_files: list[str] = []
    for path in sorted(TESTS_DIR.rglob("*.py")):
        rel = path.relative_to(TESTS_DIR).as_posix()
        if rel in ignored:
            continue
        name = path.name
        if name.startswith("smoke_"):
            smoke_files.append(rel)
        elif name.startswith("test_"):
            plain_files.append(rel)
    return smoke_files, plain_files


def _terminate_proc_tree(proc: subprocess.Popen) -> None:
    """跨平台终止子进程及其派生的 xdist / 测试子进程树。"""
    if proc.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
    else:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
        try:
            proc.wait(timeout=3)
            return
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()


def _terminate_all_active() -> None:
    _CANCEL_EVENT.set()
    with _PROCS_LOCK:
        procs = list(_ACTIVE_PROCS)
    for proc in procs:
        _terminate_proc_tree(proc)


def _run_pytest_subprocess(
    args: list[str], timeout_seconds: int, cov_name: str | None = None
) -> tuple[int, str, float, bool]:
    """执行一次 pytest 子进程并整块捕获合并输出；支持总超时与 Ctrl-C 进程树清理。"""
    if _CANCEL_EVENT.is_set():
        return 130, "已取消执行\n", 0.0, False

    cmd = [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", *args]
    if _COV_ENABLED and cov_name:
        cmd += ["--cov", "--cov-report="]
    popen_kwargs: dict = {
        "cwd": str(ROOT),
        "env": _child_env(cov_name),
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.STDOUT,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
    }
    if os.name != "nt":
        popen_kwargs["start_new_session"] = True

    start = time.monotonic()
    proc = subprocess.Popen(cmd, **popen_kwargs)
    with _PROCS_LOCK:
        _ACTIVE_PROCS.add(proc)

    timed_out = False
    output = ""
    try:
        output, _ = proc.communicate(timeout=timeout_seconds)
    except subprocess.TimeoutExpired:
        timed_out = True
        _terminate_proc_tree(proc)
        try:
            rest, _ = proc.communicate(timeout=5)
            output = rest or ""
        except subprocess.TimeoutExpired:
            output = ""
    finally:
        with _PROCS_LOCK:
            _ACTIVE_PROCS.discard(proc)

    elapsed = time.monotonic() - start
    rc = proc.returncode if proc.returncode is not None else 1
    if timed_out:
        output = f"{output}\n[TIMEOUT] 超过总超时限制 {timeout_seconds}s，已终止子进程。\n"
        rc = 124
    return rc, output, elapsed, timed_out


def _parse_pytest_summary(output: str) -> tuple[int, int, int, int]:
    """从 pytest 末尾摘要行提取 (passed, failed, skipped, errors)。"""
    matches = re.findall(
        r"^=+\s+(.+?)\s+in\s+[\d.]+s(?:\s+\([^)]+\))?\s+=+$",
        output,
        flags=re.MULTILINE,
    )
    if not matches:
        return 0, 0, 0, 0
    summary = matches[-1]

    def _extract(pattern: str) -> int:
        m = re.search(pattern, summary)
        return int(m.group(1)) if m else 0

    return (
        _extract(r"(\d+)\s+passed"),
        _extract(r"(\d+)\s+failed"),
        _extract(r"(\d+)\s+skipped"),
        _extract(r"(\d+)\s+errors?"),
    )


def _run_and_parse(name: str, lane: str, args: list[str], timeout_seconds: int) -> RunResult:
    rc, output, elapsed, timed_out = _run_pytest_subprocess(args, timeout_seconds, cov_name=name)
    passed, failed, skipped, errors = _parse_pytest_summary(output)
    return RunResult(
        name=name,
        lane=lane,
        returncode=rc,
        passed=passed,
        failed=failed,
        skipped=skipped,
        errors=errors,
        elapsed=elapsed,
        timed_out=timed_out,
        output=output,
    )


def _collect_single_file(rel: str) -> tuple[str, int, int, str]:
    """对单个测试文件执行 pytest --collect-only -q，返回 (rel, returncode, count, output)。"""
    rc, output, _elapsed, timed_out = _run_pytest_subprocess(
        ["--collect-only", "-q", f"tests/{rel}"],
        COLLECTION_TIMEOUT_SECONDS,
    )
    if timed_out:
        return rel, rc, 0, output
    if rc == 5:
        return rel, rc, 0, output
    m = re.search(r"(\d+)\s+tests?\s+collected", output)
    if m:
        return rel, rc, int(m.group(1)), output
    nodes = [ln for ln in output.splitlines() if "::" in ln and ln.strip().startswith("tests/")]
    return rel, rc, len(nodes), output


def _run_pool(fn, items: list[str], jobs: int) -> list:
    """用线程池并发执行 fn，并在 Ctrl-C / 异常时先终止全部子进程再等待线程收敛。"""
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=jobs)
    try:
        future_map = {executor.submit(fn, item): item for item in items}
        done_map: dict = {}
        for fut in concurrent.futures.as_completed(future_map):
            item = future_map[fut]
            done_map[item] = fut.result()
        return [done_map[item] for item in items if item in done_map]
    except BaseException:
        _terminate_all_active()
        executor.shutdown(wait=True, cancel_futures=True)
        raise
    else:
        executor.shutdown(wait=True)


def run_check_collection(jobs: int) -> int:
    """执行 --check-collection：校验全部 smoke_*.py 与 test_*.py 的用例收集数。"""
    smoke_files, plain_files = _discover_test_files()
    smoke_set = set(smoke_files)
    expected = _lanes.EXPECTED_CASES

    problems: list[str] = []
    unknown_smokes = sorted(f for f in smoke_files if f not in expected)
    missing_smokes = sorted(f for f in expected if f not in smoke_set)
    if unknown_smokes:
        problems.append(f"存在未登记在 EXPECTED_CASES 的 smoke_*.py: {unknown_smokes}")
    if missing_smokes:
        problems.append(f"EXPECTED_CASES 中存在磁盘缺失文件: {missing_smokes}")

    targets = sorted((smoke_set & set(expected)) | set(plain_files))
    collected_results = _run_pool(_collect_single_file, targets, jobs)

    print("收集对账结果:")
    total_got = 0
    smoke_got = 0
    for rel, rc, got, output in collected_results:
        if rel in expected:
            exp = expected[rel]
            smoke_got += got
            total_got += got
            status = "OK"
            if rc not in (0, 5):
                status = f"ERR(rc={rc})"
                problems.append(f"{rel}: 收集失败 (rc={rc})\n{output.strip()}")
            elif got == 0 or got < exp:
                status = f"少于期望(期望 {exp}, 实际 {got})"
                problems.append(f"{rel}: 收集少于期望或为 0 (期望 {exp}, 实际 {got})")
            elif got > exp:
                status = f"多于期望(期望 {exp}, 实际 {got}) — 请更新快照并写明原因"
                problems.append(f"{rel}: 收集多于期望 (期望 {exp}, 实际 {got})，请更新快照并写明原因")
            print(f"  {rel:<28} 期望={exp:>3}  实际={got:>3}  [{status}]")
        else:
            total_got += got
            if rc != 0 or got < 1:
                status = f"ERR(rc={rc}, got={got})"
                problems.append(f"{rel}: test_*.py 至少应收集到 1 个用例 (rc={rc}, 实际 {got})\n{output.strip()}")
            else:
                status = "OK"
            print(f"  {rel:<28} 期望>= 1  实际={got:>3}  [{status}]")

    expected_total = sum(expected.values())
    print(
        f"\n对账汇总: smoke 文件 {len(expected)} 个, smoke 用例 实际={smoke_got} / 期望={expected_total}, "
        f"test_*.py {len(plain_files)} 个, 合计={total_got}"
    )

    if problems:
        print("\n对账失败项:")
        for p in problems:
            print(f"  - {p}")
        return 1
    print("收集对账全部一致。")
    return 0


def _print_result_block(res: RunResult) -> None:
    status = "TIMEOUT" if res.timed_out else ("PASS" if res.ok else f"FAIL(rc={res.returncode})")
    header = (
        f"=== [{res.lane}] {res.name} | {status} | "
        f"passed={res.passed} failed={res.failed} skipped={res.skipped} errors={res.errors} "
        f"耗时={res.elapsed:.2f}s ==="
    )
    with _PRINT_LOCK:
        print(header, flush=True)
        if res.output:
            print(res.output.rstrip(), flush=True)
        print("", flush=True)


def _print_summary_table(results: list[RunResult], total_elapsed: float) -> None:
    print("=" * 82)
    print(f"{'目标':<34} {'状态':<12} {'通过':>6} {'失败':>6} {'跳过':>6} {'耗时':>10}")
    print("-" * 82)
    sum_p = sum_f = sum_s = 0
    for r in results:
        status = "TIMEOUT" if r.timed_out else ("PASS" if r.ok else f"FAIL({r.returncode})")
        fail_cnt = r.failed + r.errors
        sum_p += r.passed
        sum_f += fail_cnt
        sum_s += r.skipped
        print(f"{r.name:<34} {status:<12} {r.passed:>6} {fail_cnt:>6} {r.skipped:>6} {r.elapsed:>9.2f}s")
    print("-" * 82)
    print(f"{'合计':<34} {'':<12} {sum_p:>6} {sum_f:>6} {sum_s:>6} {total_elapsed:>9.2f}s")
    print("=" * 82)


_SKIP_LINE_RE = re.compile(r"^SKIPPED \[(\d+)\] (.+)$")
_CONFTEST_LOC_RE = re.compile(r"^tests[/\\]conftest\.py:\d+:\s*")


def _print_skip_list(results: list[RunResult]) -> None:
    """汇总表后输出去重累加的跳过清单（仅剥离 conftest 兼容层位置前缀）。"""
    counts: dict[str, int] = {}
    for res in results:
        for line in res.output.splitlines():
            m = _SKIP_LINE_RE.match(line)
            if not m:
                continue
            reason = _CONFTEST_LOC_RE.sub("", m.group(2))
            counts[reason] = counts.get(reason, 0) + int(m.group(1))
    if not counts:
        return
    print("跳过清单：")
    for reason, count in counts.items():
        print(f"  [{count}] {reason}")


def _print_coverage_report() -> None:
    """合并各 pytest 调用的覆盖率数据并打印汇总（总计 / 按目录 / 未覆盖最多的文件与函数 / 从未被执行的文件），同时生成 htmlcov/。

    口径固定为"语句覆盖"：即使以后在配置里打开 branch，这里的数字也不变（分支信息只出现在 htmlcov/ 里）。
    """
    parts = sorted(COV_PARTS_DIR.glob(".coverage.*"))
    if not parts:
        print("覆盖率：没有生成任何数据文件，已跳过。", file=sys.stderr)
        return
    env = _child_env()
    env["COVERAGE_FILE"] = str(ROOT / ".coverage")

    def cov(*cov_args: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, "-m", "coverage", *cov_args],
            cwd=str(ROOT),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )

    (ROOT / ".coverage").unlink(missing_ok=True)
    r = cov("combine", *[str(p) for p in parts])
    if r.returncode != 0:
        print(f"覆盖率：合并数据失败\n{r.stdout}{r.stderr}", file=sys.stderr)
        return
    json_path = COV_PARTS_DIR / "coverage.json"
    r = cov("json", "-o", str(json_path), "-q")
    if r.returncode != 0 or not json_path.exists():
        print(f"覆盖率：生成 JSON 失败\n{r.stdout}{r.stderr}", file=sys.stderr)
        return
    data = json.loads(json_path.read_text(encoding="utf-8"))
    cov("html", "-d", str(ROOT / "htmlcov"), "-q")

    def miss_of(sm: dict) -> int:
        m = sm["missing_lines"]
        return len(m) if isinstance(m, list) else m

    def pct_of(sm: dict) -> float:
        return sm.get("percent_statements_covered", sm["percent_covered"])

    files = {k.replace("\\", "/"): v["summary"] for k, v in data["files"].items()}
    by_dir: dict[str, list[int]] = {}
    for name, sm in files.items():
        segs = name.split("/")
        key = "/".join(segs[:2]) if len(segs) > 2 else segs[0] + "/(根)"
        agg = by_dir.setdefault(key, [0, 0])
        agg[0] += sm["num_statements"]
        agg[1] += miss_of(sm)

    def pct(total: int, miss: int) -> str:
        return "100.0%" if total == 0 else f"{(total - miss) * 100 / total:5.1f}%"

    total_stmts = sum(v[0] for v in by_dir.values())
    total_miss = sum(v[1] for v in by_dir.values())
    print(f"\n覆盖率汇总（语句覆盖；合并了 {len(parts)} 份数据文件）")
    print(f"  总计: {total_stmts} 条语句，未覆盖 {total_miss} 条，覆盖率 {pct(total_stmts, total_miss).strip()}")
    print(f"  {'目录':<28}{'语句':>7}{'未覆盖':>8}{'覆盖率':>9}")
    for key, (total, miss) in sorted(by_dir.items()):
        print(f"  {key:<28}{total:>7}{miss:>8}{pct(total, miss):>9}")

    print("\n未覆盖语句最多的 15 个文件：")
    for name, sm in sorted(files.items(), key=lambda kv: -miss_of(kv[1]))[:15]:
        print(f"  {name:<46}{sm['num_statements']:>6} 条，未覆盖 {miss_of(sm):>5}，{pct_of(sm):5.1f}%")

    funcs = []
    for path, fd in data["files"].items():
        for fname, fv in fd.get("functions", {}).items():
            sm = fv["summary"]
            if fname and sm["num_statements"] >= 8 and miss_of(sm) > 0:  # fname 为空串表示模块级代码
                funcs.append((miss_of(sm), sm["num_statements"], path.replace("\\", "/"), fname))
    funcs.sort(reverse=True)
    print("\n未覆盖语句最多的 15 个函数（至少 8 条语句）：")
    for miss, total, path, fname in funcs[:15]:
        print(f"  {path}::{fname}  未覆盖 {miss}/{total}")

    never = sorted(n for n, sm in files.items() if sm["num_statements"] > 0 and sm["covered_lines"] == 0)
    if never:
        print(f"\n从未被执行的文件（共 {len(never)} 个）：")
        for name in never:
            print(f"  {name}")
    print("\nHTML 报告：htmlcov/index.html；数据文件：.coverage")
    shutil.rmtree(COV_PARTS_DIR, ignore_errors=True)


def run_suites(lane: str, workers: int, jobs: int, shuffle_seed: int | None) -> int:
    """按配置依次执行共享道与隔离道，并打印汇总表。"""
    smoke_files, plain_files = _discover_test_files()
    isolated_set = set(_lanes.ISOLATED)
    all_files = smoke_files + plain_files
    shared_files = [f for f in all_files if f not in isolated_set]

    results: list[RunResult] = []
    wall_start = time.monotonic()

    if lane in ("shared", "all"):
        if shuffle_seed is not None:
            random.Random(shuffle_seed).shuffle(shared_files)
            print(f"[共享道] 文件顺序已打乱 (SEED={shuffle_seed})", flush=True)
        if shared_files:
            shared_args = [f"tests/{f}" for f in shared_files]
            if workers > 0:
                shared_args = ["-n", str(workers), "--dist", "loadfile", *shared_args]
            print(f"[共享道] 开始运行 {len(shared_files)} 个文件 (workers={workers})...", flush=True)
            res = _run_and_parse(f"shared ({len(shared_files)} files)", "共享道", shared_args, SHARED_TIMEOUT_SECONDS)
            _print_result_block(res)
            results.append(res)

    if lane in ("isolated", "all") and not _CANCEL_EVENT.is_set():
        isolated_targets = [f for f in _lanes.ISOLATED if f not in set(_lanes.IGNORED)]
        print(f"[隔离道] 开始运行 {len(isolated_targets)} 个文件 (jobs={jobs})...", flush=True)

        def _run_isolated(rel: str) -> RunResult:
            res = _run_and_parse(rel, "隔离道", [f"tests/{rel}"], ISOLATED_TIMEOUT_SECONDS)
            _print_result_block(res)
            return res

        results.extend(_run_pool(_run_isolated, isolated_targets, jobs))

    total_elapsed = time.monotonic() - wall_start
    _print_summary_table(results, total_elapsed)
    _print_skip_list(results)
    if _COV_ENABLED:
        _print_coverage_report()

    if not results:
        print("错误：未执行任何测试。", file=sys.stderr)
        return 1
    return 0 if all(r.ok for r in results) else 1


def _parse_shuffle_seed(raw: str | object | None) -> int | None:
    if raw is None:
        return None
    if raw is _AUTO_SEED:
        return random.SystemRandom().randrange(1, 2**31)
    try:
        return int(str(raw))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"--shuffle-files 需要整数 SEED，收到: {raw!r}") from exc


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="统一 pytest 测试入口（共享道 + 隔离道）")
    parser.add_argument(
        "--lane", choices=("shared", "isolated", "all"), default="all", help="只跑指定道或全部（默认 all）"
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=DEFAULT_WORKERS,
        help=f"共享道 xdist worker 数，0 表示关闭（默认 {DEFAULT_WORKERS}）",
    )
    parser.add_argument(
        "--jobs", type=int, default=DEFAULT_WORKERS, help=f"隔离道与对账并发度（默认 {DEFAULT_WORKERS}）"
    )
    parser.add_argument(
        "--shuffle-files",
        nargs="?",
        const=_AUTO_SEED,
        default=None,
        metavar="SEED",
        help="打乱共享道文件顺序（可选指定整数 SEED）",
    )
    parser.add_argument("--check-collection", action="store_true", help="仅做逐文件收集对账，不执行测试")
    parser.add_argument(
        "--cov", action="store_true", help="统计覆盖率：各 pytest 调用分别记录再合并，打印汇总并生成 htmlcov/"
    )

    args = parser.parse_args(argv)
    if args.workers < 0:
        parser.error("--workers 不能为负数")
    if args.jobs < 1:
        parser.error("--jobs 至少为 1")
    try:
        shuffle_seed = _parse_shuffle_seed(args.shuffle_files)
    except argparse.ArgumentTypeError as exc:
        parser.error(str(exc))

    if args.cov and args.check_collection:
        parser.error("--cov 不能与 --check-collection 同用")
    if args.cov:
        global _COV_ENABLED
        _COV_ENABLED = True
        shutil.rmtree(COV_PARTS_DIR, ignore_errors=True)
        COV_PARTS_DIR.mkdir(parents=True)

    try:
        if args.check_collection:
            return run_check_collection(args.jobs)
        return run_suites(args.lane, args.workers, args.jobs, shuffle_seed)
    except KeyboardInterrupt:
        print("\n收到中断信号，正在终止全部测试子进程...", file=sys.stderr, flush=True)
        _terminate_all_active()
        return 130


if __name__ == "__main__":
    sys.exit(main())
