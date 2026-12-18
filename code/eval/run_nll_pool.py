#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""RUC 集群上的多进程 NLL CV worker pool。

所有 SLURM 作业共享同一个任务队列目录，通过原子 mkdir 领取单个种子任务；
每个种子只做 5 折留出 NLL 选参，不拟合最终模型。结果逐种子原子落盘为 JSON。
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import csv
import gc
import hashlib
import json
import multiprocessing as mp
import socket
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
CODE_DIR = EVAL_DIR.parent
for _d in (str(CODE_DIR), str(EVAL_DIR)):
    if _d not in sys.path:
        sys.path.insert(0, _d)


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def task_key(family: str, T: int, nt: int, seed: int) -> str:
    return "%s_VEM_T%d_nt%d_seed%04d" % (family, int(T), int(nt), int(seed))


def result_path(base: Path, family: str, T: int, nt: int, seed: int) -> Path:
    return base / "cv_results" / ("%s_VEM" % family) / ("T%d_nt%d" % (int(T), int(nt))) / ("seed_%04d.json" % int(seed))


def load_tasks(tasks_path: Path):
    rows = []
    with open(tasks_path, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            rows.append({
                "family": r["family"], "T": int(r["T"]), "nt": int(r["nt"]), "seed": int(r["seed"]),
            })
    return rows


def try_claim(claim_dir: Path, stale_dir: Path, key: str, stale_s: float) -> bool:
    """原子领取：mkdir 成功即唯一 owner；旧 claim 超时后移入 stale 目录。"""
    if claim_dir.exists():
        return False
    try:
        os.mkdir(claim_dir)
        return True
    except FileExistsError:
        return False


def worker_loop(args_tuple):
    base_str, wid, stale_s, task_subset = args_tuple
    base = Path(base_str)
    # 延迟导入：保证子进程在导入 numpy 前就已设置线程环境变量
    from run_nll_cv import run_task

    claims = base / "queue" / "claims"
    stale = base / "queue" / "stale"
    claims.mkdir(parents=True, exist_ok=True)
    stale.mkdir(parents=True, exist_ok=True)

    n_done = 0
    for t in task_subset:
        family, T, nt, seed = t["family"], int(t["T"]), int(t["nt"]), int(t["seed"])
        key = task_key(family, T, nt, seed)
        out = result_path(base, family, T, nt, seed)
        if out.exists():
            continue
        claim = claims / key
        # 若已有陈旧 claim 且没有结果，尝试原子挪走；仍存活的 claim 不抢
        if claim.exists():
            try:
                age = time.time() - claim.stat().st_mtime
                if age > stale_s:
                    os.rename(claim, stale / (key + ".stale.%d" % time.time_ns()))
                else:
                    continue
            except FileNotFoundError:
                pass
            except OSError:
                continue
        if not try_claim(claim, stale, key, stale_s):
            continue
        # 拿到 claim 后再次确认结果（避免与刚完成的任务竞争）
        if out.exists():
            continue
        print("[%s] START wid=%d host=%s key=%s job=%s" % (
            utc_now(), wid, socket.gethostname(), key, os.environ.get("SLURM_JOB_ID", "")), flush=True)
        t0 = time.time()
        res = run_task(family, T, nt, seed, out, criterion="nll", fix_stage3=True)
        dt = time.time() - t0
        if res.get("status") == "ok":
            print("[%s] DONE wid=%d key=%s seed=%d lambda=(%s) wall_s=%.2f" % (
                utc_now(), wid, key, seed, ",".join("%g" % v for v in res["selected_lambda"]), dt), flush=True)
            n_done += 1
        else:
            print("[%s] ERROR wid=%d key=%s error=%s wall_s=%.2f" % (
                utc_now(), wid, key, res.get("error"), dt), flush=True)
        try:
            gc.collect()
        except Exception:
            pass
    return n_done


def _heartbeat(base_str: str, interval_s: float = 600.0):
    import threading
    base = Path(base_str)
    while True:
        time.sleep(interval_s)
        try:
            n = sum(1 for _ in (base / "cv_results").rglob("*.json"))
            print("[%s] HEARTBEAT results=%d" % (utc_now(), n), flush=True)
        except Exception as e:
            print("[%s] HEARTBEAT error=%r" % (utc_now(), e), flush=True)


def main():
    ap = argparse.ArgumentParser(description="RUC pool of NLL-only VEM CV workers")
    ap.add_argument("--base", required=True)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "16")))
    ap.add_argument("--stale-hours", type=float, default=48.0)
    ap.add_argument("--tasks", default=None)
    ap.add_argument("--config", default=None)
    ap.add_argument("--heartbeat-sec", type=float, default=600.0)
    a = ap.parse_args()
    base = Path(a.base)
    tasks_path = Path(a.tasks) if a.tasks else base / "tasks.txt"
    tasks = load_tasks(tasks_path)
    cfg_path = Path(a.config) if a.config else base / "config_plan.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}
    print("[POOL-CONFIG] %s" % json.dumps(cfg, ensure_ascii=False, sort_keys=True), flush=True)
    fp_path = base / "code_fingerprint.json"
    if fp_path.is_file():
        print("[POOL-CODE-FINGERPRINT] %s" % fp_path.read_text(encoding="utf-8").strip(), flush=True)
    print("[POOL] start=%s host=%s job=%s workers=%d n_tasks=%d criteria=%s fix_stage3=%s K_fold=5 cv_seed=1" % (
        utc_now(), socket.gethostname(), os.environ.get("SLURM_JOB_ID", ""), a.workers,
        len(tasks), cfg.get("criterion"), cfg.get("fix_stage3")), flush=True)
    print("[POOL] stage3_index_rule=%s" % cfg.get("stage3_index_rule", "grid_pc[argmin]"), flush=True)
    (base / "cv_results").mkdir(parents=True, exist_ok=True)
    (base / "logs").mkdir(parents=True, exist_ok=True)

    # 按固定步长交错分配遍历起点，各 worker 竞争领取；不会预先占住任务
    subsets = [tasks[w::max(1, a.workers)] for w in range(a.workers)]
    ctx = mp.get_context("spawn")
    procs = []
    for w in range(a.workers):
        p = ctx.Process(target=worker_loop, args=((str(base), w, a.stale_hours * 3600.0, subsets[w]),), daemon=False)
        p.start()
        procs.append(p)
    if a.heartbeat_sec and a.heartbeat_sec > 0:
        import threading
        th = threading.Thread(target=_heartbeat, args=(str(base), a.heartbeat_sec), daemon=True)
        th.start()
    for p in procs:
        p.join()
    bad = [p.exitcode for p in procs if p.exitcode not in (0, None)]
    n = sum(1 for _ in (base / "cv_results").rglob("*.json"))
    print("[%s] POOL-DONE results=%d bad_exitcodes=%s" % (utc_now(), n, bad), flush=True)
    return 0 if not bad else 2


if __name__ == "__main__":
    sys.exit(main())
