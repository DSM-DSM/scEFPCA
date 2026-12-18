#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""只用留出 NLL 做 5 折交叉验证的 VEM 选参入口（不拟合最终全样本模型）。

与旧 simulation 的唯一数值差别：
  1) 选择准则由 Bernoulli MCR / Poisson RMSE 改为对应分布的留出 NLL；
  2) 第三阶段 lambda_pc 从被搜索的 grid_pc 中取最优值（修复旧代码误从 grid_mut 取值的 bug）。
数据生成、种子、5 折划分、初值、优化器、候选网格和 EM 设置均沿用原模拟。
"""
from __future__ import annotations

import os

# 固定数值库线程，必须在导入 numpy/scipy 前设置
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import hashlib
import json
import platform
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

EVAL_DIR = Path(__file__).resolve().parent
CODE_DIR = EVAL_DIR.parent
for _d in (str(CODE_DIR), str(EVAL_DIR)):
    if _d not in sys.path:
        sys.path.insert(0, _d)

from estimation.model_config import ModelConfig
from estimation.em_runner import generate_simulation_data
from estimation.em_bridge import create_em_bridge
from models.basis_construction import construct_spatial_basis, construct_temporal_basis
from models.cross_validation import CrossValidator, get_default_grid


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _jsonable(obj.tolist())
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, float) and not np.isfinite(obj):
        return str(obj)
    return obj


def code_fingerprint() -> dict:
    names = [
        "models/cross_validation.py",
        "estimation/em_runner.py",
        "estimation/em_vem.py",
        "estimation/em_bridge.py",
        "estimation/model_config.py",
        "models/data_generation.py",
        "models/basis_construction.py",
        "eval/run_nll_cv.py",
    ]
    out = {}
    for rel in names:
        p = CODE_DIR / rel
        out[rel] = hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None
    return out


def atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.%d" % os.getpid())
    tmp.write_text(json.dumps(_jsonable(payload), ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def build_cv_components(family: str, n_time: int, nt: int, seed: int):
    """严格按照 em_runner.run_single_simulation 的数据与基函数构造步骤准备输入。"""
    cfg = ModelConfig(family=family, method="VEM", n_time=int(n_time), n_per_time=int(nt), seed=int(seed))
    data = generate_simulation_data(
        n_time=cfg.n_time, n_per_time=cfg.n_per_time, family=cfg.family,
        varHJ1=cfg.varHJ1, varHJ2=cfg.varHJ2,
        sigma_noise=cfg.sigma_noise, K10=cfg.K10, K20=cfg.K20, seed=cfg.seed,
    )
    data_dir = CODE_DIR / "data"
    V = np.load(data_dir / "point.npy")
    T_edges = np.load(data_dir / "edges.npy").astype(int)
    spatial_basis = construct_spatial_basis(
        V, T_edges, d=cfg.d, r=cfg.r, stations=data["stations"]
    )
    basis_pt = spatial_basis["basis"]
    P = spatial_basis["P"]
    basis = np.tile(basis_pt, (cfg.n_time, 1))
    t_vec = np.arange(1, cfg.n_time + 1, dtype=float)
    temporal_basis = construct_temporal_basis(
        t_vec, nbasis_fourier=cfg.nbasis_fourier, period=cfg.period
    )
    basismatrix = temporal_basis["basis"]
    Pt = temporal_basis["Pt"]
    return data, basis, basismatrix, P, Pt, cfg


def run_task(family: str, n_time: int, nt: int, seed: int, out_path: Path,
             criterion: str = "nll", fix_stage3: bool = True) -> dict:
    out_path = Path(out_path)
    started = utc_now()
    t_start = time.time()
    base = {
        "family": family, "method": "VEM", "T": int(n_time), "nt": int(nt), "seed": int(seed),
        "criterion": criterion, "fix_stage3": bool(fix_stage3), "K_fold": 5, "cv_seed": 1,
        "started_utc": started, "hostname": platform.node(), "pid": os.getpid(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""),
        "slurm_task_id": os.environ.get("SLURM_ARRAY_TASK_ID", ""),
        "python": sys.version.split()[0],
    }
    try:
        data, basis, basismatrix, P, Pt, cfg = build_cv_components(family, n_time, nt, seed)
        bridge = create_em_bridge(family, "VEM")
        grid = get_default_grid(family, "VEM")
        cv = CrossValidator(K_fold=5, family=family, criterion=criterion, fix_stage3=bool(fix_stage3))
        t_cv = time.time()
        best_penalty, cv_log = cv.grid_search(
            data["z"], basis, basismatrix, P, Pt, data["ni"],
            grid["grid_mus"], grid["grid_mut"], grid["grid_pc"],
            bridge.em_init, bridge.em_algorithm, seed=1,
        )
        wall_cv = time.time() - t_cv
        result = dict(base)
        result.update({
            "status": "ok",
            "selected_lambda": [float(v) for v in best_penalty],
            "selected_lambda_named": {
                "lambda_s": float(best_penalty[0]),
                "lambda_t": float(best_penalty[1]),
                "lambda_pc": float(best_penalty[2]),
            },
            "grid": {k: [float(x) for x in v] for k, v in grid.items()},
            "cv_log": cv_log,
            "wall_s": float(wall_cv),
            "total_wall_s": float(time.time() - t_start),
            "finished_utc": utc_now(),
            "n_time_points": int(cfg.n_time),
            "n_obs_total": int(len(data["z"])),
            "code_fingerprint": code_fingerprint(),
            "numpy_version": np.__version__,
        })
        atomic_write_json(out_path, result)
        return result
    except Exception as e:
        result = dict(base)
        result.update({
            "status": "error", "error": repr(e), "traceback": traceback.format_exc(),
            "wall_s": float(time.time() - t_start), "total_wall_s": float(time.time() - t_start),
            "finished_utc": utc_now(), "code_fingerprint": code_fingerprint(),
        })
        atomic_write_json(out_path, result)
        return result


def parse_args():
    ap = argparse.ArgumentParser(description="NLL-only 5-fold CV for one VEM simulation seed")
    ap.add_argument("--family", choices=["bernoulli", "poisson"], required=True)
    ap.add_argument("--T", "--n-time", dest="T", type=int, required=True)
    ap.add_argument("--nt", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--criterion", choices=["nll", "legacy"], default="nll")
    ap.add_argument("--no-fix-stage3", action="store_true", help="仅对照旧实现；正式 NLL 重跑不加此开关")
    return ap.parse_args()


def main():
    a = parse_args()
    print("[CONFIG] criterion=%s fix_stage3=%s K_fold=5 cv_seed=1 family=%s T=%d nt=%d seed=%d"
          % (a.criterion, not a.no_fix_stage3, a.family, a.T, a.nt, a.seed), flush=True)
    res = run_task(a.family, a.T, a.nt, a.seed, Path(a.out), a.criterion, not a.no_fix_stage3)
    if res.get("status") == "ok":
        print("[RESULT] lambda=(%s) wall_s=%.3f" % (
            ",".join("%g" % v for v in res["selected_lambda"]), res["total_wall_s"]), flush=True)
        print("[CV_LOG] " + json.dumps(_jsonable(res["cv_log"]), ensure_ascii=False), flush=True)
        return 0
    print("[ERROR] " + str(res.get("error")), flush=True)
    return 1


if __name__ == "__main__":
    sys.exit(main())
