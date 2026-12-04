#!/usr/bin/env python
"""
sEFPC simulation study - main entry point
=========================================
Single entry point for the four simulation settings
Bernoulli/Poisson x LEM/VEM.

Usage:
    python main_simu.py --family bernoulli --method VEM --nt 600 --n-cores 4
    python main_simu.py --family poisson --method LEM --nt 300 --n-simu 50

Paper Section 5: Simulation Studies
"""

# Suppress numpy/OpenBLAS internal threading so it cannot fight joblib's
# process-level parallelism
import os as _os
_os.environ.setdefault("OMP_NUM_THREADS", "1")
_os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
_os.environ.setdefault("MKL_NUM_THREADS", "1")
_os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import time

import numpy as np
import sys
import os
import tempfile
import shutil
from contextlib import contextmanager

import joblib
from joblib import Parallel, delayed
import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from paths import RUN_ROOT  # central path registry: default results root = results_data/simulation_run
from estimation.model_config import ModelConfig
from estimation.em_runner import run_single_simulation, write_summary_log
from results.result_manager import ResultManager


@contextmanager
def tqdm_joblib(tqdm_object):
    """Context manager to patch joblib to report into tqdm progress bar given as argument"""

    class TqdmBatchCompletionCallback(joblib.parallel.BatchCompletionCallBack):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)

        def __call__(self, *args, **kwargs):
            tqdm_object.update(n=self.batch_size)
            return super().__call__(*args, **kwargs)

    old_batch_callback = joblib.parallel.BatchCompletionCallBack
    joblib.parallel.BatchCompletionCallBack = TqdmBatchCompletionCallback
    try:
        yield tqdm_object
    finally:
        joblib.parallel.BatchCompletionCallBack = old_batch_callback
        tqdm_object.close()


def parse_args():
    """Parse the command-line arguments"""
    parser = argparse.ArgumentParser(
        description="sEFPC simulation study (Exponential-Family FPCA with Serial Correlation)"
    )
    parser.add_argument("--family", type=str, default="bernoulli",
                        choices=["bernoulli", "poisson"],
                        help="exponential family (default: bernoulli)")
    parser.add_argument("--method", type=str, default="VEM",
                        choices=["VEM", "LEM"],
                        help="estimation method (default: VEM)")
    parser.add_argument("--n-time", type=int, default=15,
                        help="number of time points T (default: 15; the paper design uses 200/500)")
    parser.add_argument("--nt", type=int, default=200,
                        help="number of spatial observations per time point (default: 200; "
                             "0 runs the full nt = 300/400/500/600 grid)")
    parser.add_argument("--n-simu", type=int, default=100,
                        help="number of simulation replicates (default: 100)")
    parser.add_argument("--n-cores", type=int, default=1,
                        help="number of parallel cores (default: 1)")
    parser.add_argument("--seed-start", type=int, default=1,
                        help="first random seed (default: 1)")
    parser.add_argument("--max-iter", type=int, default=100,
                        help="EM maximum number of iterations (default: 100)")
    parser.add_argument("--skip-cv", action="store_true",
                        help="skip cross-validation (use the preset penalty values)")
    parser.add_argument("--lambmus", type=float, default=10.0,
                        help="spatial penalty parameter (used when --skip-cv is given)")
    parser.add_argument("--lambmut", type=float, default=0.1,
                        help="temporal penalty parameter (used when --skip-cv is given)")
    parser.add_argument("--lambpc", type=float, default=10.0,
                        help="FPC penalty parameter (used when --skip-cv is given)")
    parser.add_argument("--results-dir", type=str, default=str(RUN_ROOT),
                        help="results directory (default: paths.RUN_ROOT = code_dist/results_data/simulation_run)")
    parser.add_argument("--inherit-lambda-family", type=str, default=None,
                        choices=["bernoulli", "poisson"],
                        help="family whose VEM checkpoints supply the inherited LEM penalty "
                             "(seed by seed, same combination)")
    parser.add_argument("--inherit-lambda-method", type=str, default=None,
                        choices=["VEM", "LEM"],
                        help="method whose CV penalty is inherited (normally VEM; used with --skip-cv)")

    return parser.parse_args()


def run_simulation_batch(config: ModelConfig, nt: int, args):
    """Run one batch of simulations (many replicates for a single nt value)"""
    config.n_per_time = nt
    penalty = np.array([args.lambmus, args.lambmut, args.lambpc])

    # LEM penalty inheritance: read the CV penalty of the same (family/method)
    # combination's VEM checkpoint seed by seed. Enabled only when both flags are
    # given (the driver script's Pass 2 uses --skip-cv together with inherit-lambda-*).
    inherit_lambda = None
    if args.inherit_lambda_family and args.inherit_lambda_method:
        inherit_lambda = {
            'family': args.inherit_lambda_family,
            'method': args.inherit_lambda_method,
            'results_dir': args.results_dir,
        }

    result_mgr = ResultManager(
        base_dir=args.results_dir,
        family=config.family,
        method=config.method,
        n_time=config.n_time,
        n_per_time=nt
    )

    # log directory: next to the checkpoints
    log_dir = result_mgr.get_log_dir()

    completed_seeds = result_mgr.get_completed_seeds()
    print(f"  Completed seeds: {len(completed_seeds)}, required: {args.n_simu}")

    seeds_to_run = [
        s for s in range(args.seed_start, args.seed_start + args.n_simu)
        if s not in completed_seeds
    ]

    # Monitored re-run: run only the given seeds (comma separated), used for the
    # certified re-run of diverging seeds
    _only = os.environ.get('SEFPC_ONLY_SEEDS', '')
    if _only:
        _keep = {int(x) for x in _only.split(',') if x.strip()}
        seeds_to_run = [s for s in seeds_to_run if s in _keep]
        print(f"  [monitor] pending after the SEFPC_ONLY_SEEDS filter: {len(seeds_to_run)}")

    if not seeds_to_run:
        print("  All seeds are already complete!")
        return

    if inherit_lambda is not None:
        print(f"  LEM penalty inheritance: reading the CV penalty of the "
              f"{inherit_lambda['family']}_{inherit_lambda['method']} checkpoints seed by seed")

    print(f"  Seeds to run: {len(seeds_to_run)}")

    if args.n_cores > 1:
        def run_one(seed):
            cfg = ModelConfig(
                family=config.family, method=config.method,
                n_time=config.n_time, n_per_time=nt,
                seed=seed, max_iter_em=args.max_iter,
            )
            result = run_single_simulation(cfg, skip_cv=args.skip_cv, penalty=penalty,
                                           log_dir=log_dir, inherit_lambda=inherit_lambda)
            # Save immediately: persist each seed as soon as it is written, so a crash
            # in the middle of a batch does not lose finished results
            result_mgr.save_checkpoint(result['seed'], result)
            # Return None: the return value of Parallel(...) is discarded anyway, but
            # joblib pickles every task's return value back to the parent process and
            # keeps all of them in memory until Parallel returns. ``result`` carries the
            # full estimated_params (Vhat/Sigmahat and so on, gigabytes); with
            # T500_nt600 the parent process accumulated 100+ GB over 100 seeds, which is
            # what caused the OOM kills.
            return None

        temp_folder = tempfile.mkdtemp(prefix='sEFPC_', dir=None)
        tasks = (delayed(run_one)(seed) for seed in seeds_to_run)
        try:
            with joblib.parallel_backend('loky'):
                with tqdm_joblib(
                        tqdm.tqdm(total=len(seeds_to_run), desc=f"{config.family}-{config.method} nt={nt}")
                ):
                    Parallel(n_jobs=args.n_cores, temp_folder=temp_folder)(tasks)
        finally:
            shutil.rmtree(temp_folder, ignore_errors=True)

    else:
        for seed in tqdm.tqdm(seeds_to_run, desc=f"{config.family}-{config.method} nt={nt}"):
            cfg = ModelConfig(
                family=config.family, method=config.method,
                n_time=config.n_time, n_per_time=nt,
                seed=seed, max_iter_em=args.max_iter,
            )
            result = run_single_simulation(cfg, skip_cv=args.skip_cv, penalty=penalty,
                                           log_dir=log_dir, inherit_lambda=inherit_lambda)
            result_mgr.save_checkpoint(result['seed'], result)

    # Aggregate the results
    summary = result_mgr.aggregate_results()
    robust = result_mgr.robust_stats()
    result_mgr.save_summary(summary, robust=robust)

    # Write the log summary
    all_checkpoints = result_mgr._scan_checkpoints()
    write_summary_log(log_dir, all_checkpoints)

    # Print summary statistics (including robust statistics: mean after dropping
    # 5 x MAD outliers, plus the outlying seeds)
    print(f"\n  === Summary statistics (nt={nt}) ===")
    for key in ['angle_rho', 'TMIAE_mean', 'TMIAE_individual']:
        if key in summary:
            vals = summary[key]
            r = robust.get(key, {})
            line = (f"  {key}: mean={np.mean(vals):.4f}, std={np.std(vals):.4f}, "
                    f"median={r.get('median', float('nan')):.4f}")
            rb = r.get('robust_mean', float('nan'))
            if rb == rb:  # not NaN
                line += f", robust_mean={rb:.4f}"
            n_out = r.get('n_outlier', 0)
            if n_out > 0:
                line += f" | outliers {n_out} seeds: {','.join(map(str, r.get('outliers', [])))[:80]}"
            print(line)


def main():
    args = parse_args()

    results_abs = os.path.abspath(args.results_dir)
    print("=" * 60)
    print("sEFPC simulation study")
    print(f"  family: {args.family}, method: {args.method}")
    print(f"  T={args.n_time}, replicates={args.n_simu}, cores={args.n_cores}")
    print(f"  results directory: {results_abs}/checkpoints/")
    print(f"  log directory: {results_abs}/logs/")
    print("=" * 60)

    # Base configuration
    base_config = ModelConfig(
        family=args.family,
        method=args.method,
        n_time=args.n_time,
        max_iter_em=args.max_iter,
    )

    # Loop over the nt values (the default grid is nt = 300, 400, 500, 600)
    nt_values = [args.nt] if args.nt != 0 else [300, 400, 500, 600]

    for nt in nt_values:
        print(f"\n--- nt = {nt} ---")
        run_simulation_batch(base_config, nt, args)

    print("\n" + "=" * 60)
    print("Simulation finished!")
    print("=" * 60)


if __name__ == "__main__":
    main()
