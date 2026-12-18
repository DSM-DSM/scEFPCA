#!/usr/bin/env python
"""
run_cv_slice.py -- tile-at-a-time (resumable) driver for the v6 sea-ice CV
==========================================================================

The leave-location-out CV of the Arctic sea-ice analysis fits the model once per
(penalty combination, fold) pair: 27 penalty combinations x 5 folds = 135 fits.  A
single process running the whole grid is one long serial job; this driver splits the
same work into 135 independent tiles so a cluster job can take any slice of them.

Tile id
-------
    task_id = penalty_index * K_FOLD + (fold_id - 1)        penalty_index 0..26,
                                                            fold_id 1..5

`penalty_index` follows the order returned by `LeaveLocationOutCV.grid_points(...)`,
i.e. the column-major expansion of the three grids with the first column (lambda_mu)
varying fastest: task 0 = (1, 0.1, 1) fold 1, task 130 = (10000, 10, 10000) fold 1,
task 134 = (10000, 10, 10000) fold 5.

Usage
-----
    python code/eval/run_cv_slice.py --list
    python code/eval/run_cv_slice.py --tasks 0-14 --workers 16 --out-dir DIR
    python code/eval/run_cv_slice.py --tasks 0,5,7 --workers 4 --out-dir DIR
    python code/eval/run_cv_slice.py --tasks 0 --max-iter 2 --out-dir DIR   # smoke
    python code/eval/run_cv_slice.py --summarize --out-dir DIR              # summary only
    python code/eval/run_cv_slice.py --tasks 0-134 --workers 16 --J 3 --p 1 --out-dir DIR
                                                            # one point of the (J, p) grid:
                                                            # J and p are recorded in the csv
                                                            # (last two columns) and in the
                                                            # provenance record

Design notes
------------
* Everything on the numerical side is reused from main_real_data.py (`load_data`,
  `extract_fixed_stations`, `build_temporal`, `init_chain`) and from
  models/cross_validation.py (`LeaveLocationOutCV.fold_indices`, `.run_fold`), so one
  tile is exactly the fold that `main_real_data.py --cv` would produce for the same
  (penalty, fold) pair.  Nothing in those modules is modified or re-implemented here.
* One tile = one `cv.run_fold(...)` call, not `cv.run_penalty(...)`: that is what makes
  the 135-tile granularity match the CV.
* Resume: every finished tile appends one row to `cv_results_slice.csv` and the file is
  flushed (and fsynced) immediately.  On start-up the existing csv is read and every
  task id already present is skipped with `skip task N (already done)`.  A killed job
  therefore loses at most the tiles that were in flight.
* Provenance guard: the first run writes `cv_results_slice.meta.json` (cube md5, cell
  count, T, folds, seed, max_iter, tol, grid, md5 of the reused modules).  A later run
  that would *skip* rows produced under different settings aborts with exit code 2
  instead of silently mixing incomparable rows; `--allow-provenance-mismatch` proceeds
  but then leaves the existing record untouched (it describes the rows on disk).
* Threads: OMP_NUM_THREADS (and the other BLAS thread variables) are pinned to 1 at
  import time, *before* numpy is imported, in the parent and in every worker process.
  Each worker of `--workers N` therefore occupies one core, which is what the
  16-cores-per-job SLURM layout assumes.  One tile is a single-threaded BLAS workload;
  without the pin a tile would take two cores.
* Workers use the `spawn` start method on every platform (also on Linux): the child
  re-imports this module, so the thread pin in the module body really runs before numpy
  is loaded in that process.  Each worker loads the cube and builds the bases once per
  process, in the pool initialiser, so the per-tile timing is the fit only.

Outputs (in --out-dir)
----------------------
    cv_results_slice.csv    one row per finished tile, appended, flushed
    cv_summary_slice.csv    per-penalty aggregate over the tiles present
                            (misclass_rate and held-out log_loss, with rank and folds_done)
    cv_results_slice.meta.json   provenance of the csv

The selection criterion is the held-out Bernoulli negative log-likelihood (log-loss),
sum(fold n_logloss) / (n_cells * T); the misclassification rate is recorded alongside
(column n_misclass).  At every narrated (J,p) point both criteria select the same penalty.

ASCII only, UTF-8 without BOM, LF.
"""

import os
import sys

# --------------------------------------------------------------------------------------
# 1. Pin the BLAS/OpenMP thread counts BEFORE any numeric import (numpy, scipy).  This
#    runs in the parent and, because spawn re-imports this module, in every worker too.
# --------------------------------------------------------------------------------------
_THREAD_VARS = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS')
for _v in _THREAD_VARS:
    os.environ[_v] = '1'

# keep the package tree free of __pycache__ (the imported modules must stay untouched)
sys.dont_write_bytecode = True

import argparse
import csv
import gc
import hashlib
import json
import multiprocessing as mp
import platform
import socket
import time
import traceback
from datetime import datetime, timezone

EVAL_DIR = os.path.dirname(os.path.abspath(__file__))
CODE_DIR = os.path.dirname(EVAL_DIR)
for _d in (CODE_DIR, EVAL_DIR):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import numpy as np                                        # noqa: E402  (after the pin)


def _preparse_jp(argv):
    """--J / --p must be resolved BEFORE main_real_data is imported.

    main_real_data reads its module constants J and P_AR from SEFPC_J / SEFPC_P at import
    time, and every worker re-imports this module under spawn with the parent's sys.argv,
    so resolving the two flags here and exporting them applies the same (J, p) in the
    parent and in all workers.  argparse sees the same flags again in main() and the two
    readings are cross-checked there.
    """
    J = P = None
    i = 0
    while i < len(argv):
        tok = argv[i]
        if tok in ('--J', '--p') and i + 1 < len(argv):
            key, val = tok, argv[i + 1]
            i += 2
        elif tok.startswith('--J=') or tok.startswith('--p='):
            key, val = tok.split('=', 1)
            i += 1
        else:
            i += 1
            continue
        if key == '--J':
            J = int(val)
        else:
            P = int(val)
    return J, P


_J, _P = _preparse_jp(sys.argv[1:])
if _J is not None:
    os.environ['SEFPC_J'] = str(_J)
if _P is not None:
    os.environ['SEFPC_P'] = str(_P)

import main_real_data as mrd                              # noqa: E402
from models.cross_validation import LeaveLocationOutCV    # noqa: E402
from settings.seaice_params import GRID_MUS, GRID_MUT, GRID_PC, K_FOLD  # noqa: E402

# --------------------------------------------------------------------------------------
# 2. Constants
# --------------------------------------------------------------------------------------
FIELDS = ['task_id', 'lambmus', 'lambmut', 'lambpc', 'k_fold', 'n_train', 'n_test',
          'n_misclass', 'n_cell_months', 'iter', 'diverged', 'wall_s', 'cpu_s',
          'host', 'pid', 'utc', 'J', 'p', 'n_logloss']

RESULTS_NAME = 'cv_results_slice.csv'
SUMMARY_NAME = 'cv_summary_slice.csv'
META_NAME = 'cv_results_slice.meta.json'

# the v6 cube for the analysis window 2001-01..2026-10 (310 months, 20,210 cells);
# the 240-month v6 cube and the legacy v4 cube remain as explicit --data-file options
V6_CUBE_NAME = 'seaice_list.npz'
DEFAULT_OUT_DIR = os.path.join(CODE_DIR, '..', 'results_data', 'seaice', 'cv_slice')

# provenance keys compared when resuming
PROV_KEYS = ('data_md5', 'n_cells', 'T', 'folds', 'seed', 'max_iter', 'tol', 'grid',
             'J', 'p')


def die(msg, code=2):
    """Print a message to stderr and exit with a non-zero code."""
    print(msg, file=sys.stderr, flush=True)
    raise SystemExit(code)


def fmt_g(x):
    """Compact number formatting shared by the console output and the csv (1, 0.1, 10000)."""
    return '%g' % float(x)


def utcnow():
    return datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


# --------------------------------------------------------------------------------------
# 3. Thread pinning / process bookkeeping
# --------------------------------------------------------------------------------------
def pin_threads():
    """Re-assert the single-thread setting; called at the start of every worker."""
    for v in _THREAD_VARS:
        os.environ[v] = '1'
    try:
        pin = os.sched_getaffinity(0)
        return len(pin)
    except Exception:
        return os.cpu_count() or 1


# --------------------------------------------------------------------------------------
# 4. Tile table, task-id parsing, data resolution, provenance
# --------------------------------------------------------------------------------------
def build_tile_table(folds):
    """The 135-entry tile table; task_id = penalty_index * folds + (fold_id - 1)."""
    cv = LeaveLocationOutCV(K_fold=folds, seed=1)
    grid = cv.grid_points(GRID_MUS, GRID_MUT, GRID_PC)
    tiles = []
    for pi, pen in enumerate(grid):
        for k in range(1, folds + 1):
            tiles.append({
                'task_id': pi * folds + (k - 1),
                'penalty_index': pi,
                'lambmus': float(pen[0]),
                'lambmut': float(pen[1]),
                'lambpc': float(pen[2]),
                'k_fold': k,
            })
    return grid, tiles


def parse_task_spec(text, n_tasks):
    """'0-14' / '0,5,7' / '0-4,9' -> ordered list of unique task ids in [0, n_tasks)."""
    ids = []
    for raw in str(text).split(','):
        tok = raw.strip()
        if not tok:
            continue
        if '-' in tok:
            lo_txt, hi_txt = tok.split('-', 1)
            try:
                lo, hi = int(lo_txt), int(hi_txt)
            except ValueError:
                die('bad --tasks range %r' % tok)
            if hi < lo:
                die('bad --tasks range %r (end before start)' % tok)
            ids.extend(range(lo, hi + 1))
        else:
            try:
                ids.append(int(tok))
            except ValueError:
                die('bad --tasks value %r' % tok)
    ids = list(dict.fromkeys(ids))                       # dedupe, keep order
    bad = [i for i in ids if i < 0 or i >= n_tasks]
    if bad:
        die('--tasks: task id(s) %s outside 0..%d' % (bad[:5], n_tasks - 1))
    if not ids:
        die('--tasks: no task id given')
    return ids


def resolve_data_file(arg):
    """Default cube: the 310-month v6 cube that sits next to the package.

    The CV must run on the same cube as the final fit, i.e. the analysis window
    2001-01..2026-10 (310 months, 20,210 cells).  The cube actually used is always
    printed with its md5 and cell count.
    """
    if arg:
        path = os.path.abspath(arg)
        if not os.path.isfile(path):
            die('data file not found: %s' % path)
        return path
    v6 = os.path.join(mrd.DATA_DIR, V6_CUBE_NAME)
    if os.path.isfile(v6):
        return v6
    die('no data cube found in %s (expected %s)' % (mrd.DATA_DIR, V6_CUBE_NAME))


def md5_file(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, 'rb') as fh:
        for block in iter(lambda: fh.read(chunk), b''):
            h.update(block)
    return h.hexdigest()


def probe_cube(data_file, T):
    """(n_cells, shape) of the cube, using the package's own loaders; frees the cube after."""
    seaice, _V, _Tri = mrd.load_data(data_file)
    shape = list(seaice.shape)
    _stations, _z, ni, _rows_cols = mrd.extract_fixed_stations(seaice, T)
    n_cells = int(ni[0])
    del seaice, _z
    gc.collect()
    return n_cells, shape


def build_provenance(data_file, n_cells, shape, T, folds, seed, max_iter, tol, workers):
    return {
        'driver': 'run_cv_slice.py',
        'code_dir': CODE_DIR,
        'data_file': data_file,
        'data_md5': md5_file(data_file),
        'data_shape': shape,
        'n_cells': int(n_cells),
        'T': int(T),
        'folds': int(folds),
        'seed': int(seed),
        'max_iter': int(max_iter),
        'tol': float(tol),
        'grid': 'mus=%s;mut=%s;pc=%s' % (list(GRID_MUS), list(GRID_MUT), list(GRID_PC)),
        'task_count': int(len(GRID_MUS) * len(GRID_MUT) * len(GRID_PC) * folds),
        'J': int(mrd.J),
        'p': int(mrd.P_AR),
        'cv_init': {'K0': [0.5] * int(mrd.P_AR),
                    'hj0': [1.0] + [0.1] * (int(mrd.J) - 1)},
        'criterion': 'sum(fold n_misclass) / (n_cells * T)',
        'threads': 'OMP/OPENBLAS/MKL/NUMEXPR/VECLIB = 1 per worker',
        'workers_requested': int(workers),
        'python': sys.version.split()[0],
        'numpy': np.__version__,
        'platform': platform.platform(),
        'host': socket.gethostname(),
        'module_md5': {
            'main_real_data.py': md5_file(os.path.join(CODE_DIR, 'main_real_data.py')),
            'models/cross_validation.py': md5_file(os.path.join(CODE_DIR, 'models',
                                                                'cross_validation.py')),
        },
        'created_utc': utcnow(),
    }


def read_meta(path):
    try:
        with open(path, encoding='utf-8') as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def write_meta(path, payload):
    """Write the provenance record, tolerating concurrent writers.

    Several slice jobs may share one output directory and all try to record the
    same provenance at start-up.  The record is identical for all of them, so a
    lost race is harmless: whatever copy landed first already describes the run.
    """
    if os.path.exists(path):
        return
    tmp = '%s.tmp.%d' % (path, os.getpid())
    try:
        with open(tmp, 'w', encoding='utf-8', newline='\n') as fh:
            json.dump(payload, fh, indent=2, sort_keys=True)
            fh.write('\n')
        os.replace(tmp, path)
    except OSError:
        # another slice job finished the same write first
        try:
            if os.path.exists(tmp):
                os.unlink(tmp)
        except OSError:
            pass


def check_provenance(out_dir, prov, allow_mismatch, will_skip):
    """Abort if rows written under different settings would be skipped.

    Returns True when the existing rows were produced with other settings but the run goes
    ahead anyway; the caller must then keep the old provenance record instead of
    overwriting it with settings that do not describe the rows already on disk.
    """
    meta_path = os.path.join(out_dir, META_NAME)
    meta = read_meta(meta_path)
    if meta is None:
        if will_skip:
            print('[meta] WARNING: rows exist but %s is missing; cannot check provenance'
                  % META_NAME, file=sys.stderr, flush=True)
        return False
    diffs = [(k, meta.get(k), prov[k]) for k in PROV_KEYS if meta.get(k) != prov[k]]
    if not diffs:
        return False
    lines = ['[meta] provenance mismatch against %s:' % meta_path]
    for k, old, new in diffs:
        lines.append('  %-10s csv=%r  this run=%r' % (k, old, new))
    if not will_skip:
        print('\n'.join(lines), file=sys.stderr, flush=True)
        print('[meta] no task to skip, overwriting the provenance record', file=sys.stderr,
              flush=True)
        return False
    print('\n'.join(lines), file=sys.stderr, flush=True)
    if allow_mismatch:
        print('[meta] WARNING: proceeding anyway (--allow-provenance-mismatch or '
              '--summarize); the rows above may not be comparable with this run, and the '
              'existing provenance record is kept unchanged', file=sys.stderr, flush=True)
        return True
    lines.append('[meta] refusing to skip rows produced with different settings.')
    lines.append('[meta] use another --out-dir, or pass --allow-provenance-mismatch.')
    die('\n'.join(lines), code=2)


# --------------------------------------------------------------------------------------
# 5. CSV helpers (append + flush + fsync, optionally under an flock)
# --------------------------------------------------------------------------------------
def _flock_module():
    try:
        import fcntl
        return fcntl
    except ImportError:                                  # Windows: no fcntl, no lock
        return None


def append_row(path, row):
    """Append one row, writing the header first if the file is new/empty."""
    fcntl = _flock_module()
    lock = None
    if fcntl is not None:
        lock = open(path + '.lock', 'a+')
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
    try:
        fresh = (not os.path.exists(path)) or os.path.getsize(path) == 0
        with open(path, 'a', newline='', encoding='utf-8') as fh:
            writer = csv.DictWriter(fh, fieldnames=FIELDS, lineterminator='\n')
            if fresh:
                writer.writeheader()
            writer.writerow(row)
            fh.flush()
            os.fsync(fh.fileno())
    finally:
        if lock is not None:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
            lock.close()


def read_done(path):
    """{task_id: row} of the finished tiles; later rows win over earlier duplicates."""
    if not os.path.exists(path):
        return {}
    done = {}
    malformed = 0
    with open(path, newline='', encoding='utf-8', errors='replace') as fh:
        for row in csv.DictReader(fh):
            try:
                tid = int(row['task_id'])
                int(row['n_misclass'])
                int(row['n_cell_months'])
            except (KeyError, TypeError, ValueError):
                malformed += 1
                continue
            done[tid] = row
    if malformed:
        print('[resume] WARNING: ignored %d malformed row(s) in %s'
              % (malformed, path), file=sys.stderr, flush=True)
    return done


# --------------------------------------------------------------------------------------
# 6. Worker side (module level so that the spawn start method can import it)
# --------------------------------------------------------------------------------------
_CTX = {}


def _init_worker(cfg):
    """Load the cube and build the bases once per worker process."""
    global _CTX
    pin_threads()
    sys.dont_write_bytecode = True

    t0 = time.time()
    T = int(cfg['T'])
    seaice, V, Tri = mrd.load_data(cfg['data_file'])
    stations, z, ni, (_rows, _cols) = mrd.extract_fixed_stations(seaice, T)
    n_cells = int(ni[0])
    del seaice
    gc.collect()

    sp = mrd.construct_spatial_basis(V, Tri, d=mrd.D_ORDER, r=mrd.R_SMOOTH,
                                     stations=stations)
    B1 = sp['basis']
    B1 = B1 / np.sqrt(B1[:, 0] @ B1[:, 0])               # the sea ice script's normalisation
    Bt, Pt = mrd.build_temporal('analyze', T)            # same layout as the analyze mode
    bridge = mrd.create_em_bridge('bernoulli', 'VEM')

    def init_fn(z_tr, B1_tr, basis_tr, Bt_tr, ni_tr, P_tr, Pt_tr):
        """The project's initialisation chain, exactly as main_real_data.run_cv calls it."""
        nb_, nc_ = B1_tr.shape[1], Bt_tr.shape[1]
        return mrd.init_chain(bridge, z_tr, B1_tr, basis_tr, Bt_tr, ni_tr, P_tr, Pt_tr,
                              nb_, nc_, len(ni_tr), int(ni_tr[0]))

    # CV initial values follow the convention hardcoded in LeaveLocationOutCV:
    # K0 = 0.5 per AR lag and hj0 = (1.0, 0.1, ...), i.e. 1.0 for the first component and 0.1
    # for the others.  At J = p = 2 this is exactly the published (2, 2) CV ((0.5, 0.5) and
    # (1.0, 0.1)); for the other grid points the same pattern is extended, because the class
    # defaults are fixed to J = p = 2 and would otherwise crash the EM for J != 2 or p != 2.
    J_, p_ = int(mrd.J), int(mrd.P_AR)
    cv = LeaveLocationOutCV(K_fold=int(cfg['folds']), seed=int(cfg['seed']),
                            K0=tuple([0.5] * p_), hj0=tuple([1.0] + [0.1] * (J_ - 1)))
    folds = cv.fold_indices(n_cells)
    if len(folds) != int(cfg['folds']):
        raise RuntimeError('fold_indices returned %d folds, expected %d'
                           % (len(folds), cfg['folds']))

    _CTX = {
        'cfg': cfg,
        'cv': cv,
        'z': z,
        'B1': B1,
        'Bt': Bt,
        'Pt': Pt,
        'P': sp['P'],
        'folds': {k: (k, tr, te) for k, tr, te in folds},
        'init_fn': init_fn,
        'em_fn': bridge.em_algorithm,
        'n_cells': n_cells,
        'ready_s': time.time() - t0,
    }


_LOGLOSS_PLACEHOLDER = 'n/a'    # 旧版行（对数损失列之前的 (2, 2) CV）没有这一列


def _run_task(task_id):
    """Fit one tile and return its csv row (plus bookkeeping for the console)."""
    ctx = _CTX
    tile = ctx['cfg']['tiles'][task_id]
    fold_id, train_idx, test_idx = ctx['folds'][int(tile['k_fold'])]
    penalty = (tile['lambmus'], tile['lambmut'], tile['lambpc'])

    started = utcnow()
    try:
        fit = ctx['cv'].run_fold(ctx['z'], ctx['B1'], ctx['Bt'], ctx['P'], ctx['Pt'],
                                penalty, fold_id, train_idx, test_idx,
                                ctx['init_fn'], ctx['em_fn'],
                                max_iter=int(ctx['cfg']['max_iter']),
                                tol=float(ctx['cfg']['tol']))
    except Exception:
        return {'task_id': task_id, 'error': traceback.format_exc(),
                'tile': tile, 'started': started}

    row = {
        'task_id': int(task_id),
        'lambmus': fmt_g(tile['lambmus']),
        'lambmut': fmt_g(tile['lambmut']),
        'lambpc': fmt_g(tile['lambpc']),
        'k_fold': int(fit['k_fold']),
        'n_train': int(fit['n_train']),
        'n_test': int(fit['n_test']),
        'n_misclass': int(fit['n_misclass']),
        'n_cell_months': int(fit['n_cell_months']),
        'iter': int(fit['iter']),
        'diverged': int(bool(fit['diverged'])),
        'wall_s': '%.1f' % float(fit['wall']),
        'cpu_s': '%.1f' % float(fit['cpu']),
        'J': int(mrd.J),
        'p': int(mrd.P_AR),
        'n_logloss': ('%.3f' % float(fit['n_logloss'])) if 'n_logloss' in fit else _LOGLOSS_PLACEHOLDER,
        'host': socket.gethostname(),
        'pid': os.getpid(),
        'utc': utcnow(),
    }
    return {'task_id': task_id, 'row': row, 'tile': tile,
            'rss_mb': mrd.peak_rss_mb(), 'ready_s': ctx.get('ready_s', 0.0),
            'started': started}


# --------------------------------------------------------------------------------------
# 7. Summary
# --------------------------------------------------------------------------------------
def write_summary(out_dir, tiles, done, n_cells, T, folds):
    """Aggregate the completed tiles per penalty combination and write the summary csv.

    misclass_rate = sum(n_misclass) / (n_cells * T), where n_cells*T is
    the whole design (every cell is held out exactly once) -- for a partially completed
    grid point this is therefore a lower bound; `folds_done` says how complete it is.
    """
    denom = float(n_cells) * float(T)
    groups = {}
    for pi in range(len(tiles) // folds):
        pen = None
        for k in range(1, folds + 1):
            tid = pi * folds + (k - 1)
            if tid in done:
                row = done[tid]
                pen = (row['lambmus'], row['lambmut'], row['lambpc'])
                break
        if pen is None:
            continue
        rows_p = [done[pi * folds + (k - 1)] for k in range(1, folds + 1)
                  if (pi * folds + (k - 1)) in done]
        n_mis = sum(int(r['n_misclass']) for r in rows_p)
        n_cm = sum(int(r['n_cell_months']) for r in rows_p)
        # 对数损失只在全部折都有该列时才汇总（旧版 (2, 2) 行没有这一列 -> None）
        ll_vals = [r.get('n_logloss') for r in rows_p]
        has_ll = all(v not in (None, _LOGLOSS_PLACEHOLDER) for v in ll_vals)
        n_ll = sum(float(v) for v in ll_vals) if has_ll else None
        groups[pi] = {
            'penalty_index': pi,
            'lambmus': pen[0], 'lambmut': pen[1], 'lambpc': pen[2],
            'folds_done': len(rows_p),
            'k_fold_expected': folds,
            'n_misclass_total': n_mis,
            'n_logloss_total': n_ll,
            'n_cell_months': n_cm,
            'misclass_rate': (n_mis / denom) if denom else float('nan'),
            'logloss_rate': (n_ll / denom) if (has_ll and denom) else None,
            'complete': len(rows_p) == folds,
        }

    # held-out log-loss (NLL) is the reported selection criterion; misclass_rate is recorded alongside
    ordered = sorted(groups.values(), key=lambda g: (g['logloss_rate'] is None,
                                                        g['logloss_rate'] if g['logloss_rate'] is not None else float('inf'),
                                                        g['penalty_index']))
    path = os.path.join(out_dir, SUMMARY_NAME)
    tmp = path + '.tmp'
    with open(tmp, 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh, lineterminator='\n')
        w.writerow(['rank', 'lambmus', 'lambmut', 'lambpc', 'folds_done', 'k_fold_expected',
                    'n_misclass_total', 'n_cell_months', 'misclass_rate', 'n_logloss_total',
                    'logloss_rate'])
        for rank, g in enumerate(ordered, 1):
            w.writerow([rank, fmt_g(g['lambmus']), fmt_g(g['lambmut']), fmt_g(g['lambpc']),
                        g['folds_done'], g['k_fold_expected'], g['n_misclass_total'],
                        g['n_cell_months'], '%.8f' % g['misclass_rate'],
                        '' if g['n_logloss_total'] is None else '%.3f' % g['n_logloss_total'],
                        '' if g['logloss_rate'] is None else '%.8f' % g['logloss_rate']])
    os.replace(tmp, path)
    # NLL 主排名（held-out log-loss）；要求全部折都有 n_logloss 列
    by_ll = [g for g in groups.values() if g['complete'] and g['logloss_rate'] is not None]
    if by_ll:
        b = min(by_ll, key=lambda g: g['logloss_rate'])
        print('[cv] best penalty by held-out log-loss over %d complete group(s): '
              'lambdas=(%s, %s, %s) logloss_rate=%.8f (n_logloss=%s / %d cell-months)'
              % (len(by_ll), fmt_g(b['lambmus']), fmt_g(b['lambmut']), fmt_g(b['lambpc']),
                 b['logloss_rate'], '%.3f' % b['n_logloss_total'], b['n_cell_months']),
              flush=True)

    n_tasks_total = len(tiles)
    covered = sum(g['folds_done'] for g in groups.values())
    print('[cv] summary over %d of %d completed tasks, %d of %d penalty groups touched '
          '-> %s' % (covered, n_tasks_total, len(groups), len(tiles) // folds, path),
          flush=True)
    if not groups:
        print('[cv] no completed task yet, nothing to rank', flush=True)
        return None

    complete = [g for g in ordered if g['complete']]
    best = ordered[0]
    if complete:
        c = complete[0]
        print('[cv] best penalty over the %d complete group(s): lambdas=(%s, %s, %s) '
              'misclass_rate=%.8f (n_misclass=%d / %d cell-months)'
              % (len(complete), fmt_g(c['lambmus']), fmt_g(c['lambmut']),
                 fmt_g(c['lambpc']), c['misclass_rate'], c['n_misclass_total'],
                 c['n_cell_months']), flush=True)
    print('[cv] best of the ranking so far: lambdas=(%s, %s, %s) misclass_rate=%.8f '
          '(folds %d/%d%s)'
          % (fmt_g(best['lambmus']), fmt_g(best['lambmut']), fmt_g(best['lambpc']),
             best['misclass_rate'], best['folds_done'], best['k_fold_expected'],
             '' if best['complete'] else ', INCOMPLETE - not comparable'),
          flush=True)
    return ordered


# --------------------------------------------------------------------------------------
# 8. Main
# --------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(
        description='Tile-at-a-time (resumable) driver for the sea-ice leave-location-out '
                    'CV: 27 penalty combinations x K folds = 135 fits.',
        epilog='Tile numbering: task_id = penalty_index * K_FOLD + (fold_id - 1), so the '
               'tiles of one penalty combination are contiguous (tasks 0-4 = the first '
               'combination, tasks 130-134 = the last, (10000, 10, 10000)). A 15-task '
               'sbatch slice therefore covers exactly three whole penalty combinations.')
    ap.add_argument('--list', action='store_true',
                    help='print the task table (task_id,lambmus,lambmut,lambpc,fold) and exit')
    ap.add_argument('--tasks', type=str, default=None,
                    help="tasks to run: '0-14' (range) or '0,5,7' (list); default all")
    ap.add_argument('--workers', type=int, default=1,
                    help='process-pool size, one single-threaded core per worker (default 1)')
    ap.add_argument('--out-dir', type=str, default=None,
                    help='output directory (default results_data/seaice/cv_slice)')
    ap.add_argument('--data-file', type=str, default=None,
                    help='data cube (default code/data/seaice_list.npz, the 310-month v6 cube)')
    ap.add_argument('--max-iter', type=int, default=100, help='EM iterations (default 100)')
    ap.add_argument('--tol', type=float, default=0.005, help='EM tolerance (default 0.005)')
    ap.add_argument('--seed', type=int, default=1,
                    help='fold permutation seed (default 1, as LeaveLocationOutCV)')
    ap.add_argument('--folds', type=int, default=None,
                    help='number of CV folds (default settings.seaice_params.K_FOLD = 5)')
    ap.add_argument('--J', type=int, default=None,
                    help='number of FPCs (default main_real_data.J = 2); exported as SEFPC_J '
                         'before main_real_data is imported')
    ap.add_argument('--p', type=int, default=None,
                    help='AR order of the FPC scores (default main_real_data.P_AR = 2); exported '
                         'as SEFPC_P before main_real_data is imported')
    ap.add_argument('--summarize', action='store_true',
                    help='only (re)write cv_summary_slice.csv from the existing csv')
    ap.add_argument('--no-summary', action='store_true',
                    help='do not write cv_summary_slice.csv after the run')
    ap.add_argument('--allow-provenance-mismatch', action='store_true',
                    help='resume even if the existing rows were produced with other settings')
    a = ap.parse_args()

    # the flags were already applied before the import (see _preparse_jp); make sure the
    # two readings agree so a typo cannot run one grid point under another point's label
    if (a.J is not None and int(a.J) != int(mrd.J)) or (a.p is not None and int(a.p) != int(mrd.P_AR)):
        die('--J/--p (%s, %s) disagree with the imported model constants J=%d, P_AR=%d'
            % (a.J, a.p, mrd.J, mrd.P_AR))

    folds = int(a.folds) if a.folds else int(K_FOLD)
    if folds < 2:
        die('--folds must be at least 2')
    grid, tiles = build_tile_table(folds)
    n_tasks = len(tiles)

    if a.list:
        # exactly one line per tile on stdout, nothing else: the table is the output
        ids = parse_task_spec(a.tasks, n_tasks) if a.tasks else list(range(n_tasks))
        for tid in ids:
            t = tiles[tid]
            print('%d,%s,%s,%s,%d' % (t['task_id'], fmt_g(t['lambmus']),
                                      fmt_g(t['lambmut']), fmt_g(t['lambpc']),
                                      t['k_fold']), flush=True)
        return 0

    t_start = time.time()
    out_dir = os.path.abspath(a.out_dir or os.path.normpath(DEFAULT_OUT_DIR))
    os.makedirs(out_dir, exist_ok=True)
    results_path = os.path.join(out_dir, RESULTS_NAME)
    meta_path = os.path.join(out_dir, META_NAME)

    data_file = resolve_data_file(a.data_file)
    T = int(mrd.N_TOTAL)
    n_cells, shape = probe_cube(data_file, T)
    prov = build_provenance(data_file, n_cells, shape, T, folds, a.seed, a.max_iter, a.tol,
                            a.workers)

    print('=' * 78, flush=True)
    print('run_cv_slice: sea-ice leave-location-out CV, %d tiles (%d x %d)'
          % (n_tasks, len(grid), folds), flush=True)
    print('  cube      : %s' % data_file, flush=True)
    print('  cube md5  : %s  shape=%s  domain cells=%d  T=%d' %
          (prov['data_md5'], tuple(shape), n_cells, T), flush=True)
    print('  folds     : %d (seed %d, LeaveLocationOutCV perm)  held out per fold: %s'
          % (folds, a.seed, [len(t_) for _k, _tr, t_ in
                             LeaveLocationOutCV(K_fold=folds, seed=a.seed)
                             .fold_indices(n_cells)]), flush=True)
    print('  EM        : max_iter=%d tol=%g' % (a.max_iter, a.tol), flush=True)
    print('  model     : J=%d FPC(s), AR order p=%d' % (mrd.J, mrd.P_AR), flush=True)
    print('  criteria  : held-out Bernoulli negative log-likelihood (log-loss, primary) '
          '+ misclass_rate (recorded alongside)', flush=True)
    print('  threads   : OMP/OPENBLAS/MKL/NUMEXPR/VECLIB = 1 per worker', flush=True)
    print('  out-dir   : %s' % out_dir, flush=True)
    print('=' * 78, flush=True)

    done = read_done(results_path)
    todo = parse_task_spec(a.tasks, n_tasks) if a.tasks else list(range(n_tasks))
    will_skip = [t for t in todo if t in done]
    # a summary-only run reads whatever is on disk, so a settings mismatch is only a warning
    keep_old_prov = check_provenance(out_dir, prov,
                                     a.allow_provenance_mismatch or a.summarize,
                                     bool(will_skip))

    if a.summarize:
        write_summary(out_dir, tiles, done, n_cells, T, folds)
        print('[cv] --summarize only, no fit was run (%.1fs)'
              % (time.time() - t_start), flush=True)
        return 0

    skipped = 0
    for tid in todo:
        if tid in done:
            skipped += 1
            print('skip task %d (already done: n_misclass=%s, %s)'
                  % (tid, done[tid].get('n_misclass'), done[tid].get('utc')), flush=True)
    run_ids = [t for t in todo if t not in done]

    # provenance record: written/refreshed before the first fit of this run (and also on a
    # skip-only run, so the record always describes the rows that are on disk), keeping the
    # creation stamp of the first run so the csv's origin stays traceable
    old_meta = read_meta(meta_path) or {}
    if keep_old_prov and old_meta:
        # the rows on disk were produced with other settings: keep their record intact and
        # only refresh the bookkeeping fields
        old_meta['updated_utc'] = utcnow()
        old_meta['tasks_done'] = sorted(set(list(done.keys()) + run_ids))
        write_meta(meta_path, old_meta)
    else:
        prov['created_utc'] = old_meta.get('created_utc') or prov['created_utc']
        prov['updated_utc'] = utcnow()
        prov['tasks_done'] = sorted(set(list(done.keys()) + run_ids))
        write_meta(meta_path, prov)

    if not run_ids:
        print('[cv] nothing to run: all %d requested task(s) already present in %s'
              % (len(todo), results_path), flush=True)
        if not a.no_summary:
            write_summary(out_dir, tiles, done, n_cells, T, folds)
        return 0

    workers = max(1, min(int(a.workers), len(run_ids)))
    print('[cv] requested %d task(s): %d already done, %d to run with %d worker(s)'
          % (len(todo), skipped, len(run_ids), workers), flush=True)

    cfg = {
        'data_file': data_file,
        'T': T,
        'folds': folds,
        'seed': int(a.seed),
        'max_iter': int(a.max_iter),
        'tol': float(a.tol),
        'tiles': tiles,
    }

    started_utc = utcnow()
    failures = []
    finished = 0
    ctx = mp.get_context('spawn')                        # pin really precedes numpy, always
    pool = ctx.Pool(processes=workers, initializer=_init_worker, initargs=(cfg,))
    try:
        for tid in run_ids:
            t = tiles[tid]
            print('[start] task %d (%s, %s, %s) fold %d' %
                  (tid, fmt_g(t['lambmus']), fmt_g(t['lambmut']), fmt_g(t['lambpc']),
                   t['k_fold']), flush=True)
        results = pool.imap_unordered(_run_task, run_ids, chunksize=1)
        for res in results:
            finished += 1
            if 'error' in res:
                failures.append(res['task_id'])
                print('[FAIL] task %d: %s' % (res['task_id'], res['error']),
                      file=sys.stderr, flush=True)
                continue
            row = res['row']
            append_row(results_path, row)
            done[row['task_id']] = row
            print('[done] task %d (%s, %s, %s) fold %d n_train=%s n_test=%s '
                  'n_misclass=%s n_logloss=%s iter=%s diverged=%s wall=%ss cpu=%ss rss=%.0fMB '
                  '[%d/%d]'
                  % (row['task_id'], row['lambmus'], row['lambmut'], row['lambpc'],
                     row['k_fold'], row['n_train'], row['n_test'], row['n_misclass'],
                     row['n_logloss'], row['iter'], row['diverged'], row['wall_s'],
                     row['cpu_s'], res['rss_mb'], finished, len(run_ids)), flush=True)
    except KeyboardInterrupt:
        print('[cv] interrupted; terminating the pool (finished tiles are already on disk)',
              file=sys.stderr, flush=True)
        pool.terminate()
        pool.join()
        return 130
    pool.close()
    pool.join()

    prov['tasks_done'] = sorted(done.keys())
    prov['updated_utc'] = utcnow()
    write_meta(meta_path, prov)

    if not a.no_summary:
        write_summary(out_dir, tiles, done, n_cells, T, folds)

    total_cpu = sum(float(r['cpu_s']) for r in done.values())
    print('[cv] finished %d of %d requested task(s) in %.1fs wall; csv: %s (%d row(s), '
          '%.1f core-seconds on record)'
          % (len(run_ids) - len(failures), len(run_ids), time.time() - t_start,
             results_path, len(done), total_cpu), flush=True)
    print('[cv] run started %s, ended %s' % (started_utc, utcnow()), flush=True)
    if failures:
        print('[cv] FAILED task(s): %s (no rows written; rerun the same command to retry)'
              % failures, file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
