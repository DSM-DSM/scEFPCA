# -*- coding: utf-8 -*-
"""Ten-point local check that this repository runs and reproduces the manuscript.

Usage
-----
    python verify_local.py                        # checks through tables and figures
    python verify_local.py --paper ../paper       # also compare against main.tex
    python verify_local.py --full                 # redraw all 18 figures
    python verify_local.py --with-real-data       # also run one real-data fit (slow)

Exit code 0 means every check passed.
"""
import argparse
import csv
import glob
import hashlib
import io
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

results = []
PASS, FAIL = 'PASS', 'FAIL'


def check(name, ok, detail=''):
    results.append((name, ok))
    print(f'  [{PASS if ok else FAIL}] {name}' + (f'  {detail}' if detail else ''))
    return ok


def run(args, cwd=None, timeout=None):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
    return subprocess.run([sys.executable] + args, capture_output=True, text=True,
                          cwd=cwd, env=env, timeout=timeout)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', default=os.path.dirname(os.path.abspath(__file__)),
                    help='repository root (default: this script\'s directory)')
    ap.add_argument('--paper', default=None,
                    help='path to the manuscript directory holding main.tex')
    ap.add_argument('--full', action='store_true', help='redraw all 18 figures')
    ap.add_argument('--with-real-data', action='store_true',
                    help='also run one real-data fit (about 40 minutes)')
    a = ap.parse_args()

    root = os.path.abspath(a.root)
    code = os.path.join(root, 'code')
    if not os.path.isdir(code):
        print(f'cannot find {code}; pass --root pointing at the repository root')
        return 2
    print(f'repository: {root}')
    print()

    # 1 --- environment
    print('1) environment')
    print(f'   Python {sys.version.split()[0]}  ({sys.executable})')
    missing = []
    for mod in ['numpy', 'scipy', 'pandas', 'matplotlib', 'joblib', 'tqdm']:
        try:
            m = __import__(mod)
            print(f'   {mod:12s} {getattr(m, "__version__", "?")}')
        except ImportError:
            missing.append(mod)
    check('all six required packages importable', not missing,
          f'missing {missing}' if missing else '')

    # 2 --- syntax
    print()
    print('2) byte-compile every module')
    import py_compile
    pys = [p for p in glob.glob(os.path.join(code, '**', '*.py'), recursive=True)
           if '__pycache__' not in p]
    bad = []
    for p in pys:
        try:
            py_compile.compile(p, doraise=True)
        except Exception as e:
            bad.append((os.path.relpath(p, root), str(e)[:60]))
    check(f'all {len(pys)} .py files compile', not bad, bad[:3] if bad else '')

    # 3 --- unit tests
    print()
    print('3) built-in unit tests')
    r = run([os.path.join(code, 'tests', 'test_all_modules.py')], cwd=code)
    line = [l for l in r.stdout.splitlines() if 'passed' in l]
    check('tests/test_all_modules.py passes', r.returncode == 0 and '8 passed' in r.stdout,
          line[-1].strip() if line else (r.stdout + r.stderr).strip()[:120])

    # 4 --- shipped data integrity
    print()
    print('4) shipped data integrity')
    idx = os.path.join(root, 'results_data', 'simulation_slim', 'INDEX.csv')
    rows = list(csv.DictReader(io.open(idx, encoding='utf-8')))
    badhash, total_rows = [], 0
    for row in rows:
        p = os.path.join(root, 'results_data', 'simulation_slim',
                         row['path'].replace('/', os.sep))
        if not os.path.isfile(p):
            badhash.append((row['setting'], 'missing'))
            continue
        if hashlib.sha256(open(p, 'rb').read()).hexdigest() != row['sha256']:
            badhash.append((row['setting'], 'sha256'))
        with io.open(p, encoding='utf-8') as fh:
            total_rows += sum(1 for _ in fh) - 1
    check(f'{len(rows)} per-setting tables, {total_rows} rows, every SHA-256 matches',
          not badhash and len(rows) == 40 and total_rows == 4000, badhash[:3] if badhash else '')

    seaice = ['analyze/fit.npz', 'forecast/fit.npz', 'forecast/forecast.npz',
              'forecast/forecast_results.csv']
    miss = [f for f in seaice
            if not os.path.isfile(os.path.join(root, 'results_data', 'seaice',
                                               f.replace('/', os.sep)))]
    check('four sea-ice result files present', not miss, miss if miss else '')

    # the v6 fits must carry the 310-month window (analyze) and the 298-month training
    # set (forecast): 20,210 domain cells x T
    if not miss:
        import numpy as np
        ga = np.load(os.path.join(root, 'results_data', 'seaice', 'analyze', 'fit.npz'))['gammahat']
        gf = np.load(os.path.join(root, 'results_data', 'seaice', 'forecast', 'fit.npz'))['gammahat']
        ok_a = ga.size == 20210 * 310
        ok_f = gf.size == 20210 * 298
        check('sea-ice fits carry the v6 window (20,210 cells x 310 / x 298)',
              ok_a and ok_f, f'analyze {ga.size:,} forecast {gf.size:,}')
        import csv as _csv
        with open(os.path.join(root, 'results_data', 'seaice', 'forecast',
                               'forecast_results.csv'), encoding='utf-8') as fh:
            rows3 = list(_csv.DictReader(fh))
        check('forecast_results.csv covers 2025-11 .. 2026-10',
              len(rows3) == 12 and rows3[0]['month'] == '2025-11' and rows3[-1]['month'] == '2026-10',
              f"{len(rows3)} rows, {rows3[0]['month'] if rows3 else '-'}..{rows3[-1]['month'] if rows3 else '-'}")

    cache = sorted(glob.glob(os.path.join(root, 'results_data', 'plot_cache', '*.npz')))
    csz = sum(os.path.getsize(p) for p in cache)
    check('two plot-array files present', len(cache) == 2 and csz > 5_000_000,
          f'{len(cache)} file(s) / {csz:,} B')

    # 5 --- tables
    print()
    print('5) tables (reads the shipped tables, seconds)')
    tex = a.paper and os.path.isfile(os.path.join(a.paper, 'main.tex'))
    extra = ['--paper-tex', os.path.join(a.paper, 'main.tex')] if tex else []
    r1 = run([os.path.join(code, 'eval', 'table1_bernoulli.py')] + extra, cwd=code)
    r2 = run([os.path.join(code, 'eval', 'table2_poisson.py')] + extra, cwd=code)
    # table3_forecast.py cross-checks itself against forecast.npz (no manuscript
    # argument); Tables 1-2 take --paper-tex for the 240-number comparison.
    r3 = run([os.path.join(code, 'eval', 'table3_forecast.py')], cwd=code)
    m = re.search(r'max_absdiff=([0-9.eE+-]+)', r1.stdout or '')
    mx = float(m.group(1)) if m else None
    if tex:
        check('Tables 1-2: 240 numbers match the manuscript (tolerance 1e-4)',
              r1.returncode == 0 and r2.returncode == 0 and mx is not None and mx <= 1e-4,
              f'max_absdiff={mx:.6e}' if mx is not None else 'max_absdiff not reported')
    else:
        check('Tables 1-2 generated (no --paper given, manuscript comparison skipped)',
              r1.returncode == 0 and r2.returncode == 0)
    check('Table 3 generated', r3.returncode == 0)

    # 6 --- figures
    print()
    print('6) figures')
    quick = ['figure2_tri_sim.py', 'figureS1_simu_mean.py', 'figure3_cputime_T200.py']
    if a.full:
        quick = sorted(os.path.basename(p) for p in
                       glob.glob(os.path.join(code, 'visualization', 'figure*.py')))
    badfig = []
    for f in quick:
        r = run([os.path.join(code, 'visualization', f)], cwd=code)
        if r.returncode != 0:
            badfig.append((f, (r.stderr or r.stdout).strip().splitlines()[-1:]))
    check(f'{len(quick)} figure script(s) exit 0', not badfig, badfig[:2] if badfig else '')

    # 7 --- end-to-end smoke test
    print()
    print('7) end-to-end smoke test')
    tmp = tempfile.mkdtemp(prefix='smoke_sim_')
    t0 = time.time()
    r = run([os.path.join(code, 'main_simu.py'), '--family', 'bernoulli', '--method', 'VEM',
             '--n-time', '4', '--nt', '200', '--n-simu', '1', '--n-cores', '1',
             '--skip-cv', '--max-iter', '5', '--lambmus', '1', '--lambmut', '1',
             '--lambpc', '1', '--results-dir', tmp], cwd=code, timeout=900)
    dt = time.time() - t0
    ck = glob.glob(os.path.join(tmp, '**', '*.npz'), recursive=True)
    summ = glob.glob(os.path.join(tmp, 'summaries', '*.csv'))
    check(f'one synthetic data set runs end to end ({dt:.1f} s)',
          r.returncode == 0 and bool(ck),
          f'{len(ck)} checkpoint(s), {len(summ)} summary file(s)')
    if r.returncode != 0:
        for l in (r.stdout + r.stderr).strip().splitlines()[-8:]:
            print('   ' + l)
    shutil.rmtree(tmp, ignore_errors=True)

    # 8 --- optional real-data fit
    if a.with_real_data:
        print()
        print('8) real-data fit (slow; --max-iter 1 only proves the chain runs)')
        tmp = tempfile.mkdtemp(prefix='smoke_real_')
        t0 = time.time()
        r = run([os.path.join(code, 'main_real_data.py'), '--mode', 'analyze',
                 '--max-iter', '1', '--out-dir', tmp], cwd=code, timeout=7200)
        dt = time.time() - t0
        got = glob.glob(os.path.join(tmp, '*.npz'))
        check(f'real-data analyze runs ({dt:.1f} s)',
              r.returncode == 0 and bool(got), f'produced {[os.path.basename(g) for g in got]}')
        if r.returncode != 0:
            for l in (r.stdout + r.stderr).strip().splitlines()[-8:]:
                print('   ' + l)
        shutil.rmtree(tmp, ignore_errors=True)

    # --- summary
    print()
    print('=' * 62)
    fails = [n for n, ok in results if not ok]
    print(f'{len(results)} checks, {len(results)-len(fails)} passed, {len(fails)} failed')
    for n in fails:
        print('   failed: ' + n)
    for d in glob.glob(os.path.join(root, '**', '__pycache__'), recursive=True):
        shutil.rmtree(d, ignore_errors=True)
    return 0 if not fails else 1


if __name__ == '__main__':
    sys.exit(main())
