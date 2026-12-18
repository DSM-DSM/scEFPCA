#!/usr/bin/env python
"""Main-text Figure 3 (`fig:CPUtime_binary`) -> CPUtime_binary.pdf + CPUtime_poisson.pdf.

CPU time of the two estimation methods against the sample size per time point, at the
T = 200 design: the Bernoulli panel and the Poisson panel of the main text.  Both panels
use a log y axis with the VEM circles / LEM squares of the source figure.

Usage
-----
    python figure3_cputime_T200.py
    python figure3_cputime_T200.py --fig-out DIR --tab-out DIR
    python figure3_cputime_T200.py --help

Data file: ``figure3_cputime_T200_data.csv`` with the header
``family,method,nt,mean_time_seconds`` -- one row per plotted point (2 families x
2 methods x 5 sample sizes = 20 rows).  The values come from the final RUC NLL
rerun (``results_data/simulation_timing_ruc.csv``): for VEM, CV-only wall time
plus final-fit driver time, divided by 71 (70 CV fits + 1 final fit); for LEM,
final-fit driver time.  Non-diverged seeds only.
"""
import argparse

import _common
from _common import plt

T = 200
PANELS = [('bernoulli', 'CPUtime_binary.pdf'),
          ('poisson', 'CPUtime_poisson.pdf')]


def main(argv=None):
    ap = argparse.ArgumentParser(
        description='Draw main-text Figure 3: the T=200 CPU-time panels '
                    '(Bernoulli and Poisson) and their data file')
    _common.add_output_args(ap)
    args = ap.parse_args(argv)
    fig_out, tab_out = _common.resolve_out(args)

    rows, written = [], []
    for fam, fname in PANELS:
        print('=== %s (T=%d) ===' % (fam, T), flush=True)
        series = _common.cpu_series(fam, T)
        fig = _common.cpu_figure(fam, series)
        fig_path = fig_out / fname
        fig.savefig(fig_path, bbox_inches='tight')
        plt.close(fig)
        written.append(fig_path)
        for meth in ('LEM', 'VEM'):
            xs, ys = series[meth]
            rows += [[fam, meth, nt, repr(float(v))] for nt, v in zip(xs, ys)]
        print('figure->', fig_path)

    csv_path = _common.data_path(tab_out, 'figure3_cputime_T200', 'csv')
    _common.write_csv(csv_path, ['family', 'method', 'nt', 'mean_time_seconds'], rows)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
