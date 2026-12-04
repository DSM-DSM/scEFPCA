#!/usr/bin/env python
"""Main-text Figure 4 (`fig:CPUtime_binary2`) -> CPUtime_binary_500.pdf + CPUtime_poisson_500.pdf.

The T = 500 counterpart of Figure 3: CPU time of the two estimation methods against the
sample size per time point, Bernoulli panel and Poisson panel, log y axis with the VEM
circles / LEM squares of the source figure.

Usage
-----
    python figure4_cputime_T500.py
    python figure4_cputime_T500.py --fig-out DIR --tab-out DIR
    python figure4_cputime_T500.py --help

Data file: ``figure4_cputime_T500_data.csv`` with the header
``family,method,nt,mean_time_seconds`` -- one row per plotted point (2 families x
2 methods x 5 sample sizes = 20 rows), same aggregation as Figure 3 but at T = 500.
"""
import argparse

import _common
from _common import plt

T = 500
PANELS = [('bernoulli', 'CPUtime_binary_500.pdf'),
          ('poisson', 'CPUtime_poisson_500.pdf')]


def main(argv=None):
    ap = argparse.ArgumentParser(
        description='Draw main-text Figure 4: the T=500 CPU-time panels '
                    '(Bernoulli and Poisson) and their data file')
    _common.add_output_args(ap)
    args = ap.parse_args(argv)
    fig_out, tab_out = _common.resolve_out(args)

    rows = []
    for fam, fname in PANELS:
        print('=== %s (T=%d) ===' % (fam, T), flush=True)
        series = _common.cpu_series(fam, T)
        fig = _common.cpu_figure(fam, series)
        fig_path = fig_out / fname
        fig.savefig(fig_path, bbox_inches='tight')
        plt.close(fig)
        for meth in ('LEM', 'VEM'):
            xs, ys = series[meth]
            rows += [[fam, meth, nt, repr(float(v))] for nt, v in zip(xs, ys)]
        print('figure->', fig_path)

    csv_path = _common.data_path(tab_out, 'figure4_cputime_T500', 'csv')
    _common.write_csv(csv_path, ['family', 'method', 'nt', 'mean_time_seconds'], rows)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
