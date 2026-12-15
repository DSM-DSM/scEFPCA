#!/usr/bin/env python
"""Supplementary Figure S7 -> scree.pdf: the empirical variance shares of the FPC scores.

In the sea-ice application the number J of FPC functions is chosen from the scree plot
of the empirical variances of the FPC scores of the fit with Jmax = 4 and pmax = 4 at
the penalty selected for that combination.  VEM does not return the FPCs in decreasing
order of variance, so the shipped table stores them sorted and the plot draws them in
that stored order.

Data file: results_data/seaice/cv/cv_scree_p4.csv (one row per fitted J: the marginal
variances Var(alpha_j), their shares and the cumulative shares; generated from the
archived fit.npz files, which are not shipped with the package).

Usage
-----
    python figureS7_scree.py
    python figureS7_scree.py --fig-out DIR
    python figureS7_scree.py --help
"""
import argparse
import csv

import _common
from _common import plt, np, setup_mathtext, save_pdf


def load_scree():
    """Read the shipped p = 4 scree table; return {J: (shares, cumulative)}."""
    path = _common.SEAICE_RESULT / 'cv' / 'cv_scree_p4.csv'
    out = {}
    with open(path, newline='', encoding='utf-8') as fh:
        for row in csv.DictReader(fh):
            J = int(row['J'])
            shares = [float(row['alpha_share%d_pct' % j]) for j in range(1, J + 1)]
            cum = [float(row['alpha_cum%d_pct' % j]) for j in range(1, J + 1)]
            out[J] = (shares, cum)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(
        description='Draw supplementary Figure S7 (scree.pdf): the empirical variance '
                    'shares of the FPC scores from the fit with Jmax = 4 and pmax = 4')
    _common.add_output_args(ap)
    args = ap.parse_args(argv)
    fig_out, _tab_out = _common.resolve_out(args)
    setup_mathtext()

    scree = load_scree()
    J_fit = 4
    shares, cum = scree[J_fit]
    f, ax = plt.subplots(figsize=(5.6, 4.0))
    ax.axhline(0, color='0.6', lw=0.6)
    x = np.arange(1, J_fit + 1)
    ax.plot(x, shares, marker='o', ms=4.5, lw=1.4)
    for xi, yi in zip(x, shares):
        ax.annotate('%.2f' % yi, (xi, yi), textcoords='offset points',
                    xytext=(0, 6), ha='center', fontsize=8.5,
                    bbox=dict(boxstyle='round,pad=0.15', facecolor='white',
                              edgecolor='none', alpha=0.85))
    ax.set_xlabel('FPC index', fontsize=10)
    ax.set_ylabel('Variance share (%)', fontsize=10)
    ax.set_xticks(range(1, J_fit + 1))
    ax.set_xlim(0.8, J_fit + 0.2)
    ax.set_ylim(0, 100)
    ax.grid(alpha=0.25, lw=0.5)
    fig_path = fig_out / 'scree.pdf'
    save_pdf(f, fig_path)
    print('figure->', fig_path)
    print('  Jmax=%d shares=%s cum=%s' % (J_fit,
          ['%.2f' % s for s in shares], ['%.2f' % c for c in cum]))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
