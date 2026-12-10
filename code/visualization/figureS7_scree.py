#!/usr/bin/env python
"""Supplementary Figure S7 -> scree.pdf: the empirical variance shares of the FPC scores.

In the sea-ice application the number J of FPC functions is selected from the scree plot
of the empirical variances of the FPC scores.  The shares are computed from four
full-data fits at the largest candidate AR order (p = 4), each at the penalty selected
for that (J, p = 4) combination, so that the J axis is comparable across fits.  VEM does
not return the FPCs in decreasing order of variance, so the shipped table stores them
sorted and the plot draws them in that stored order.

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
                    'shares of the FPC scores for the fits with J = 2, 3, 4, 5 at p = 4')
    _common.add_output_args(ap)
    args = ap.parse_args(argv)
    fig_out, _tab_out = _common.resolve_out(args)
    setup_mathtext()

    scree = load_scree()
    f, ax = plt.subplots(figsize=(5.6, 4.0))
    ax.axhline(0, color='0.6', lw=0.6)
    for J in sorted(scree):
        shares, _cum = scree[J]
        ax.plot(np.arange(1, J + 1), shares, marker='o', ms=4.5, lw=1.4, label='$J$=%d' % J)
    ax.set_xlabel('FPC index', fontsize=10)
    ax.set_ylabel('Variance share (%)', fontsize=10)
    ax.set_xticks(range(1, 6))
    ax.set_xlim(0.8, 5.6)
    ax.set_ylim(0, 100)
    ax.grid(alpha=0.25, lw=0.5)
    ax.legend(frameon=False, fontsize=9, title='fitted $J$', title_fontsize=9)
    fig_path = fig_out / 'scree.pdf'
    save_pdf(f, fig_path)
    print('figure->', fig_path)
    for J in sorted(scree):
        shares, cum = scree[J]
        print('  J=%d shares=%s cum=%s' % (J,
              ['%.2f' % s for s in shares], ['%.2f' % c for c in cum]))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
