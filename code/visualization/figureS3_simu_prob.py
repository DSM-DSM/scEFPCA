#!/usr/bin/env python
"""Supplementary Figure S3 (`fig:simu_prob`) -> probability_py.pdf: simulated true/estimated probability.

Bernoulli simulation, seed = 1, T = 200, nt = 600.  Two rows of four panels (t = 50,
100, 150, 200): the true ice probability and its VEM estimate, on the 51 x 51 plotting
grid with the centre square masked out, zlim (0, 1).  The plotting arrays come from the
published cache ``results_data/plot_cache/plotarrays_bernoulli_T200_nt600_seed1.npz``.

Usage
-----
    python figureS3_simu_prob.py
    python figureS3_simu_prob.py --fig-out DIR --tab-out DIR
    python figureS3_simu_prob.py --help

Data file: ``figureS3_simu_prob_data.npz`` -- ``times`` (4,), ``prob_true`` (4, 1976),
``prob_est`` (4, 1976) for exactly the eight panels drawn, and ``grid_mask`` (51, 51).
"""
import argparse

import _common
from _common import (plt, np, IND_PRESENT, NN, setup_mathtext, grid_points,
                     fig_matrix, nnp_len, draw_panel, save_pdf, load_plot_cache)


def lab_snapshot(prefix, t):
    """Panel title for a snapshot: 'True probability at t=50' -> '... at $t=50$'."""
    return f'{prefix} at $t={t}$'


def main(argv=None):
    ap = argparse.ArgumentParser(
        description='Draw supplementary Figure S3 (probability_py.pdf): true and estimated '
                    'probability of the Bernoulli simulation at t = 50/100/150/200, plus its '
                    'data file')
    _common.add_output_args(ap)
    args = ap.parse_args(argv)
    fig_out, tab_out = _common.resolve_out(args)
    setup_mathtext()

    ber = load_plot_cache('bernoulli')
    _xs, _ys, ind = grid_points()
    nnp = nnp_len(ind)

    f, axes = plt.subplots(2, 4, figsize=(13, 6.5))
    for k, t in enumerate(IND_PRESENT):
        sl = slice((t - 1) * nnp, t * nnp)
        draw_panel(axes[0, k], fig_matrix(ber['prob_true'][sl], ind),
                   lab_snapshot('True probability', t), (0, 1))
    for k, t in enumerate(IND_PRESENT):
        sl = slice((t - 1) * nnp, t * nnp)
        draw_panel(axes[1, k], fig_matrix(ber['prob_est'][sl], ind),
                   lab_snapshot('Estimated probability', t), (0, 1))
    f.tight_layout()
    fig_path = fig_out / 'probability_py.pdf'
    save_pdf(f, fig_path)
    print('figure->', fig_path)

    sl = [slice((t - 1) * nnp, t * nnp) for t in IND_PRESENT]
    npz_path = _common.data_path(tab_out, 'figureS3_simu_prob', 'npz')
    _common.write_npz(npz_path,
                      times=np.array(IND_PRESENT, dtype=int),
                      prob_true=np.stack([ber['prob_true'][s] for s in sl]),
                      prob_est=np.stack([ber['prob_est'][s] for s in sl]),
                      grid_mask=ind.reshape(NN, NN).astype(np.uint8))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
