#!/usr/bin/env python
"""Supplementary Figure S4 (`fig:poisson_mean`) -> Poisson_mean_py.pdf: Poisson true/estimated mean.

Poisson simulation, seed = 1, T = 200, nt = 600.  Two rows of four panels (t = 50, 100,
150, 200): the true mean function and its VEM estimate, on the 51 x 51 plotting grid with
the centre square masked out, zlim (-2, 6).  The plotting arrays come from the published
cache ``results_data/plot_cache/plotarrays_poisson_T200_nt600_seed1.npz``.

Usage
-----
    python figureS4_poisson_mean.py
    python figureS4_poisson_mean.py --fig-out DIR --tab-out DIR
    python figureS4_poisson_mean.py --help

Data file: ``figureS4_poisson_mean_data.npz`` -- ``times`` (4,), ``mean_true`` (4, 1976),
``mean_est`` (4, 1976) for exactly the eight panels drawn, and ``grid_mask`` (51, 51).
"""
import argparse

import _common
from _common import (plt, np, IND_PRESENT, NN, setup_mathtext, grid_points,
                     fig_matrix, nnp_len, draw_panel, save_pdf, load_plot_cache)


def lab_snapshot(prefix, t):
    """Panel title for a snapshot: 'True mean at t=50' -> 'True mean at $t=50$'."""
    return f'{prefix} at $t={t}$'


def main(argv=None):
    ap = argparse.ArgumentParser(
        description='Draw supplementary Figure S4 (Poisson_mean_py.pdf): true and estimated '
                    'mean of the Poisson simulation at t = 50/100/150/200, plus its data file')
    _common.add_output_args(ap)
    args = ap.parse_args(argv)
    fig_out, tab_out = _common.resolve_out(args)
    setup_mathtext()

    poi = load_plot_cache('poisson')
    _xs, _ys, ind = grid_points()
    nnp = nnp_len(ind)

    f, axes = plt.subplots(2, 4, figsize=(13, 6.5))
    for k, t in enumerate(IND_PRESENT):
        sl = slice((t - 1) * nnp, t * nnp)
        draw_panel(axes[0, k], fig_matrix(poi['mean_true'][sl], ind),
                   lab_snapshot('True mean', t), (-2, 6))
    for k, t in enumerate(IND_PRESENT):
        sl = slice((t - 1) * nnp, t * nnp)
        draw_panel(axes[1, k], fig_matrix(poi['mean_est'][sl], ind),
                   lab_snapshot('Estimated mean', t), (-2, 6))
    f.tight_layout()
    fig_path = fig_out / 'Poisson_mean_py.pdf'
    save_pdf(f, fig_path)
    print('figure->', fig_path)

    sl = [slice((t - 1) * nnp, t * nnp) for t in IND_PRESENT]
    npz_path = _common.data_path(tab_out, 'figureS4_poisson_mean', 'npz')
    _common.write_npz(npz_path,
                      times=np.array(IND_PRESENT, dtype=int),
                      mean_true=np.stack([poi['mean_true'][s] for s in sl]),
                      mean_est=np.stack([poi['mean_est'][s] for s in sl]),
                      grid_mask=ind.reshape(NN, NN).astype(np.uint8))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
