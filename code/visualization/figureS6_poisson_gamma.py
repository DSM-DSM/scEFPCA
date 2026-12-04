#!/usr/bin/env python
"""Supplementary Figure S6 (`fig:poisson_gamma`) -> Poisson_gamma_py.pdf: Poisson true/estimated gamma.

Poisson simulation, seed = 1, T = 200, nt = 600.  Two rows of four panels (t = 50, 100,
150, 200): the true linear predictor gamma_t and its VEM estimate, on the 51 x 51
plotting grid with the centre square masked out, zlim (-10, 10).  The plotting arrays
come from the published cache
``results_data/plot_cache/plotarrays_poisson_T200_nt600_seed1.npz``.

Usage
-----
    python figureS6_poisson_gamma.py
    python figureS6_poisson_gamma.py --fig-out DIR --tab-out DIR
    python figureS6_poisson_gamma.py --help

Data file: ``figureS6_poisson_gamma_data.npz`` -- ``times`` (4,), ``gamma_true``
(4, 1976), ``gamma_est`` (4, 1976) for exactly the eight panels drawn, and ``grid_mask``
(51, 51).
"""
import argparse

import _common
from _common import (plt, np, IND_PRESENT, NN, setup_mathtext, grid_points,
                     fig_matrix, nnp_len, draw_panel, save_pdf, load_plot_cache)


def lab_gamma(prefix, t):
    """Panel title for gamma: 'True gamma_t at t=50' -> 'True $\\gamma_t$ at $t=50$'."""
    return f'{prefix} $\\gamma_t$ at $t={t}$'


def main(argv=None):
    ap = argparse.ArgumentParser(
        description='Draw supplementary Figure S6 (Poisson_gamma_py.pdf): true and '
                    'estimated gamma_t of the Poisson simulation at t = 50/100/150/200, plus '
                    'its data file')
    _common.add_output_args(ap)
    args = ap.parse_args(argv)
    fig_out, tab_out = _common.resolve_out(args)
    setup_mathtext()

    poi = load_plot_cache('poisson')
    _xs, _ys, ind = grid_points()
    nnp = nnp_len(ind)

    f, axes = plt.subplots(2, 4, figsize=(13, 6.5))
    for row, key in enumerate(['gamma_true', 'gamma_est']):
        for k, t in enumerate(IND_PRESENT):
            sl = slice((t - 1) * nnp, t * nnp)
            label = lab_gamma('True' if key == 'gamma_true' else 'Estimated', t)
            draw_panel(axes[row, k], fig_matrix(poi[key][sl], ind), label, (-10, 10))
    f.tight_layout()
    fig_path = fig_out / 'Poisson_gamma_py.pdf'
    save_pdf(f, fig_path)
    print('figure->', fig_path)

    sl = [slice((t - 1) * nnp, t * nnp) for t in IND_PRESENT]
    npz_path = _common.data_path(tab_out, 'figureS6_poisson_gamma', 'npz')
    _common.write_npz(npz_path,
                      times=np.array(IND_PRESENT, dtype=int),
                      gamma_true=np.stack([poi['gamma_true'][s] for s in sl]),
                      gamma_est=np.stack([poi['gamma_est'][s] for s in sl]),
                      grid_mask=ind.reshape(NN, NN).astype(np.uint8))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
