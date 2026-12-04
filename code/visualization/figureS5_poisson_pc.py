#!/usr/bin/env python
"""Supplementary Figure S5 (`fig:poisson_PC`) -> Poisson_PrincipalComponent_py.pdf: Poisson true/estimated FPCs.

Poisson simulation, seed = 1, T = 200, nt = 600.  A 2 x 2 panel grid: true first and
second PC, then their VEM estimates, on the 51 x 51 plotting grid with the centre square
masked out, zlim (-2, 2).  The plotting arrays come from the published cache
``results_data/plot_cache/plotarrays_poisson_T200_nt600_seed1.npz``.

Usage
-----
    python figureS5_poisson_pc.py
    python figureS5_poisson_pc.py --fig-out DIR --tab-out DIR
    python figureS5_poisson_pc.py --help

Data file: ``figureS5_poisson_pc_data.npz`` -- ``pc1_true`` / ``pc2_true`` / ``pc1_est`` /
``pc2_est`` (1976,) for the four panels and ``grid_mask`` (51, 51).
"""
import argparse

import _common
from _common import (plt, np, NN, setup_mathtext, grid_points, fig_matrix,
                     draw_panel, save_pdf, load_plot_cache)


def lab_pc(prefix, k):
    """Panel title for a principal component: 'True 1st PC' -> 'True $1^{\\mathrm{st}}$ PC'."""
    ordn = '$1^{\\mathrm{st}}$' if k == 1 else '$2^{\\mathrm{nd}}$'
    return f'{prefix} {ordn} PC'


def main(argv=None):
    ap = argparse.ArgumentParser(
        description='Draw supplementary Figure S5 (Poisson_PrincipalComponent_py.pdf): true '
                    'and estimated first/second PC of the Poisson simulation, plus its data file')
    _common.add_output_args(ap)
    args = ap.parse_args(argv)
    fig_out, tab_out = _common.resolve_out(args)
    setup_mathtext()

    poi = load_plot_cache('poisson')
    _xs, _ys, ind = grid_points()

    f, axes = plt.subplots(2, 2, figsize=(7, 6.5))
    for ax, arr, tt in zip(axes.ravel(),
                           [poi['pc1_true'], poi['pc2_true'], poi['pc1_est'], poi['pc2_est']],
                           [lab_pc('True', 1), lab_pc('True', 2),
                            lab_pc('Estimated', 1), lab_pc('Estimated', 2)]):
        draw_panel(ax, fig_matrix(arr, ind), tt, (-2, 2))
    f.tight_layout()
    fig_path = fig_out / 'Poisson_PrincipalComponent_py.pdf'
    save_pdf(f, fig_path)
    print('figure->', fig_path)

    npz_path = _common.data_path(tab_out, 'figureS5_poisson_pc', 'npz')
    _common.write_npz(npz_path,
                      pc1_true=poi['pc1_true'], pc2_true=poi['pc2_true'],
                      pc1_est=poi['pc1_est'], pc2_est=poi['pc2_est'],
                      grid_mask=ind.reshape(NN, NN).astype(np.uint8))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
