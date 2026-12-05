#!/usr/bin/env python
"""Supplementary Figure S2 (`fig:simu_PC`) -> PrincipalComponent_py.pdf: true/estimated FPC.

Bernoulli simulation, seed = 1, T = 200, nt = 600 per time point.  Two rows of two
panels: the true first/second FPC functions and their VEM estimates, on the 51 x 51
plotting grid with the centre square masked out.  All four panels share one turbo
colour map and a symmetric colour bar; the range is the maximum absolute 1%-99%
percentile of the four surfaces (`_common.sym_lim`).

Sign convention: an FPC loadings vector is defined up to sign, so each estimated
surface is flipped when its inner product with the true surface is negative
(`_common.align_fpc_sign`).  This affects the drawing and the data file only, not the
fitted object.  The plotting arrays come from the published cache
``results_data/plot_cache/plotarrays_bernoulli_T200_nt600_seed1.npz``.

Usage
-----
    python figureS2_simu_pc.py
    python figureS2_simu_pc.py --fig-out DIR --tab-out DIR
    python figureS2_simu_pc.py --help

Data file: ``figureS2_simu_pc_data.npz`` -- ``pc1_true`` / ``pc2_true`` /
``pc1_est`` / ``pc2_est`` (1976 each, raw cache values; the sign flip is applied
only when drawing) and ``grid_mask`` (51, 51).
"""
import argparse

import _common
from _common import (plt, np, NN, setup_mathtext, grid_points, fig_matrix,
                     draw_panel, save_pdf, load_plot_cache,
                     sym_lim, align_fpc_sign, add_shared_colorbar)


def lab_pc(prefix, k):
    """Panel title for a principal component: 'True 1st PC' -> 'True $1^{\\mathrm{st}}$ PC'."""
    ordn = '$1^{\\mathrm{st}}$' if k == 1 else '$2^{\\mathrm{nd}}$'
    return f'{prefix} {ordn} PC'


def main(argv=None):
    ap = argparse.ArgumentParser(
        description='Draw supplementary Figure S2 (PrincipalComponent_py.pdf): true and '
                    'estimated first/second PC of the Bernoulli simulation, plus its data file')
    _common.add_output_args(ap)
    args = ap.parse_args(argv)
    fig_out, tab_out = _common.resolve_out(args)
    setup_mathtext()

    ber = load_plot_cache('bernoulli')
    _xs, _ys, ind = grid_points()

    pc1_est = align_fpc_sign(ber['pc1_est'], ber['pc1_true'])
    pc2_est = align_fpc_sign(ber['pc2_est'], ber['pc2_true'])
    flipped = [not np.array_equal(pc1_est, ber['pc1_est']),
               not np.array_equal(pc2_est, ber['pc2_est'])]
    print('sign flip applied to estimated FPC1/FPC2:', flipped)
    maps = [fig_matrix(a, ind) for a in
            (ber['pc1_true'], ber['pc2_true'], pc1_est, pc2_est)]
    zlim = sym_lim(maps)
    print('colour range [%.4f, %.4f]' % zlim)

    f, axes = plt.subplots(2, 2, figsize=(7, 6.5))
    im = None
    for ax, a, tt in zip(axes.ravel(), maps,
                         [lab_pc('True', 1), lab_pc('True', 2),
                          lab_pc('Estimated', 1), lab_pc('Estimated', 2)]):
        im = draw_panel(ax, a, tt, zlim)
    f.subplots_adjust(left=0.04, right=0.80, top=0.94, bottom=0.04, wspace=0.15, hspace=0.25)
    add_shared_colorbar(f, im, rect=(0.83, 0.15, 0.025, 0.65))
    fig_path = fig_out / 'PrincipalComponent_py.pdf'
    save_pdf(f, fig_path)
    print('figure->', fig_path)

    # the data file keeps the raw cache values (the sign flip is a plotting convention)
    npz_path = _common.data_path(tab_out, 'figureS2_simu_pc', 'npz')
    _common.write_npz(npz_path,
                      pc1_true=ber['pc1_true'], pc2_true=ber['pc2_true'],
                      pc1_est=ber['pc1_est'], pc2_est=ber['pc2_est'],
                      grid_mask=ind.reshape(NN, NN).astype(np.uint8))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
