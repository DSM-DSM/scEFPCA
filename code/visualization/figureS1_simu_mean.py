#!/usr/bin/env python
"""Supplementary Figure S1 (`fig:simu_mean`) -> mean_py.pdf: simulated true/estimated mean.

Bernoulli simulation, seed = 1, T = 200, nt = 600 per time point.  Two rows of four
panels (t = 50, 100, 150, 200): the true mean function and its VEM estimate, on the
51 x 51 plotting grid of [0.001, 1.999]^2 with the centre square [0.5, 1.5]^2 masked
out.  All eight panels share one turbo colour map and one colour bar to the right of
the grid; the colour range is the union of the per-row 1%-99% percentile ranges
(`_common.rowwise_lim`), so the two rows are directly comparable and a few outlier
cells of an estimate do not wash out the differences between time points.
The plotting arrays come from the published cache
``results_data/plot_cache/plotarrays_bernoulli_T200_nt600_seed1.npz``, so drawing the
figure never refits the model.

Usage
-----
    python figureS1_simu_mean.py
    python figureS1_simu_mean.py --fig-out DIR --tab-out DIR
    python figureS1_simu_mean.py --help

Data file: ``figureS1_simu_mean_data.npz`` -- ``times`` (4,), ``mean_true`` (4, 1976),
``mean_est`` (4, 1976) for exactly the eight panels drawn, and ``grid_mask`` (51, 51) that
places a 1976-vector back on the plotting grid.
"""
import argparse

import _common
from _common import (plt, np, IND_PRESENT, NN, setup_mathtext, grid_points,
                     fig_matrix, nnp_len, draw_panel, save_pdf, load_plot_cache,
                     rowwise_lim, add_shared_colorbar)


def lab_snapshot(prefix, t):
    """Panel title for a snapshot: 'True mean at t=50' -> 'True mean at $t=50$'."""
    return f'{prefix} at $t={t}$'


def main(argv=None):
    ap = argparse.ArgumentParser(
        description='Draw supplementary Figure S1 (mean_py.pdf): true and estimated mean '
                    'of the Bernoulli simulation at t = 50/100/150/200, plus its data file')
    _common.add_output_args(ap)
    args = ap.parse_args(argv)
    fig_out, tab_out = _common.resolve_out(args)
    setup_mathtext()

    ber = load_plot_cache('bernoulli')
    _xs, _ys, ind = grid_points()
    nnp = nnp_len(ind)

    true_maps = [fig_matrix(ber['mean_true'][(t - 1) * nnp: t * nnp], ind)
                 for t in IND_PRESENT]
    est_maps = [fig_matrix(ber['mean_est'][(t - 1) * nnp: t * nnp], ind)
                for t in IND_PRESENT]
    zlim = rowwise_lim(true_maps, est_maps)
    print('colour range [%.4f, %.4f]' % zlim)

    f, axes = plt.subplots(2, 4, figsize=(13, 6.5))
    for k, t in enumerate(IND_PRESENT):
        im = draw_panel(axes[0, k], true_maps[k], lab_snapshot('True mean', t), zlim)
    for k, t in enumerate(IND_PRESENT):
        im = draw_panel(axes[1, k], est_maps[k], lab_snapshot('Estimated mean', t), zlim)
    f.subplots_adjust(left=0.02, right=0.88, top=0.94, bottom=0.03, wspace=0.15, hspace=0.25)
    add_shared_colorbar(f, im)
    fig_path = fig_out / 'mean_py.pdf'
    save_pdf(f, fig_path)
    print('figure->', fig_path)

    sl = [slice((t - 1) * nnp, t * nnp) for t in IND_PRESENT]
    npz_path = _common.data_path(tab_out, 'figureS1_simu_mean', 'npz')
    _common.write_npz(npz_path,
                      times=np.array(IND_PRESENT, dtype=int),
                      mean_true=np.stack([ber['mean_true'][s] for s in sl]),
                      mean_est=np.stack([ber['mean_est'][s] for s in sl]),
                      grid_mask=ind.reshape(NN, NN).astype(np.uint8))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
