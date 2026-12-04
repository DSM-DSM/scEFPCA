#!/usr/bin/env python
"""Main-text Figure 7 (`fig:pc_func`) -> pc_functions.pdf: the two estimated FPC surfaces.

Two panels with the first and second estimated functional principal component on the
study domain (Phihat = B1 @ Theta, zlim -0.025 ... 0.025, turbo, coastline in grey,
domain cropped to 51:270 x 101:300).  The two-dimensional FPC subspace is identified
only up to an orthogonal rotation, so the presentation convention is an orthogonal
varimax inside that subspace (Kaiser simple structure) with the axes ordered by the
rotated score variance; alpha is rotated along with it, so that
sum_j alpha_jt * phi_j(x, y) is unchanged and the estimate itself is not touched.
(Sign convention: each axis is made positive at its own |max|.)

Usage
-----
    python figure7_pc_functions.py
    python figure7_pc_functions.py --fig-out DIR --tab-out DIR
    python figure7_pc_functions.py --help

Data file: ``figure7_pc_functions_data.npz`` with the plotted arrays: ``pc1`` / ``pc2``
(20210, values of the two rotated FPCs at the stations), ``alpha1`` / ``alpha2`` (310,
the matching rotated scores) and the station indices ``station_rows`` / ``station_cols``.
"""
import argparse
import os

import _common
from _common import plt, np, DATA_DIR, SEAICE_RESULT

T_TOTAL = 310
N_STATIONS = 20210
Z_LIM = 0.025


def varimax_basis(P, alpha, itmax=1000, tol=1e-12):
    """Orthogonal varimax within the two-dimensional subspace (keeps the original scale).

    Returns the rotated (Phi, alpha).
    P: (n, 2) FPC values on the stations; alpha: (T, 2) scores.
    Empirical inner product G = P'P/n; whiten first, Q = P G^{-1/2}, run varimax on Q to
    get the rotation Rot, then return to the original scale, P_new = Q Rot G^{1/2},
    alpha_new = alpha G^{1/2} Rot G^{-1/2}.
    Sign convention: each axis is made positive at its own |max|; finally the axes are
    ordered by decreasing variance of alpha.
    """
    n = P.shape[0]
    G = P.T @ P / n
    w, V = np.linalg.eigh(G)
    w = np.maximum(w, 1e-30)
    Gh = V @ np.diag(np.sqrt(w)) @ V.T
    Gih = V @ np.diag(1.0 / np.sqrt(w)) @ V.T
    Q = P @ Gih                                  # whitening: Q'Q/n = I

    Rot = np.eye(2)
    d = 0.0
    for _ in range(itmax):
        L = Q @ Rot
        u, s, vt = np.linalg.svd(Q.T @ (L ** 3 - L @ np.diag((L ** 2).sum(0)) / n))
        Rot = u @ vt
        dn = s.sum()
        if dn < d * (1 + tol):
            break
        d = dn

    Pn = Q @ Rot @ Gh                              # back to the original scale
    an = alpha @ (Gh @ Rot @ Gih)                  # product unchanged: Pn @ an.T == P @ alpha.T
    for j in range(2):                           # sign: positive at |max|
        k = np.argmax(np.abs(Pn[:, j]))
        if Pn[k, j] < 0:
            Pn[:, j] *= -1
            an[:, j] *= -1
    order = np.argsort(-an.var(0))               # order by the rotated score variance
    Pn, an = Pn[:, order], an[:, order]
    share = an.var(0) / an.var(0).sum()
    err = np.abs(Pn @ an.T - P @ alpha.T).max()
    print('varimax: rotation angle %.2f deg, variance share %s, product invariance %.2e'
          % (np.degrees(np.arctan2(Rot[1, 0], Rot[0, 0])),
             np.round(share * 100, 1), err))
    return Pn, an


def fit_and_rotate():
    """Read the analyze fit and return the rotated FPC values, scores and station grid."""
    fit = np.load(os.path.join(SEAICE_RESULT, 'analyze', 'fit.npz'))
    # ---- presentation convention for the FPC basis: orthogonal varimax ----
    # The model only identifies the two-dimensional subspace spanned by the two FPCs; which
    # two orthogonal axes are picked inside that subspace is determined only up to an
    # orthogonal rotation (including signs, and swapping the order when the variances are
    # close).  Controlled refits (same start values but new code / 5 random starts / a
    # different stopping rule) show that the subspace is stable (8.8-25.6 degrees between
    # the main directions) while a single axis may flip entirely (cross-correlation 0.96
    # between 60 and 300 sweeps from the same start), with almost no change in the fit
    # (overall recognition rate differs by <= 0.12 pp).  The subspace is therefore rotated
    # once by orthogonal varimax (Kaiser, simple structure) and the axes are ordered by the
    # rotated score variance.
    Phihat, alpha_v = varimax_basis(fit['Phihat'].astype(float),
                                    fit['alphahat'].reshape(-1, 2).astype(float))
    return Phihat, alpha_v, fit['rows'], fit['cols']


def load_boundary():
    with open(os.path.join(DATA_DIR, 'boundary.txt')) as f:
        data_lines = [ln for ln in f
                      if ln.strip() and not ln.startswith('"V1"')]   # skip the header
    return np.loadtxt([ln.replace('"', '') for ln in data_lines])[:, 1:3]


def draw_pc_functions(Phihat, rows, cols, boundary):
    # Panel convention: z[i,j] is drawn at (x[i], y[j]) -- rows along the horizontal axis,
    # columns along the vertical one.  matplotlib imshow puts rows vertically -> the array
    # must be transposed and origin='lower' makes the columns run upwards along y.
    # aspect='equal': keep the intrinsic aspect ratio of the data domain (an equidistant
    # 220x200 grid) instead of letting the subplot layout stretch it
    f, axes = plt.subplots(1, 2, figsize=(8, 4.2))
    for j, ax in enumerate(axes):
        fig = np.full((304, 448), np.nan)
        fig[rows, cols] = Phihat[:, j]
        im = ax.imshow(fig[51:270, 101:300].T, origin='lower',
                       extent=[51, 270, 101, 300], vmin=-Z_LIM, vmax=Z_LIM,
                       aspect='equal', interpolation='nearest', cmap='turbo')
        ax.scatter(boundary[:, 0], boundary[:, 1], s=0.6, c='grey')
        ax.set_title(f'FPC {j + 1}', fontsize=11)
        ax.set_xticks([]); ax.set_yticks([])
        plt.colorbar(im, ax=ax, pad=0.02)
    f.tight_layout()
    return f


def main(argv=None):
    ap = argparse.ArgumentParser(
        description='Draw main-text Figure 7 (pc_functions.pdf): the two estimated FPC '
                    'surfaces of the sea-ice analyze fit, plus its data file')
    _common.add_output_args(ap)
    args = ap.parse_args(argv)
    fig_out, tab_out = _common.resolve_out(args)

    Phihat, alpha_v, rows, cols = fit_and_rotate()
    boundary = load_boundary()

    f = draw_pc_functions(Phihat, rows, cols, boundary)
    fig_path = fig_out / 'pc_functions.pdf'
    f.savefig(fig_path, bbox_inches='tight', dpi=400)
    plt.close(f)

    npz_path = _common.data_path(tab_out, 'figure7_pc_functions', 'npz')
    _common.write_npz(npz_path,
                      pc1=Phihat[:, 0], pc2=Phihat[:, 1],
                      alpha1=alpha_v[:, 0], alpha2=alpha_v[:, 1],
                      station_rows=np.asarray(rows), station_cols=np.asarray(cols))
    print('figure->', fig_path)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
