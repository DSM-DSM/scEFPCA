#!/usr/bin/env python
"""Shared helpers of the one-figure-per-script plotting package.

Every ``figure<N>_*.py`` / ``figureS<N>_*.py`` script of this folder imports this module
and nothing else from the plotting layer.  It holds exactly the four things the split
needed to share:

  1. the import bootstrap (``code_dist/code`` on ``sys.path`` so ``paths`` / ``slim_io`` /
     ``models`` / ``estimation`` resolve from any working directory, plus this folder
     itself for the sibling modules);
  2. the path registry (everything is taken from ``paths``: no absolute path is written
     anywhere in this package);
  3. the drawing primitives that two or more figures use (the normalised Gaussian
     smoothing of the binary ice map, the ``tile_panel`` map panel, the sea-ice basis
     rebuild, the UQ colour-scale helpers and the simulation plotting grid);
  4. the output helpers: save a figure into ``paths.FIG_OUT`` and its plotting-support
     data into ``paths.TAB_OUT`` under ``<script name>_data.csv`` / ``.npz``.

No numeric constant, colour, limit, font size or layout constant of a figure lives here
unless that figure shares it with another one; the per-figure numbers stay in the
per-figure script so that "one figure = one file" holds for the numbers as well.
The drawing code below reproduces the figures shipped with this package; it must not
be changed.

The two output-directory options ``--fig-out`` / ``--tab-out`` exist so a check run can
write into a scratch directory instead of the shipped ``output/`` tree; they do not
influence a single pixel of the produced figure.
"""
import os
import pathlib
import sys

# 1) import bootstrap -- code_dist/code (paths, slim_io, models, estimation) and the
#    folder of the figure scripts themselves (so `import _common` works however this
#    module is reached)
_HERE = pathlib.Path(__file__).resolve().parent
_CODE_ROOT = _HERE.parent
for _p in (str(_CODE_ROOT), str(_HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import csv                                                    # noqa: E402

import matplotlib                                             # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt                               # noqa: E402
import numpy as np                                            # noqa: E402
from matplotlib.colors import LinearSegmentedColormap         # noqa: E402

# 2) path registry (single source of truth: code/paths.py)
from paths import (DATA_DIR, FIG_OUT, TAB_OUT, RESULT_DATA,   # noqa: E402
                   SEAICE_RESULT)

# ================= the sea-ice blue palette (Figures 1, 5, 8) =================
# 0/water -> #084594 (dark blue), 1/ice -> #9ECAE1 (light blue).  A continuous gradient
# colour map is used so that the smoothed intermediate values show up as transition
# colours (a ListedColormap would quantise them back to the end points).
C_WATER, C_ICE = '#084594', '#9ECAE1'
CMAP_ICE = LinearSegmentedColormap.from_list('seaice_blues', [C_WATER, C_ICE])
SMOOTH_SIGMA = 2.0        # display smoothing of the binary observation map (cells)

# ================= the simulation plotting grid (Figures S1-S6) =================
NN = 51                   # 51 x 51 grid on [0.001, 1.999]^2
IND_PRESENT = [50, 100, 150, 200]     # presented time points of the supplementary figures


# ============================ output helpers ============================
def add_output_args(ap):
    """Add the two scratch-directory options every figure script accepts."""
    ap.add_argument('--fig-out', default=None,
                    help='directory that receives the figure file (default: paths.FIG_OUT)')
    ap.add_argument('--tab-out', default=None,
                    help='directory that receives the data file (default: paths.TAB_OUT)')
    return ap


def resolve_out(args):
    """Return (FIG_OUT, TAB_OUT) honouring the --fig-out / --tab-out overrides."""
    fig_out = pathlib.Path(args.fig_out) if getattr(args, 'fig_out', None) else FIG_OUT
    tab_out = pathlib.Path(args.tab_out) if getattr(args, 'tab_out', None) else TAB_OUT
    fig_out.mkdir(parents=True, exist_ok=True)
    tab_out.mkdir(parents=True, exist_ok=True)
    return fig_out, tab_out


def data_path(tab_out, stem, ext):
    """Path of the plotting-support data file of a figure script."""
    return pathlib.Path(tab_out) / ('%s_data.%s' % (stem, ext))


def write_csv(path, header, rows):
    """Write a small table as UTF-8 / LF CSV with a header row."""
    with open(path, 'w', encoding='utf-8', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(header)
        w.writerows(rows)
    print('data  ->', path)


def write_npz(path, **arrays):
    """Write the plotting-support arrays with np.savez_compressed (keys stay as given)."""
    np.savez_compressed(path, **arrays)
    print('data  ->', path)


# ============================ matplotlib text setup ============================
def setup_mathtext():
    """Typeset the in-figure math with matplotlib's mathtext engine, no external LaTeX.

    Copied from the supplementary-figure script: usetex would embed the whole Computer
    Modern family into every PDF and bloat the package, so $...$ goes to mathtext, which
    keeps the body font (DejaVu Sans).  This must run before any figure is created; the
    main-text figure scripts do not need it (they contain a plain mathtext label only
    and rely on the matplotlib defaults), which is why it is an explicit call here.
    """
    plt.rcParams['text.usetex'] = False
    plt.rcParams['mathtext.default'] = 'it'


# ============================ sea-ice data ============================
def load_seaice_data():
    """Read the sea-ice inputs shipped in code/data (observation cube, mesh, boundary).

    Returns (seaice, V, Tri, boundary):
      seaice   (304, 448, 310) float64  0.0/1.0 observation cube (NaN outside the domain)
      V        (21, 2)               sea-ice triangulation vertices
      Tri      (23, 3)               sea-ice triangles, 0-based
      boundary (3326, 2)             outline points
    """
    seaice = np.load(os.path.join(DATA_DIR, 'seaice_list.npz'))['data']
    V = np.load(os.path.join(DATA_DIR, 'V.npy'))
    Tri = np.load(os.path.join(DATA_DIR, 'Tri.npy')).astype(int) - 1   # stored 1-based
    with open(os.path.join(DATA_DIR, 'boundary.txt')) as f:
        lines = [ln for ln in f if ln.strip() and not ln.startswith('"V1"')]
    boundary = np.loadtxt([ln.replace('"', '') for ln in lines])[:, 1:3]
    return seaice, V, Tri, boundary


def smooth_domain(fig, sigma):
    """Normalised Gaussian smoothing (inside the domain only).

    The ice/water boundary of the binary observation map becomes a soft transition that
    matches the boundary texture of the continuous probability maps and removes the hard
    edges / mosaic look of a nearest render.  Outside the NaN domain the normalisation
    uses the valid values only (num/den), so no edge artefact is introduced and the
    outside stays transparent.
    """
    from scipy.ndimage import gaussian_filter
    m = ~np.isnan(fig)
    num = gaussian_filter(np.nan_to_num(fig), sigma)
    den = gaussian_filter(m.astype(float), sigma)
    return np.where(m, num / np.maximum(den, 1e-9), np.nan)


def tile_panel(ax, values, rows, cols, title, cmap, vmin=None, vmax=None, smooth=None):
    """One sea-ice map panel (Figures 8 and S8).

    Panel convention: the row index (=Lon) runs horizontally (51-270)
    and the column index (=Lat) runs vertically upwards (101-300).  matplotlib imshow
    puts rows vertically -> the array must be transposed; origin='lower' then makes the
    transposed rows (= original columns = Lat) run upwards from the bottom.
    aspect='equal': keep the intrinsic aspect ratio of the data domain (an equidistant
    220x200 grid) instead of letting the subplot layout stretch it.
    """
    fig = np.full((304, 448), np.nan)
    fig[rows, cols] = values
    if smooth:
        fig = smooth_domain(fig, smooth)
    im = ax.imshow(fig[51:270, 101:300].T, origin='lower',
                   extent=[51, 270, 101, 300], aspect='equal',
                   interpolation='nearest', cmap=cmap, vmin=vmin, vmax=vmax)
    with open(os.path.join(DATA_DIR, 'boundary.txt')) as f:
        data_lines = [ln for ln in f if ln.strip() and not ln.startswith('"V1"')]
    boundary = np.loadtxt([ln.replace('"', '') for ln in data_lines])[:, 1:3]
    ax.scatter(boundary[:, 0], boundary[:, 1], s=0.4, c='grey')
    ax.set_title(title, fontsize=9)
    ax.set_xticks([]); ax.set_yticks([])
    return im


def rebuild_basis(T):
    """Sea-ice spatial basis (with the first-column scaling) plus the station grid.

    Used by the estimated-probability panels (Figure 8) and by the UQ surfaces (S8).
    """
    from models.basis_construction import (construct_spatial_basis,
                                           construct_temporal_basis)
    seaice = np.load(os.path.join(DATA_DIR, 'seaice_list.npz'))['data']
    V = np.load(os.path.join(DATA_DIR, 'V.npy'))
    Tri = np.load(os.path.join(DATA_DIR, 'Tri.npy')).astype(int)
    mask = ~np.isnan(seaice[:, :, 0])
    rows, cols = np.where(mask)
    stations = np.column_stack([rows + 1.0, cols + 1.0])
    sp = construct_spatial_basis(V, Tri, d=3, r=1, stations=stations)
    B1 = sp['basis']
    B1 = B1 / np.sqrt(B1[:, 0] @ B1[:, 0])       # first-column normalisation
    tp = construct_temporal_basis(np.arange(1, T + 1, dtype=float),
                                  nbasis_fourier=5, period=12.0)
    return seaice, B1, tp['basis'], (rows, cols)


# ============ CPU-time series and panel (Figures 3 and 4) ============
# Figures 3 (T=200) and 4 (T=500) draw the same two-panel picture for the two families,
# so the aggregation and the panel skeleton are shared; each script only fixes T, the two
# output file names and the two titles.
CPUTIME_NTS = [200, 300, 400, 500, 600]


def cpu_series(fam, T):
    """Aggregate CPU time with the convention of Figures 3 and 4.

    Data source: results_data/simulation_timing_ruc.csv from the RUC NLL rerun.
    For every seed, cv_wall_s is the CV-only wall time and final_driver_time_s is
    the final-fit driver time; total_time_s is cv_wall_s + final_driver_time_s for
    VEM (70 CV fits + 1 final fit) and final_driver_time_s for LEM (final fit only).

    Non-diverged seeds (diverged == 0) with a finite total time are averaged.
    For VEM the mean is divided by 71.0 to report time per tuning-grid point; for
    LEM the mean final-fit time is used directly. Returns {method: [[nt, mean], ...]}.
    """
    import csv as _csv

    path = RESULT_DATA / 'simulation_timing_ruc.csv'
    with open(path, newline='', encoding='utf-8') as fh:
        rows = list(_csv.DictReader(fh))
    series = {}
    for meth in ['LEM', 'VEM']:
        xs, ys = [], []
        for nt in CPUTIME_NTS:
            times = []
            for r in rows:
                if (r['family'] == fam and r['method'] == meth
                        and int(r['T']) == T and int(r['nt']) == nt
                        and str(r['diverged']) == '0'):
                    try:
                        v = float(r['total_time_s'])
                    except (TypeError, ValueError):
                        continue
                    if np.isfinite(v):
                        times.append(v)
            if not times:
                continue
            mean_t = float(np.mean(times))
            if meth == 'VEM':
                mean_t /= 71.0
            xs.append(int(nt)); ys.append(mean_t)
        series[meth] = [xs, ys]
    return series


def cpu_figure(fam, series):
    """The CPU-time panel (log y, VEM circles / LEM squares); returns the figure."""
    f, ax = plt.subplots(figsize=(6, 4))
    for meth, mk in [('VEM', 'o'), ('LEM', 's')]:
        x, y = series[meth]
        ax.plot(np.array(x), np.array(y), marker=mk, lw=1.2, ms=5, label=meth)
    ax.set_yscale('log')
    ax.set_xlabel('Sample Size', fontsize=10)
    ax.set_ylabel('CPU Running Time', fontsize=10)
    ax.set_title('Bernoulli' if fam == 'bernoulli' else 'Poisson', fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.25, which='both')
    f.tight_layout()
    for meth in ['LEM', 'VEM']:
        x, y = series[meth]
        print(f'  {meth}: ' + '  '.join(f'm{xi}={yi:.0f}s' for xi, yi in zip(x, y)))
    return f


# ==================== UQ colour scale (Figure S8) ====================
# The colour scale is a range plus a colour map, decided by the two module-level
# constants below; the UQ drawing code only reads them.  The default on disk is the
# 1-8 + turbo combination settled in a previous round.
UQ_LO, UQ_HI = 1.0, 8.0      # colour-scale lower / upper limit (1.0 = analytic lower bound;
#                              8.0 covers about 99.7% of the cells, only 0.3% saturate)
UQ_CMAP = 'turbo'            # appendix figures share the main-text colour family
UQ_CMAP_TRUNC = 1.0          # turbo's top is dark red, so no whitest tail has to be cut

# Candidate tick positions on the colour scale (absolute values).  Integer positions are
# used so that a reader can match the figure to the data magnitude directly.
UQ_TICK_GRID = (0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0)


def uq_colormap(name=None, trunc=None):
    """Return the colour map object for a name and cut the whitest tail by trunc.

    'seaice_blues' is the custom narrow blue band used by all sea-ice figures (low values
    #084594 dark blue -> high values #9ECAE1 light blue); every other name is passed
    straight to matplotlib.  trunc < 1 means sampling the original colour map only on
    [0, trunc], which removes the near-white top end.
    """
    if name is None:
        name = UQ_CMAP
    if trunc is None:
        trunc = UQ_CMAP_TRUNC
    if name == 'seaice_blues':
        base = LinearSegmentedColormap.from_list('seaice_blues', ['#084594', '#9ECAE1'])
    else:
        base = plt.get_cmap(name)
    if trunc >= 1.0:
        return base
    n = 256
    return LinearSegmentedColormap.from_list(
        'trunc', [base(i / (n - 1) * trunc) for i in range(n)])


def uq_tick_values(lo=None, hi=None):
    """Tick positions that fall inside [lo, hi]; all variants share this grid and format."""
    if lo is None:
        lo = UQ_LO
    if hi is None:
        hi = UQ_HI
    return [t for t in UQ_TICK_GRID if lo <= t <= hi]


# ==================== simulation plotting grid (S1-S6) ====================
def grid_points():
    """The 51x51 plotting grid of the simulation figures, with the centre square masked."""
    xn = np.linspace(0.001, 1.999, NN)
    yn = np.linspace(0.001, 1.999, NN)
    xx = np.tile(xn, NN)
    yy = np.repeat(yn, NN)
    ind = (xx < 0.5) | (xx > 1.5) | (yy < 0.5) | (yy > 1.5)
    return xx[ind], yy[ind], ind


def fig_matrix(values, ind):
    """Scatter a flat grid vector back onto the 51x51 panel matrix."""
    fig = np.full((NN, NN), np.nan)
    # NumPy 2.x: a 1-D boolean mask cannot index a 2-D array directly, use the flat view
    fig.reshape(-1)[ind] = values
    return fig


def nnp_len(ind):
    return int(ind.sum())


# ---- colour range and sign conventions of Figures S1-S6 ---------------------
# The six supplementary figures share one colour map (turbo) and one colour bar per
# figure, placed to the right of the panel grid.  The colour range is not hand-picked:
# it is the union of the per-row percentile ranges of the panels actually drawn, so
# that (i) true and estimated panels of the same column are directly comparable (one
# range for the whole figure) and (ii) a few outlier cells of an estimated panel do
# not stretch the range and wash out the differences between adjacent time points.
SIMU_CMAP = 'turbo'
SIMU_CLIP_PCT = 1.0          # percentile clipped at each end of a row


def draw_panel(ax, fig2d, title, zlim, cmap=SIMU_CMAP):
    """One map panel of the simulation figures S1-S6 (turbo colour map, shared zlim)."""
    im = ax.imshow(fig2d, origin='lower', extent=[0, 2, 0, 2],
                   vmin=zlim[0], vmax=zlim[1], aspect='equal',
                   interpolation='nearest', cmap=cmap)
    ax.set_title(title, fontsize=9)
    ax.set_xticks([]); ax.set_yticks([])
    return im


def rowwise_lim(*rows, q=SIMU_CLIP_PCT):
    """Union of the per-row [q, 100-q] percentile ranges.

    rows: one list/array per row of panels (e.g. the four true snapshots, then the
    four estimated ones).  Each row is reduced to its own percentile range first, and
    the figure range is the union -- the estimated row cannot stretch the true row.
    """
    los, his = [], []
    for row in rows:
        a = np.concatenate([np.asarray(x).ravel() for x in row])
        a = a[np.isfinite(a)]
        los.append(float(np.percentile(a, q)))
        his.append(float(np.percentile(a, 100 - q)))
    return min(los), max(his)


def sym_lim(arrays, q=SIMU_CLIP_PCT):
    """Symmetric [-m, m] range from the per-array percentile ranges (FPC surfaces)."""
    a = np.concatenate([np.asarray(x).ravel() for x in arrays])
    a = a[np.isfinite(a)]
    m = max(abs(np.percentile(a, q)), abs(np.percentile(a, 100 - q)))
    return -float(m), float(m)


def align_fpc_sign(est, true):
    """Flip the sign of an estimated FPC surface when it is anti-parallel to the truth.

    A principal-component loadings vector is defined up to sign; the estimate is
    compared with the true surface by their inner product on the plotting grid and
    negated when the product is negative.  This is a plotting convention only -- it
    leaves the fitted object and the published data files unchanged.
    """
    est, true = np.asarray(est, dtype=float), np.asarray(true, dtype=float)
    m = np.isfinite(est) & np.isfinite(true)
    return -est if float(np.dot(est[m], true[m])) < 0 else est


def add_shared_colorbar(fig, im, rect=(0.90, 0.15, 0.018, 0.65), label='value'):
    """One vertical colour bar for the whole figure (Figures S1-S6)."""
    cax = fig.add_axes(rect)
    cb = fig.colorbar(im, cax=cax)
    cb.ax.tick_params(labelsize=8)
    cb.set_label(label, fontsize=9)
    return cb


def save_pdf(fig, path):
    """Save one simulation figure as PDF.

    dpi=400: the embedded bitmap part is rasterised at 400 dpi (vector lines and text are
    unaffected); the default figure dpi=100 would leave the map inside a vector PDF
    blurry -- the sea-ice figure series uses the same setting.
    """
    fig.savefig(path, bbox_inches='tight', dpi=400)
    plt.close(fig)


def load_plot_cache(family, n_time=200, n_per_time=600, seed=1):
    """Read the published plotting arrays of one simulated family.

    The arrays live in results_data/plot_cache/plotarrays_<family>_T200_nt600_seed1.npz
    and are shipped with the package, so drawing a supplementary figure never refits the
    model.  SEFPC_FIG_CACHE_DIR still overrides the directory.
    """
    cache_dir = (pathlib.Path(os.environ['SEFPC_FIG_CACHE_DIR'])
                 if os.environ.get('SEFPC_FIG_CACHE_DIR')
                 else RESULT_DATA / 'plot_cache')
    path = cache_dir / ('plotarrays_%s_T%d_nt%d_seed%d.npz'
                        % (family, n_time, n_per_time, seed))
    if not path.is_file():
        raise SystemExit('plot-array cache not found: %s\n'
                         'The cache ships with the package '
                         '(results_data/plot_cache); rebuild it only if it is really '
                         'missing, by running the simulation that produced it.' % path)
    with np.load(path) as z:
        print('[cache] reuse', path, flush=True)
        return {k: z[k] for k in z.files}


__all__ = [
    'os', 'pathlib', 'sys', 'csv', 'plt', 'np',
    'DATA_DIR', 'FIG_OUT', 'TAB_OUT', 'RESULT_DATA', 'SEAICE_RESULT',
    'C_WATER', 'C_ICE', 'CMAP_ICE', 'SMOOTH_SIGMA', 'NN', 'IND_PRESENT',
    'add_output_args', 'resolve_out', 'data_path', 'write_csv', 'write_npz',
    'setup_mathtext',
    'load_seaice_data', 'smooth_domain', 'tile_panel', 'rebuild_basis',
    'CPUTIME_NTS', 'cpu_series', 'cpu_figure',
    'UQ_LO', 'UQ_HI', 'UQ_CMAP', 'UQ_CMAP_TRUNC', 'UQ_TICK_GRID',
    'uq_colormap', 'uq_tick_values',
    'grid_points', 'fig_matrix', 'nnp_len', 'draw_panel', 'save_pdf',
    'load_plot_cache',
    'SIMU_CMAP', 'SIMU_CLIP_PCT', 'rowwise_lim', 'sym_lim', 'align_fpc_sign',
    'add_shared_colorbar',
]
