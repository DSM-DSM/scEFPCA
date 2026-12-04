#!/usr/bin/env python
"""Main-text Figure 2 (`fig:tri_sim`) -> tri_sim.pdf: simulation domain and triangulation.

The original figure shipped with the paper has no surviving generating
script, so this script redraws an equivalent figure from the data that *is* in
the package (`data/point.npy` + `data/edges.npy`).  The measured style of the original
PDF is reproduced item by item:

  page        288 x 288 pt (4 x 4 in), white background, no title / legend / grid
  domain      [0,2]^2 minus the open centre square (0.5,1.5)^2, filled with
              grey90 RGB(228,228,228), no stroke; the centre square stays pure white
  mesh        pure blue (0,0,255) edges, 0.75 pt, no vertex markers
  frame       all four sides, black, 0.75 pt
  ticks       left and bottom only, pointing outwards, at 0.0/0.5/1.0/1.5/2.0,
              no minor ticks; y tick labels rotated 90 deg
  labels      axis titles `x` and `y` (y rotated 90 deg), slightly larger than ticks

The box is drawn with the default 4 % axis expansion, which is why the grey
square does not touch the frame: the frame sits at -0.08 and 2.08 while the ticks stay at
0.0 ... 2.0.  Keeping that expansion is what makes this redraw overlay onto the original.

Usage
-----
    python figure2_tri_sim.py
    python figure2_tri_sim.py --fig-out DIR --tab-out DIR
    python figure2_tri_sim.py --help

Data file: ``figure2_tri_sim_data.csv`` -- one table with a ``kind`` column holding the
36 mesh vertices (columns ``x``/``y``) and the 48 triangles (columns ``v1``/``v2``/``v3``,
1-based vertex ids exactly as stored in ``code/data/edges.npy``).
"""
import argparse
import os

import _common
from _common import plt, np
from matplotlib.path import Path as MplPath
from matplotlib.patches import PathPatch

from paths import DATA_DIR

# ---------------------------------------------------------------------------
# geometry / style constants, all measured from the original PDF
# ---------------------------------------------------------------------------
PAGE_IN = 4.0                       # 288 x 288 pt
AX_RECT = [0.20, 0.20, 0.70, 0.70]  # plot box 201.6 x 201.6 pt, same as the original
AXIS_RANGE_PAD = 0.04               # the plot box extends 4 % beyond the data range on each side
TICKS = (0.0, 0.5, 1.0, 1.5, 2.0)
GREY = (228 / 255.0,) * 3           # grey90
BLUE = (0.0, 0.0, 1.0)
LW_MESH = 0.75                      # original: 0.75 pt
LW_FRAME = 0.75
TICK_LEN = 7.2                      # original: 7.2 pt long ticks, pointing outwards
PAD_X = 9.7                         # tick-label padding, tuned to the original's glyph ink
PAD_Y = 13.4
FS_TICK = 12.0                      # original tick label size
FS_LABEL = 14.0                     # original axis title size
HALF_W = 0.5                        # domain is [0,2]^2 -> centre square (0.5,1.5)^2


def mesh_paths():
    """Return the vertices and the 0-based triangles of the simulation triangulation."""
    V = np.load(os.path.join(DATA_DIR, 'point.npy')).astype(float)
    E = np.load(os.path.join(DATA_DIR, 'edges.npy')).astype(int)
    if E.min() >= 1:                # the stored triangles use 1-based vertex ids
        E = E - 1
    return V, E


def domain_patch():
    """Grey polygon for [0,2]^2 minus the open centre square (hole, no paint)."""
    ring = HALF_W
    far = 2.0 - HALF_W
    outer = [(0.0, 0.0), (2.0, 0.0), (2.0, 2.0), (0.0, 2.0)]
    # inner ring is wound the other way round so the non-zero fill rule cuts a hole
    inner = [(ring, ring), (ring, far), (far, far), (far, ring)]
    verts, codes = [], []
    for ring_pts in (outer, inner):
        verts.extend(ring_pts + [ring_pts[0]])
        codes.extend([MplPath.MOVETO] + [MplPath.LINETO] * (len(ring_pts) - 1)
                     + [MplPath.CLOSEPOLY])
    return PathPatch(MplPath(verts, codes), facecolor=GREY, edgecolor='none',
                     linewidth=0, zorder=1)


def draw_mesh(ax, V, E):
    """One Line2D per triangle edge, in the original's blue, no vertex markers."""
    n_edge = 0
    for tri in E:
        for a, b in ((0, 1), (1, 2), (2, 0)):
            ax.plot([V[tri[a], 0], V[tri[b], 0]], [V[tri[a], 1], V[tri[b], 1]],
                    color=BLUE, lw=LW_MESH, solid_capstyle='butt',
                    solid_joinstyle='miter', zorder=2)
            n_edge += 1
    return n_edge


def draw_tri_sim(V, E):
    fig = plt.figure(figsize=(PAGE_IN, PAGE_IN))
    fig.patch.set_facecolor('white')
    ax = fig.add_axes(AX_RECT)
    ax.set_facecolor('white')

    ax.add_patch(domain_patch())
    draw_mesh(ax, V, E)

    # equal ranges on a square box: aspect='equal' needs no shrinking
    lo, hi = -AXIS_RANGE_PAD * 2.0, 2.0 + AXIS_RANGE_PAD * 2.0
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect('equal', adjustable='box')

    for name, spine in ax.spines.items():
        spine.set_visible(True)
        spine.set_color('black')
        spine.set_linewidth(LW_FRAME)

    ax.set_xticks(TICKS)
    ax.set_yticks(TICKS)
    ax.set_xticklabels([f'{t:.1f}' for t in TICKS])
    ax.set_yticklabels([f'{t:.1f}' for t in TICKS])
    ax.tick_params(axis='x', which='both', direction='out', length=TICK_LEN,
                   width=LW_FRAME, colors='black', pad=PAD_X, labelsize=FS_TICK,
                   top=False)
    ax.tick_params(axis='y', which='both', direction='out', length=TICK_LEN,
                   width=LW_FRAME, colors='black', pad=PAD_Y, labelsize=FS_TICK,
                   right=False)
    plt.setp(ax.get_yticklabels(), rotation=90, va='center', ha='center')
    ax.grid(False)

    ax.set_xlabel('x', fontsize=FS_LABEL)
    ax.set_ylabel('y', fontsize=FS_LABEL, rotation=90)
    # label positions taken from the original PDF (page coordinates, in axes fraction)
    ax.xaxis.set_label_coords(0.5, (20.6 - 57.6) / 201.6)
    ax.yaxis.set_label_coords((21.94 - 57.6) / 201.6, 0.5)
    return fig


def main(argv=None):
    ap = argparse.ArgumentParser(
        description='Draw main-text Figure 2 (tri_sim.pdf): domain plus triangulation, '
                    '288 x 288 pt, from data/point.npy and data/edges.npy')
    _common.add_output_args(ap)
    args = ap.parse_args(argv)
    fig_out, tab_out = _common.resolve_out(args)

    V, E = mesh_paths()
    print('[tri_sim] vertices %d, triangles %d (1-based ids converted to 0-based)'
          % (V.shape[0], E.shape[0]), flush=True)

    fig = draw_tri_sim(V, E)
    fig_path = fig_out / 'tri_sim.pdf'
    # no bbox_inches='tight': the page must stay exactly 4 x 4 in
    fig.savefig(fig_path, dpi=100, pad_inches=0)
    plt.close(fig)

    rows = [['vertex', i + 1, repr(float(V[i, 0])), repr(float(V[i, 1])), '', '', '']
            for i in range(V.shape[0])]
    rows += [['triangle', i + 1, '', '', E[i, 0] + 1, E[i, 1] + 1, E[i, 2] + 1]
             for i in range(E.shape[0])]
    csv_path = _common.data_path(tab_out, 'figure2_tri_sim', 'csv')
    _common.write_csv(csv_path,
                      ['kind', 'id', 'x', 'y', 'v1', 'v2', 'v3'], rows)
    print('figure->', fig_path)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
