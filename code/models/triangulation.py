"""
Triangulation operations module
===============================
Implements the triangulation, smoothness-constraint and penalty-matrix machinery in Python.

This module contains:
- tdata(): triangulation topology (edge, triangle-vertex and edge-vertex incidence matrices)
- triarea(): triangle area
- smoothness(): smoothness constraint matrix H (the C^r continuity constraints of the paper)
- energy(): roughness penalty matrix (the penalty matrix P of the paper)
- refine(): triangulation refinement
- mkcc(): enforce the counter-clockwise orientation

Paper: Shen et al. (JASA)
"""

import numpy as np
from scipy.special import comb as sp_comb, factorial as sp_factorial, gamma as sp_gamma

# Supports both direct execution and package import
try:
    from .bpst_basis import degree, indices, locate, bary, de_cast_step
except ImportError:
    import sys, os
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from bpst_basis import degree, indices, locate, bary, de_cast_step


# ==============================================================================
# Triangulation topology
# ==============================================================================

def triarea(v1_ta: np.ndarray, v2_ta: np.ndarray, v3_ta: np.ndarray) -> float:
    """Compute the area of a triangle

    Parameters:
        v1_ta, v2_ta, v3_ta: the three vertex coordinates (2,) or (x, y)

    Returns:
        triangle area (signed; a positive value means counter-clockwise)
    """
    x_ta, y_ta = float(v1_ta[0]), float(v1_ta[1])
    a_ta, b_ta = float(v2_ta[0]), float(v2_ta[1])
    c_ta, d_ta = float(v3_ta[0]), float(v3_ta[1])
    A_ta = (a_ta - x_ta) * (d_ta - y_ta) - (c_ta - x_ta) * (b_ta - y_ta)
    return A_ta / 2.0


def tdata(v_t: np.ndarray, t_t: np.ndarray) -> tuple:
    """Return the topology of a triangulation

    Computes the edge list, the triangle-edge incidence TE, the triangle-vertex incidence TV and the edge-vertex incidence EV

    Parameters:
        v_t: vertex coordinates (n_vertices, 2)
        t_t: triangle vertex indices (n_tri, 3), 1-based

    Returns:
        (Edges_t, TE_t, TV_t, EV_t)
        - Edges_t: edge endpoint indices (n_edges, 2)
        - TE_t: triangle-edge incidence (n_tri, n_edges)
        - TV_t: triangle-vertex incidence (n_tri, n_vertices)
        - EV_t: edge-vertex incidence (n_edges, n_vertices)
    """
    ntri_t = t_t.shape[0]
    nV_t = v_t.shape[0]

    Edges_t = np.empty((0, 2), dtype=int)
    TE_t = np.empty((ntri_t, 0), dtype=int)

    for j in range(ntri_t):
        Tj_t = t_t[j]  # 1-based

        for k in range(3):
            v1 = Tj_t[k]
            v2 = Tj_t[(k + 1) % 3]
            edge_t = np.array([min(v1, v2), max(v1, v2)])

            # Check whether the edge already exists
            if Edges_t.shape[0] > 0:
                matches = np.where((Edges_t[:, 0] == edge_t[0]) &
                                   (Edges_t[:, 1] == edge_t[1]))[0]
            else:
                matches = np.array([], dtype=int)

            if len(matches) == 0:
                # New edge
                Edges_t = np.vstack([Edges_t, edge_t]) if Edges_t.size > 0 else edge_t.reshape(1, 2)
                TE_t = np.hstack([TE_t, np.zeros((ntri_t, 1), dtype=int)]) if TE_t.size > 0 else np.zeros((ntri_t, 1), dtype=int)
                edgenum_t = Edges_t.shape[0] - 1
            else:
                edgenum_t = matches[0]

            TE_t[j, edgenum_t] = 1

    # Triangle-vertex incidence matrix
    TV_t = np.zeros((ntri_t, nV_t), dtype=int)
    for j in range(ntri_t):
        TV_t[j, t_t[j] - 1] = 1  # 1-based → 0-based

    # Edge-vertex incidence matrix
    n_edges = Edges_t.shape[0]
    EV_t = np.zeros((n_edges, nV_t), dtype=int)
    for j in range(n_edges):
        EV_t[j, Edges_t[j] - 1] = 1

    return Edges_t, TE_t, TV_t, EV_t


# ==============================================================================
# Matrix flipping
# ==============================================================================

def flip(matrix_fl: np.ndarray) -> np.ndarray:
    """Flip a matrix top to bottom (reverse rows)

    Implemented through an anti-diagonal permutation matrix.
    Note: a 1D vector must be treated as an n x 1 column matrix before the rows are flipped;
    np.atleast_2d however turns it into a 1 x n row matrix (a single row, so flipping does nothing).
    A 1D input must therefore be reshaped with reshape(-1,1) into a column vector, otherwise flip silently fails
    (this once left I2[1] of crcellarrays unflipped -> a wrong smoothness matrix H).
    """
    arr = np.asarray(matrix_fl, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)  # column-vector behaviour: a 1D input is treated as an n x 1 matrix
    elif arr.ndim == 0:
        arr = arr.reshape(1, 1)
    n_fl = arr.shape[0]
    m_fl = np.eye(n_fl)[:, ::-1]  # anti-diagonal identity matrix
    return m_fl @ arr


# ==============================================================================
# Smoothness constraint helpers
# ==============================================================================

def cr_indices(d_ci: int, r_ci: int) -> tuple:
    """Build the index arrays of the smoothness constraints

    Parameters:
        d_ci: polynomial degree
        r_ci: smoothness order

    Returns:
        (I1_ci, I2_ci): index matrices (1-based)
        - I1_ci: (d_ci - r_ci + 1) x ((r_ci+1)(r_ci+2)/2)
        - I2_ci: (d_ci - r_ci + 1) x 1
    """
    nrows = d_ci - r_ci + 1
    ncols = (r_ci + 1) * (r_ci + 2) // 2
    I1_ci = np.zeros((nrows, ncols), dtype=int)

    start_ci = 1  # 1-based indexing, kept the same here
    D_ci = d_ci + 1
    col_idx = 0

    for j in range(r_ci + 1):
        for k in range(r_ci - j + 1):
            # the column runs from start_ci + k through start_ci + k + nrows - 1 (1-based)
            I1_ci[:, col_idx] = np.arange(start_ci + k, start_ci + k + nrows)
            col_idx += 1
        start_ci += D_ci
        D_ci -= 1

    # closed-form first and last entries of I2_ci (1-based), evaluated below:
    start_i2 = int(-r_ci * r_ci / 2 + r_ci * (d_ci + 1.5) + 1)
    end_i2 = int(-r_ci * r_ci / 2 + r_ci * (d_ci + 0.5) + d_ci + 1)
    I2_ci = np.arange(start_i2, end_i2 + 1, dtype=int)

    return I1_ci, I2_ci.reshape(-1, 1)


def crcellarrays(d_cs: int, r_cs: int) -> tuple:
    """Build the cell arrays of the smoothness constraints

    Parameters:
        d_cs: polynomial degree
        r_cs: smoothness order

    Returns:
        (I1_cs, I2_cs): lists holding 3 matrices each (1-based)
    """
    J1_cs, J2_cs = cr_indices(d_cs, r_cs)

    # Cumulative offset arrays D1, D2 (1-based)
    D1_cs = np.zeros(d_cs + 1, dtype=int)
    D2_cs = np.zeros(d_cs + 1, dtype=int)
    s1_cs = d_cs + 1
    s2_cs = 1
    for j in range(d_cs + 1):
        D1_cs[j] = s1_cs
        s1_cs += d_cs - j          # d_cs + 1 - j, with j 1-based
        D2_cs[j] = s2_cs
        s2_cs += d_cs + 1 - j      # d_cs + 2 - j, with j 1-based

    I1_cs = []
    I2_cs = []

    # I2_cs[0]: flip(J2)
    I2_cs.append(flip(J2_cs).astype(int))

    # I2_cs[1]: D1 - r, truncated to its first d_cs + 1 - r_cs entries, then flipped
    Temp = D1_cs - r_cs
    I2_cs.append(flip(Temp[:d_cs + 1 - r_cs]).astype(int).reshape(-1, 1))

    # I2_cs[2]: (D2 + r), truncated to its first d_cs + 1 - r_cs entries
    Temp = D2_cs + r_cs
    I2_cs.append(Temp[:d_cs + 1 - r_cs].astype(int).reshape(-1, 1))

    # I1_cs[0]: J1 (used directly)
    I1_cs.append(J1_cs.copy())

    # I1_cs[1]: index matrix built from D1
    nrows_1 = J1_cs.shape[0]
    ncols_1 = J1_cs.shape[1]
    Temp = np.zeros((nrows_1, ncols_1), dtype=int)
    # First r+1 columns: D1 taken block by block
    for j in range(r_cs + 1):
        Temp[:, j] = D1_cs[j:j + nrows_1]
    # Remaining columns: special recursion
    loc = r_cs + 1
    back = r_cs + 1
    if r_cs > 0:
        for j in range(r_cs):
            for k in range(r_cs - j):
                Temp[:, loc] = Temp[:, loc - back] - 1
                loc += 1
            back -= 1
    I1_cs.append(Temp)

    # I1_cs[2]: index matrix built from D2 + flip
    Temp = np.zeros((nrows_1, ncols_1), dtype=int)
    for j in range(r_cs + 1):
        Temp[:, j] = D2_cs[j:j + nrows_1]
    loc = r_cs + 1
    back = r_cs + 1
    if r_cs > 0:
        for j in range(r_cs):
            for k in range(r_cs - j):
                Temp[:, loc] = Temp[:, loc - back] + 1
                loc += 1
            back -= 1
    I1_cs.append(flip(Temp).astype(int))

    return I1_cs, I2_cs


def crarrays(d_cr: int, r_cr: int) -> list:
    """Build the index arrays for every smoothness order

    Parameters:
        d_cr: polynomial degree
        r_cr: smoothness order

    Returns:
        [I1_list, I2_list]: element k corresponds to r=0,...,r_cr
    """
    I1_cr = []
    I2_cr = []
    for j in range(r_cr + 1):
        result = crcellarrays(d_cr, j)
        I1_cr.append(result[0])
        I2_cr.append(result[1])
    return [I1_cr, I2_cr]


# ==============================================================================
# Smoothness constraint matrix H (core function)
# ==============================================================================

def smoothness(V_sm: np.ndarray, T_sm: np.ndarray, d_sm: int, r_sm: int) -> np.ndarray:
    """Construct the smoothness constraint matrix H

    H enforces C^r continuity across neighbouring triangles. The constraints act on the interior edges.
    Used for the smoothness constraint of the basis construction: H * c = 0

    Corresponds to the smoothness constraint of paper Section 2.2

    Parameters:
        V_sm: vertex coordinates (n_vertices, 2)
        T_sm: triangle vertex indices (n_tri, 3), 1-based
        d_sm: polynomial degree
        r_sm: smoothness order

    Returns:
        smoothness constraint matrix H (n_constraints, n_tri * n_basis_per_tri)
    """
    result_td = tdata(V_sm, T_sm)
    E_sm = result_td[0]
    TE_sm = result_td[1]
    TV_sm = result_td[2]
    EV_sm = result_td[3]

    # Interior edges (shared by two triangles)
    int_sm = np.where(np.sum(TE_sm, axis=0) > 1)[0]
    n_sm = len(int_sm)

    N_sm = 0   # number of constraint points on each interior edge
    Neq_sm = 0 # number of smoothness constraint equations on each interior edge

    result = crarrays(d_sm, r_sm)
    I1_sm_list = result[0]
    I2_sm_list = result[1]

    I_sm = []
    J_sm = []
    K_sm = []

    for j in range(r_sm + 1):
        N_sm += ((j + 1) * (j + 2) // 2 + 1) * (d_sm + 1 - j)
        Neq_sm += d_sm + 1 - j
        result = indices(j)
        I_sm.append(result[:, 0])
        J_sm.append(result[:, 1])
        K_sm.append(result[:, 2])

    nbasis_sm = (d_sm + 1) * (d_sm + 2) // 2

    total_entries = N_sm * n_sm
    Index1_sm = np.zeros(total_entries, dtype=int)
    Index2_sm = np.zeros(total_entries, dtype=int)
    values_sm = np.zeros(total_entries)
    offset = 0

    A_sm = np.array([[1, 2], [2, 3], [3, 1], [2, 1], [3, 2], [1, 3]])

    for j_edge in range(n_sm):
        k_sm = int_sm[j_edge]  # interior edge index
        AdjT_sm = np.where(TE_sm[:, k_sm] != 0)[0]  # neighbouring triangles

        v1_sm = E_sm[k_sm, 0]  # edge endpoint 1
        t1_sm = AdjT_sm[0]      # neighbouring triangle 1
        T1_sm = T_sm[AdjT_sm[0]]  # vertices of triangle 1
        v2_sm = E_sm[k_sm, 1]   # edge endpoint 2
        t2_sm = AdjT_sm[1]      # neighbouring triangle 2
        T2_sm = T_sm[AdjT_sm[1]]  # vertices of triangle 2

        # Locate the edge endpoints inside the triangles
        i1_sm = np.where(T1_sm == v1_sm)[0][0] + 1  # 1-based
        j1_sm = np.where(T2_sm == v1_sm)[0][0] + 1
        i2_sm = np.where(T1_sm == v2_sm)[0][0] + 1
        j2_sm = np.where(T2_sm == v2_sm)[0][0] + 1

        e1_sm = locate(np.array([[i1_sm, i2_sm]]), A_sm)[0]
        e2_sm = locate(np.array([[j1_sm, j2_sm]]), A_sm)[0]

        # Guarantee e1_sm <= 3 (orientation adjustment)
        if e1_sm > 3:
            e1_sm -= 3
            T1_sm, T2_sm = T2_sm.copy(), T1_sm.copy()
            e1_sm, e2_sm = e2_sm, e1_sm
            t1_sm, t2_sm = t2_sm, t1_sm
        else:
            e2_sm -= 3

        # Vertex of triangle 2 that is not on the edge
        mask = ~np.isin(T2_sm, [v1_sm, v2_sm])
        v4_sm = T2_sm[mask][0]
        V4_sm = V_sm[v4_sm - 1]  # 1-based → 0-based

        # Barycentric coordinates of v4 with respect to triangle 1
        result_bary = bary(V_sm[T1_sm[0] - 1], V_sm[T1_sm[1] - 1], V_sm[T1_sm[2] - 1],
                           np.array([V4_sm[0]]), np.array([V4_sm[1]]))
        lam1_sm = result_bary[0, 0]
        lam2_sm = result_bary[0, 1]
        lam3_sm = result_bary[0, 2]
        lambda_sm = np.array([lam1_sm, lam2_sm, lam3_sm])

        # Reorder the barycentric coordinates according to the edge direction
        if e1_sm == 2:
            lambda_sm = np.array([lambda_sm[1], lambda_sm[2], lambda_sm[0]])
        elif e1_sm == 3:
            lambda_sm = np.array([lambda_sm[0], lambda_sm[2], lambda_sm[1]])

        VarCT_sm = 0
        EqCt_sm = 0

        for k in range(r_sm + 1):
            lam_sm = ((sp_factorial(k) /
                       (sp_gamma(I_sm[k] + 1) * sp_gamma(J_sm[k] + 1) * sp_gamma(K_sm[k] + 1))) *
                      lambda_sm[0]**I_sm[k] * lambda_sm[1]**J_sm[k] * lambda_sm[2]**K_sm[k])

            T1mat_sm = np.atleast_2d(I1_sm_list[k][e1_sm - 1])  # e1_sm 1-based
            T2vector_sm = I2_sm_list[k][e2_sm - 1].ravel()     # e2_sm 1-based

            numeq_sm = T1mat_sm.shape[0]
            numVar_sm = (T1mat_sm.shape[1] + 1) * numeq_sm

            T1Values_sm = np.ones((T1mat_sm.shape[0], T1mat_sm.shape[1])) @ np.diag(lam_sm)

            eqnums_sm = (j_edge * Neq_sm + EqCt_sm +
                         np.arange(1, numeq_sm + 1)[:, None] @
                         np.ones((1, T1mat_sm.shape[1] + 1)))

            start = offset
            end = offset + numVar_sm
            # Column-major flattening is required here; numpy ravel defaults to row order (C order).
            # order='F' must be used, otherwise the Index1/Index2/values pairing is scrambled
            # and the non-zero positions of H are wrong throughout (this once gave H rank 405 against 384).
            Index1_sm[start:end] = eqnums_sm.ravel(order='F').astype(int)
            Index2_sm[start:end] = np.hstack([
                (t1_sm) * nbasis_sm + T1mat_sm.ravel(order='F'),  # 0-based t1_sm
                (t2_sm) * nbasis_sm + T2vector_sm
            ])
            values_sm[start:end] = np.hstack([
                T1Values_sm.ravel(order='F'),
                -np.ones(len(T2vector_sm))
            ])
            offset += numVar_sm
            VarCT_sm += numVar_sm
            EqCt_sm += numeq_sm

    H_sm = np.zeros((n_sm * Neq_sm, T_sm.shape[0] * nbasis_sm))
    valid_mask = (Index1_sm > 0) & (Index2_sm > 0)
    H_sm[Index1_sm[valid_mask] - 1, Index2_sm[valid_mask] - 1] = values_sm[valid_mask]

    return H_sm


# ==============================================================================
# Directional derivatives and energy matrices
# ==============================================================================

def tcord(v1_tc: np.ndarray, v2_tc: np.ndarray, v3_tc: np.ndarray,
          v_tc: np.ndarray) -> np.ndarray:
    """Return the barycentric coordinates of the direction vector v (relative to the origin)

    Parameters:
        v1_tc, v2_tc, v3_tc: triangle vertices
        v_tc: direction vector

    Returns:
        the barycentric coordinate differences of the direction vector
    """
    result1 = bary(v1_tc, v2_tc, v3_tc, np.array([v_tc[0]]), np.array([v_tc[1]]))
    result2 = bary(v1_tc, v2_tc, v3_tc, np.array([0.0]), np.array([0.0]))
    return result1 - result2


def build(d_bu: int) -> np.ndarray:
    """Construct the inner-product matrix of Bernstein polynomials

    Used for the local integrals of the energy (roughness penalty) matrix

    the roughness penalty inner product of the paper

    Parameters:
        d_bu: degree of the energy matrix (usually d-2)

    Returns:
        inner-product matrix (m x m)
    """
    result = indices(d_bu)
    I_bu = result[:, 0]
    J_bu = result[:, 1]
    K_bu = result[:, 2]
    m_bu = (d_bu + 1) * (d_bu + 2) // 2

    Mat_bu = np.zeros((m_bu, m_bu))
    for j in range(m_bu):
        for k in range(m_bu):
            Mat_bu[k, j] = (sp_comb(I_bu[j] + I_bu[k], I_bu[j]) *
                            sp_comb(J_bu[j] + J_bu[k], J_bu[j]) *
                            sp_comb(K_bu[j] + K_bu[k], K_bu[j]))

    Mat_bu = Mat_bu / (sp_comb(d_bu * 2, d_bu) * sp_comb(2 * d_bu + 2, 2))
    return Mat_bu


def dirder(Bc_di: np.ndarray, lam1_di: np.ndarray, lam2_di: np.ndarray,
           lam3_di: np.ndarray) -> np.ndarray:
    """Compute the directional derivative of Bernstein polynomial coefficients

    Dir(B) = d * deCasteljau_step(lam1, lam2, lam3, B)

    Parameters:
        Bc_di: Bernstein coefficient matrix
        lam1_di, lam2_di, lam3_di: barycentric coordinates of the direction

    Returns:
        derivative coefficient matrix
    """
    m_di = Bc_di.shape[0]
    d_di = int(np.round(degree(m_di)))
    DerBc_di = d_di * de_cast_step(lam1_di, lam2_di, lam3_di, Bc_di)
    return DerBc_di


def locEng(v1_lo: np.ndarray, v2_lo: np.ndarray, v3_lo: np.ndarray,
           Mat_lo: np.ndarray, d_lo: int, index_lo: int) -> np.ndarray:
    """Compute the local energy (roughness penalty) matrix of a single triangle

    the roughness penalty on a single triangle of the paper

    Parameters:
        v1_lo, v2_lo, v3_lo: triangle vertices
        Mat_lo: inner-product matrix (from build())
        d_lo: polynomial degree
        index_lo: energy type (1: thin-plate spline, 2: Laplace spline)

    Returns:
        local energy matrix (D x D)
    """
    D_lo = (d_lo + 1) * (d_lo + 2) // 2
    Id_lo = np.eye(D_lo)

    vx_lo = np.array([1.0, 0.0])
    vy_lo = np.array([0.0, 1.0])

    result = tcord(v1_lo, v2_lo, v3_lo, vx_lo)
    lam1x_lo, lam2x_lo, lam3x_lo = result[0, 0], result[0, 1], result[0, 2]
    result = tcord(v1_lo, v2_lo, v3_lo, vy_lo)
    lam1y_lo, lam2y_lo, lam3y_lo = result[0, 0], result[0, 1], result[0, 2]

    # First and second directional derivatives
    Dx_lo = dirder(Id_lo,
                   np.array([lam1x_lo]), np.array([lam2x_lo]), np.array([lam3x_lo]))
    Dxx_lo = dirder(np.atleast_2d(Dx_lo).T if Dx_lo.ndim == 1 else Dx_lo,
                    np.array([lam1x_lo]), np.array([lam2x_lo]), np.array([lam3x_lo]))
    Dxy_lo = dirder(np.atleast_2d(Dx_lo).T if Dx_lo.ndim == 1 else Dx_lo,
                    np.array([lam1y_lo]), np.array([lam2y_lo]), np.array([lam3y_lo]))
    Dy_lo = dirder(Id_lo,
                   np.array([lam1y_lo]), np.array([lam2y_lo]), np.array([lam3y_lo]))
    Dyy_lo = dirder(np.atleast_2d(Dy_lo).T if Dy_lo.ndim == 1 else Dy_lo,
                    np.array([lam1y_lo]), np.array([lam2y_lo]), np.array([lam3y_lo]))

    area = abs(triarea(v1_lo, v2_lo, v3_lo))

    if index_lo == 1:
        # Thin-plate spline energy: int (f_xx^2 + 2*f_xy^2 + f_yy^2)
        Dxx_m = np.atleast_2d(Dxx_lo)
        Dxy_m = np.atleast_2d(Dxy_lo)
        Dyy_m = np.atleast_2d(Dyy_lo)
        K3_lo = area * (Dxx_m.T @ Mat_lo @ Dxx_m +
                        2 * Dxy_m.T @ Mat_lo @ Dxy_m +
                        Dyy_m.T @ Mat_lo @ Dyy_m)
    else:  # index_lo == 2
        # Laplace spline energy: int (f_xx + f_yy)^2
        Dxx_m = np.atleast_2d(Dxx_lo)
        Dyy_m = np.atleast_2d(Dyy_lo)
        K3_lo = area * ((Dxx_m + Dyy_m).T @ Mat_lo @ (Dxx_m + Dyy_m))

    return K3_lo


def energy(V_e: np.ndarray, T_e: np.ndarray, d_e: int, index_e: int) -> np.ndarray:
    """Construct the roughness penalty matrix K

    Computes the energy (roughness penalty) matrix over the whole triangulation.
    Used for the penalty term of the basis construction.

    Corresponds to the spatial penalty matrix P = K of the paper

    Parameters:
        V_e: vertex coordinates (n_vertices, 2)
        T_e: triangle vertex indices (n_tri, 3), 1-based
        d_e: polynomial degree
        index_e: energy type (1: thin-plate spline, 2: Laplace spline)

    Returns:
        penalty matrix (n_tri * n_basis, n_tri * n_basis)
    """
    ntri_e = T_e.shape[0]
    D_e = (d_e + 1) * (d_e + 2) // 2
    Dsq_e = D_e * D_e
    Mat_e = build(d_e - 2)

    max_entries = ntri_e * Dsq_e
    Index1_e = np.zeros(max_entries, dtype=int)
    Index2_e = np.zeros(max_entries, dtype=int)
    S_e = np.zeros(max_entries)
    place_e = 0

    for k in range(ntri_e):
        tri_verts = T_e[k] - 1  # 1-based → 0-based
        LocK_e = locEng(V_e[tri_verts[0]], V_e[tri_verts[1]], V_e[tri_verts[2]],
                        Mat_e, d_e, index_e)

        # Extract the non-zero entries
        i_e, j_e = np.where(LocK_e != 0)
        s_e = LocK_e[i_e, j_e]
        L_e = len(i_e)

        Index1_e[place_e:place_e + L_e] = k * D_e + i_e
        Index2_e[place_e:place_e + L_e] = k * D_e + j_e
        S_e[place_e:place_e + L_e] = s_e
        place_e += L_e

    K_e = np.zeros((ntri_e * D_e, ntri_e * D_e))
    K_e[Index1_e[:place_e], Index2_e[:place_e]] = S_e[:place_e]

    return K_e


# ==============================================================================
# Triangulation refinement and repair
# ==============================================================================

def mkcc(V_mk: np.ndarray, T_mk: np.ndarray) -> np.ndarray:
    """Make every triangle counter-clockwise

    If the area of a triangle is negative (clockwise), its last two vertices are swapped to make it counter-clockwise

    Parameters:
        V_mk: vertex coordinates
        T_mk: triangle vertex indices (1-based)

    Returns:
        the corrected triangle indices
    """
    T_mk = T_mk.copy()
    m_mk = T_mk.shape[0]
    for j in range(m_mk):
        area = triarea(V_mk[T_mk[j, 0] - 1],
                       V_mk[T_mk[j, 1] - 1],
                       V_mk[T_mk[j, 2] - 1])
        if area < 0:
            T_mk[j] = [T_mk[j, 0], T_mk[j, 2], T_mk[j, 1]]
    return T_mk


def refine(V0_re: np.ndarray, T0_re: np.ndarray, index_re, type_re: str) -> tuple:
    """Refine a triangulation

    Two refinement types are supported:
    - "four": split each triangle into 4 sub-triangles (joining the edge midpoints)
    - "three": split each triangle into 3 sub-triangles (joining the centroid to each vertex)

    Parameters:
        V0_re: original vertices
        T0_re: original triangle indices (1-based)
        index_re: indices of the triangles to refine, "total" means all of them
        type_re: refinement type ("four" or "three")

    Returns:
        (V1_re, T1_re): the refined vertices and triangles
    """
    if isinstance(index_re, str) and index_re == "total":
        index_re = np.arange(T0_re.shape[0])

    V1_re = V0_re.copy()
    T1_re = T0_re.copy()
    n_re = V0_re.shape[0]

    if type_re == "four":
        for j in index_re:
            J_re = T0_re[j]
            x1_re, y1_re = V0_re[J_re[0] - 1]
            x2_re, y2_re = V0_re[J_re[1] - 1]
            x3_re, y3_re = V0_re[J_re[2] - 1]
            x12_re, y12_re = (x1_re + x2_re) / 2, (y1_re + y2_re) / 2
            x13_re, y13_re = (x1_re + x3_re) / 2, (y1_re + y3_re) / 2
            x23_re, y23_re = (x2_re + x3_re) / 2, (y2_re + y3_re) / 2

            # Look up or add the midpoint
            place12 = np.where((np.abs(V1_re[:, 0] - x12_re) < 1e-15) &
                               (np.abs(V1_re[:, 1] - y12_re) < 1e-15))[0]
            place13 = np.where((np.abs(V1_re[:, 0] - x13_re) < 1e-15) &
                               (np.abs(V1_re[:, 1] - y13_re) < 1e-15))[0]
            place23 = np.where((np.abs(V1_re[:, 0] - x23_re) < 1e-15) &
                               (np.abs(V1_re[:, 1] - y23_re) < 1e-15))[0]

            if len(place12) == 0:
                V1_re = np.vstack([V1_re, [x12_re, y12_re]])
                place12 = np.array([V1_re.shape[0] - 1])
            if len(place13) == 0:
                V1_re = np.vstack([V1_re, [x13_re, y13_re]])
                place13 = np.array([V1_re.shape[0] - 1])
            if len(place23) == 0:
                V1_re = np.vstack([V1_re, [x23_re, y23_re]])
                place23 = np.array([V1_re.shape[0] - 1])

            p12 = place12[0] + 1  # convert to 1-based
            p13 = place13[0] + 1
            p23 = place23[0] + 1

            T1_re = np.vstack([T1_re,
                               [J_re[0], p12, p13],
                               [p12, p13, p23],
                               [J_re[1], p12, p23],
                               [J_re[2], p13, p23]])

    elif type_re == "three":
        for j in index_re:
            J_re = T0_re[j]
            x1_re, y1_re = V0_re[J_re[0] - 1]
            x2_re, y2_re = V0_re[J_re[1] - 1]
            x3_re, y3_re = V0_re[J_re[2] - 1]
            x4_re = (x1_re + x2_re + x3_re) / 3
            y4_re = (y1_re + y2_re + y3_re) / 3

            place = np.where((np.abs(V1_re[:, 0] - x4_re) < 1e-15) &
                             (np.abs(V1_re[:, 1] - y4_re) < 1e-15))[0]
            if len(place) == 0:
                V1_re = np.vstack([V1_re, [x4_re, y4_re]])
                place = np.array([V1_re.shape[0] - 1])

            p = place[0] + 1  # 1-based
            T1_re = np.vstack([T1_re,
                               [J_re[0], J_re[1], p],
                               [J_re[1], J_re[2], p],
                               [J_re[2], J_re[0], p]])

    # Remove the old triangles that were refined
    T1_re = np.delete(T1_re, index_re, axis=0)
    T1_re = mkcc(V1_re, T1_re)
    return V1_re, T1_re


# ==============================================================================
# Monte Carlo integration and sampling helpers
# ==============================================================================

def emp_area(fsb, n_area: int, seed: int = 20130425) -> float:
    """Estimate the area of a region with Monte Carlo

    Parameters:
        fsb: boundary object (holding $x, $y)
        n_area: number of random sample points
        seed: random seed

    Returns:
        the estimated area
    """
    lowlim = 100 * np.finfo(float).eps
    rng = np.random.RandomState(seed)

    fsb_x_lb = np.min(fsb[0]['x']) - lowlim
    fsb_x_ub = np.max(fsb[0]['x']) + lowlim
    fsb_y_lb = np.min(fsb[0]['y']) - lowlim
    fsb_y_ub = np.max(fsb[0]['y']) + lowlim

    x = rng.uniform(fsb_x_lb, fsb_x_ub, n_area)
    y = rng.uniform(fsb_y_lb, fsb_y_ub, n_area)

    # inSide needs a boundary object -- a simple implementation is used here
    # Note: a complete point-in-region test needs the boundary object, so ray casting replaces it here
    n_inside = _points_in_boundary(x, y, fsb)
    return n_inside / n_area * ((fsb_x_ub - fsb_x_lb) * (fsb_y_ub - fsb_y_lb))


def _points_in_boundary(x: np.ndarray, y: np.ndarray, fsb) -> int:
    """Decide by ray casting whether a point lies inside the boundary (a simplified inSide)"""
    # Use the first ring of the boundary polygon
    boundary = fsb[0]
    bx, by = boundary['x'], boundary['y']
    n_inside = 0
    for xi, yi in zip(np.atleast_1d(x), np.atleast_1d(y)):
        if _point_in_polygon(xi, yi, bx, by):
            n_inside += 1
    return n_inside


def _point_in_polygon(x: float, y: float, poly_x: np.ndarray, poly_y: np.ndarray) -> bool:
    """Decide by ray casting whether a point lies inside a polygon"""
    n = len(poly_x)
    inside = False
    j = n - 1
    for i in range(n):
        if ((poly_y[i] > y) != (poly_y[j] > y)) and \
           (x < (poly_x[j] - poly_x[i]) * (y - poly_y[i]) / (poly_y[j] - poly_y[i]) + poly_x[i]):
            inside = not inside
        j = i
    return inside


# ==============================================================================
# Module tests
# ==============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("triangulation.py Unit Tests")
    print("=" * 60)

    # A simple triangulation: the unit square split into 2 triangles
    V_test = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    T_test = np.array([[1, 2, 3], [2, 4, 3]])

    # 1. triarea
    print("\n1. triarea():")
    a = triarea(V_test[0], V_test[1], V_test[2])
    print(f"   Triangle (0,0),(1,0),(0,1) area = {a:.4f} (expected 0.5)")
    assert abs(a - 0.5) < 1e-10
    print("   [OK]")

    # 2. tdata
    print("\n2. tdata():")
    Edges, TE, TV, EV = tdata(V_test, T_test)
    print(f"   Edges:\n{Edges}")
    print(f"   TE shape: {TE.shape}")
    print(f"   TV shape: {TV.shape}")
    print(f"   EV shape: {EV.shape}")
    assert Edges.shape[1] == 2
    print("   [OK]")

    # 3. mkcc
    print("\n3. mkcc():")
    T_ccw = mkcc(V_test, T_test)
    print(f"   T_ccw: {T_ccw}")
    print("   [OK]")

    # 4. flip
    print("\n4. flip():")
    M = np.array([[1, 2], [3, 4], [5, 6]])
    Mf = flip(M)
    print(f"   Original:\n{M}")
    print(f"   Flipped:\n{Mf}")
    assert np.allclose(Mf[0], [5, 6])
    print("   [OK]")

    # 5. build()
    print("\n5. build(1):")
    M_build = build(1)  # d-2 = 1 → d=1, m=3
    print(f"   Inner product matrix (3x3):\n{M_build}")
    assert M_build.shape == (3, 3)
    print("   [OK]")

    # 6. tcord + dirder
    print("\n6. tcord() + dirder():")
    v1 = np.array([0.0, 0.0])
    v2 = np.array([1.0, 0.0])
    v3 = np.array([0.0, 1.0])
    tc = tcord(v1, v2, v3, np.array([1.0, 0.0]))
    print(f"   tcord for (1,0): {tc}")
    print("   [OK]")

    # 7. energy() - small test
    print("\n7. energy() with d=2, index=1:")
    K = energy(V_test, T_test, 2, 1)
    print(f"   Energy matrix shape: {K.shape}")
    # d=2, nbasis per tri = 6, 2 triangles → 12x12
    assert K.shape == (12, 12)
    print("   [OK]")

    # 8. smoothness() - small test
    print("\n8. smoothness() with d=2, r=1:")
    H = smoothness(V_test, T_test, 2, 1)
    print(f"   Smoothness matrix shape: {H.shape}")
    # nr_tri * nbasis_per_tri columns = 2 * 6 = 12
    assert H.shape[1] == 12
    print("   [OK]")

    # 9. refine()
    print("\n9. refine() type='four':")
    Vr, Tr = refine(V_test, T_test, "total", "four")
    print(f"   Refined: {Vr.shape[0]} vertices, {Tr.shape[0]} triangles")
    assert Tr.shape[0] > T_test.shape[0]
    print("   [OK]")

    print("\n" + "=" * 60)
    print("All tests passed!")
    print("=" * 60)
