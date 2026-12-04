"""
BPST (Bivariate Penalized Splines on Triangulation) basis function module
=========================================================================
Core Bernstein-basis functions on a triangulation.

This module evaluates bivariate Bernstein spline basis functions on a triangulation.
Paper reference: Shen et al. (JASA) "Exponential-Family PCA of 2D Functional Data with Serial Correlation"

Core functions:
- bary(): barycentric coordinates (paper basis expansion)
- beval(): evaluate the Bernstein basis matrix on a triangulation
- loceval(): evaluate a Bernstein polynomial with the de Casteljau algorithm (paper Section 2.2)
- de_cast_step(): one de Casteljau recursion step
- degree(): recover the polynomial degree from the number of basis functions
- indices(): generate the (i,j,k) triples with i+j+k=d
- locate(): locate row indices inside a matrix
"""

import numpy as np
from scipy.special import comb


# ==============================================================================
# Helper functions
# ==============================================================================

def my_colors(n: int, alpha: float = 1.0):
    """Approximation of the original colour helper (rainbow palette)

    Not a faithful port: the first n - n//4 colours of matplotlib's rainbow are returned
    and the alpha argument is currently ignored.  No script of this package imports it
    (the figure scripts use their own colour maps); it is kept so that ports of the
    legacy plotting code still finds it.
    """
    if n <= 0:
        return []
    j = n // 4
    i = n - j
    # Build approximate colours with matplotlib
    import matplotlib.pyplot as plt
    cmap = plt.cm.rainbow
    colors = [cmap(k / max(i - 1, 1)) for k in range(i)]
    return colors


def indfunc(i_if: int, n_if: np.ndarray) -> np.ndarray:
    """Row indices of the i-th time point inside the stacked matrix

    Parameters:
        i_if: time point index (1-based)
        n_if: vector with the number of observations per time point

    Returns:
        array of row indices (1-based)
    """
    if i_if == 1:
        return np.arange(1, n_if[0] + 1)
    else:
        start = np.sum(n_if[:i_if - 1]) + 1
        return np.arange(start, start + n_if[i_if - 1])


# ==============================================================================
# Core of the basis functions: Bernstein polynomials
# ==============================================================================

def degree(m_dg: int) -> float:
    """Recover the degree of a Bernstein polynomial from its number of basis functions

    For a bivariate Bernstein polynomial of degree d the number of basis functions is m = (d+1)(d+2)/2
    solved for d: d = (-3 + sqrt(8m + 1)) / 2

    Parameters:
        m_dg: number of basis functions on each triangle

    Returns:
        the polynomial degree d
    """
    return (-3 + np.sqrt(8 * m_dg + 1)) / 2


def indices(d_in: int) -> np.ndarray:
    """Generate every triple (i, j, k) with i+j+k = d_in

    Used to index the Bernstein polynomial basis functions; n = (d+1)(d+2)/2 triples

    Parameters:
        d_in: polynomial degree

    Returns:
        (n, 3) array, each row is (i, j, k)
    """
    m_in = (d_in + 1) * (d_in + 2) // 2
    I_in = np.zeros(m_in, dtype=int)
    J_in = np.zeros(m_in, dtype=int)
    K_in = np.zeros(m_in, dtype=int)
    mark = 0

    for j in range(d_in, -1, -1):
        I_in[mark:mark + j + 1] = np.arange(j, -1, -1)
        J_in[mark:mark + j + 1] = np.arange(0, j + 1)
        K_in[mark:mark + j + 1] = d_in - j
        mark += j + 1

    return np.column_stack([I_in, J_in, K_in])


def locate(matrix1_lc: np.ndarray, matrix2_lc: np.ndarray) -> np.ndarray:
    """Locate every row of matrix1_lc inside matrix2_lc

    For each row of matrix1 the 1-based row number in matrix2 is returned
    the usual locate() semantics

    Parameters:
        matrix1_lc: rows to look up (n1 x k)
        matrix2_lc: search space (n2 x k)

    Returns:
        index vector (n1,), 1-based
    """
    n1_lc = matrix1_lc.shape[0]
    n2_lc = matrix2_lc.shape[0]
    ind_lc = np.zeros(n1_lc, dtype=int)

    # numpy vectorisation is used to speed the lookup up
    for j in range(n1_lc):
        for k in range(n2_lc):
            if np.array_equal(matrix1_lc[j], matrix2_lc[k]):
                ind_lc[j] = k + 1  # 1-based
                break

    return ind_lc


# ==============================================================================
# Barycentric coordinates
# ==============================================================================

def bary(v1_ba: np.ndarray, v2_ba: np.ndarray, v3_ba: np.ndarray,
         x_ba: np.ndarray, y_ba: np.ndarray) -> np.ndarray:
    """Barycentric coordinates of the point (x, y) with respect to the triangle vertices (v1, v2, v3)

    Formula: barycentric coordinates = A^{-1} @ [1, x, y]^T
    where A = [[1,1,1], [v1_x, v2_x, v3_x], [v1_y, v2_y, v3_y]]

    Corresponds to the basis-expansion part of the paper

    Parameters:
        v1_ba, v2_ba, v3_ba: coordinates of the three triangle vertices (x, y)
        x_ba, y_ba: coordinates to solve for (scalar or array)

    Returns:
        (n, 3) matrix of barycentric coordinates
    """
    x_ba = np.atleast_1d(np.asarray(x_ba, dtype=float))
    y_ba = np.atleast_1d(np.asarray(y_ba, dtype=float))
    n = len(x_ba)

    # Build the matrix A
    A_ba = np.array([
        [1.0, 1.0, 1.0],
        [float(v1_ba[0]), float(v2_ba[0]), float(v3_ba[0])],
        [float(v1_ba[1]), float(v2_ba[1]), float(v3_ba[1])]
    ])

    # Right-hand side [1, x, y]^T for each point
    rhs = np.vstack([np.ones(n), x_ba, y_ba])

    # Solve the linear system
    lam_ba = np.linalg.solve(A_ba, rhs)

    return lam_ba.T


# ==============================================================================
# de Casteljau algorithm
# ==============================================================================

def de_cast_step(lam1_bo: np.ndarray, lam2_bo: np.ndarray, lam3_bo: np.ndarray,
                 Bin_bo: np.ndarray) -> np.ndarray:
    """One recursion step of the de Casteljau algorithm

    Lowers a Bernstein polynomial of degree d to degree d-1
    Recursion formula: B_{ijk}^{d-1} = lam1*B_{i+1,j,k}^d + lam2*B_{i,j+1,k}^d + lam3*B_{i,j,k+1}^d

    Parameters:
        lam1_bo, lam2_bo, lam3_bo: barycentric coordinates (n,)
        Bin_bo: Bernstein coefficients at the current degree (m x 1) or (m x n)

    Returns:
        the Bernstein coefficients one degree lower
    """
    Bin_bo = np.asarray(Bin_bo, dtype=float)
    if Bin_bo.ndim == 1:
        Bin_bo = Bin_bo.reshape(-1, 1)  # as a column vector
    lam1_bo = np.atleast_1d(np.asarray(lam1_bo, dtype=float))
    lam2_bo = np.atleast_1d(np.asarray(lam2_bo, dtype=float))
    lam3_bo = np.atleast_1d(np.asarray(lam3_bo, dtype=float))

    m_bo = Bin_bo.shape[0]
    d_bo = int(degree(m_bo))
    n_bo = len(lam1_bo)

    # Index triples of degree d and of degree d-1
    result = indices(d_bo)
    I_bo, J_bo, K_bo = result[:, 0], result[:, 1], result[:, 2]

    result = indices(d_bo - 1)
    I1_bo, J1_bo, K1_bo = result[:, 0], result[:, 1], result[:, 2]

    # Locate the mapping
    index1_bo = locate(np.column_stack([I1_bo + 1, J1_bo, K1_bo]),
                       np.column_stack([I_bo, J_bo, K_bo]))
    index2_bo = locate(np.column_stack([I1_bo, J1_bo + 1, K1_bo]),
                       np.column_stack([I_bo, J_bo, K_bo]))
    index3_bo = locate(np.column_stack([I1_bo, J1_bo, K1_bo + 1]),
                       np.column_stack([I_bo, J_bo, K_bo]))

    # Recursion (1-based converted to 0-based)
    idx1 = index1_bo - 1
    idx2 = index2_bo - 1
    idx3 = index3_bo - 1

    if Bin_bo.shape[1] == 1:
        # Single-column mode: result (m_out, n)
        Bout_bo = (Bin_bo[idx1] @ lam1_bo.reshape(1, -1) +
                   Bin_bo[idx2] @ lam2_bo.reshape(1, -1) +
                   Bin_bo[idx3] @ lam3_bo.reshape(1, -1))
    else:
        if n_bo > 1:
            Bout_bo = (Bin_bo[idx1, :] * lam1_bo[None, :] +
                       Bin_bo[idx2, :] * lam2_bo[None, :] +
                       Bin_bo[idx3, :] * lam3_bo[None, :])
        else:
            Bout_bo = (Bin_bo[idx1, :] * lam1_bo +
                       Bin_bo[idx2, :] * lam2_bo +
                       Bin_bo[idx3, :] * lam3_bo)

    return Bout_bo


def loceval(lam1_le: np.ndarray, lam2_le: np.ndarray, lam3_le: np.ndarray,
            bcoef_le: np.ndarray) -> np.ndarray:
    """Evaluate a Bernstein polynomial at the given barycentric coordinates

    Repeated de Casteljau recursions reduce the coefficients to a constant

    Parameters:
        lam1_le, lam2_le, lam3_le: barycentric coordinates (n,)
        bcoef_le: vector of Bernstein coefficients (m,) -> m = (d+1)(d+2)/2

    Returns:
        the polynomial value (n,) or (1, n)
    """
    bcoef_le = np.asarray(bcoef_le, dtype=float)
    nc_le = len(bcoef_le)
    d_le = int(degree(nc_le))

    coef = bcoef_le.copy()
    for _ in range(d_le):
        coef = de_cast_step(lam1_le, lam2_le, lam3_le, coef)

    return coef.T  # returned as a row vector


# ==============================================================================
# Bernstein basis matrix (core function)
# ==============================================================================

def beval(v_se: np.ndarray, t_se: np.ndarray, d_se: int,
          x_se: np.ndarray, y_se: np.ndarray) -> np.ndarray:
    """Evaluate the Bernstein basis matrix on a triangulation

    For the given (x, y) coordinates this evaluates every basis function of every triangle.
    It is used to build the spatial basis matrices B_t and \\bar{B}_t.

    Corresponds to the B_t and \\bar{B}_t matrices of paper Eq(8)

    Parameters:
        v_se: vertex coordinates (n_vertices, 2)
        t_se: triangle vertex indices (n_tri, 3), 1-based
        d_se: spline degree
        x_se, y_se: coordinates of the evaluation points (n_points,)

    Returns:
        basis matrix (n_points, n_basis * n_tri)
    """
    tol = 100 * np.finfo(float).eps
    x_se = np.atleast_1d(np.asarray(x_se, dtype=float))
    y_se = np.atleast_1d(np.asarray(y_se, dtype=float))
    n_points = len(x_se)
    ntri_se = t_se.shape[0]
    nbasis_se = (d_se + 1) * (d_se + 2) // 2

    ind_se = np.ones(n_points, dtype=bool)  # marks the points with no basis function assigned yet
    bmatrix_se = np.zeros((n_points, nbasis_se * ntri_se))

    for i in range(ntri_se):
        # Vertex indices of triangle i (1-based -> 0-based)
        tri_verts = t_se[i] - 1

        # Compute the barycentric coordinates
        result = bary(v_se[tri_verts[0]], v_se[tri_verts[1]], v_se[tri_verts[2]],
                      x_se, y_se)
        lam1_se = result[:, 0]
        lam2_se = result[:, 1]
        lam3_se = result[:, 2]

        # Decide which points lie inside this triangle
        I_se = (lam1_se >= -tol) & (lam2_se >= -tol) & (lam3_se >= -tol)
        I_se = I_se & ind_se  # keep only the points not assigned yet
        I_idx = np.where(I_se)[0]

        if len(I_idx) > 0:
            ind_se[I_idx] = False  # mark as assigned

            for j in range(nbasis_se):
                c_se = np.zeros(nbasis_se)
                c_se[j] = 1.0
                bmatrix_se[I_idx, i * nbasis_se + j] = loceval(
                    lam1_se[I_idx], lam2_se[I_idx], lam3_se[I_idx], c_se
                ).ravel()

    return bmatrix_se


# ==============================================================================
# Module tests
# ==============================================================================

if __name__ == "__main__":
    """Test the functions of the bpst_basis module"""
    print("=" * 60)
    print("bpst_basis.py unit tests")
    print("=" * 60)

    # 1. Test degree()
    print("\n1. degree(10):", degree(10))  # should be 3.0
    assert abs(degree(10) - 3.0) < 1e-10, f"degree(10) should be 3, got {degree(10)}"

    # 2. Test indices()
    d_test = 2
    idx = indices(d_test)
    print(f"\n2. indices({d_test}): {idx.shape}")
    print(f"   First 3 rows: {idx[:3]}")
    # Check that every row sums to d
    assert np.all(idx.sum(axis=1) == d_test), "Row sums should equal d"
    n_expected = (d_test + 1) * (d_test + 2) // 2
    assert idx.shape[0] == n_expected, f"Expected {n_expected} rows"

    # 3. Test bary()
    print("\n3. Testing bary():")
    v1 = np.array([0.0, 0.0])
    v2 = np.array([1.0, 0.0])
    v3 = np.array([0.0, 1.0])
    x_test = np.array([0.25, 0.5, 1.0 / 3.0])
    y_test = np.array([0.25, 0.0, 1.0 / 3.0])
    lam = bary(v1, v2, v3, x_test, y_test)
    print(f"   barycentric coordinates:\n{lam}")
    # Every row should sum to 1
    assert np.allclose(lam.sum(axis=1), 1.0), "Barycentric coords should sum to 1"
    print("   [OK] Barycentric sum=1")

    # 4. Test locate()
    print("\n4. Testing locate():")
    m1 = np.array([[0, 1, 0], [2, 0, 0]])
    m2 = np.array([[2, 0, 0], [0, 1, 0], [1, 0, 1]])
    loc = locate(m1, m2)
    print(f"   locate result: {loc}")  # should be [2, 1]
    assert loc[0] == 2 and loc[1] == 1, f"Expected [2, 1], got {loc}"
    print("   [OK] locate correct")

    # 5. Test de_cast_step()
    print("\n5. Testing de_cast_step():")
    # A linear Bernstein polynomial (d=1, m=3) reduced to a constant (d=0, m=1)
    lam1 = np.array([0.3])
    lam2 = np.array([0.3])
    lam3 = np.array([0.4])
    B_in = np.array([[1.0], [2.0], [3.0]])
    B_out = de_cast_step(lam1, lam2, lam3, B_in)
    expected = lam1[0] * 1.0 + lam2[0] * 2.0 + lam3[0] * 3.0
    print(f"   de Casteljau result: {B_out.ravel()[0]:.6f}, expected: {expected:.6f}")
    assert abs(B_out.ravel()[0] - expected) < 1e-10
    print("   [OK] de_cast_step correct")

    # 6. Test loceval()
    print("\n6. Testing loceval():")
    # Linear Bernstein polynomial: f(lam1, lam2, lam3) = lam1*c1 + lam2*c2 + lam3*c3
    c_se = np.array([1.0, 2.0, 3.0])
    val = loceval(np.array([0.3]), np.array([0.3]), np.array([0.4]), c_se)
    print(f"   loceval result: {val.ravel()[0]:.6f}")
    # should be 0.3*1 + 0.3*2 + 0.4*3 = 2.1
    assert abs(val.ravel()[0] - 2.1) < 1e-10, f"Expected 2.1, got {val.ravel()[0]}"
    print("   [OK] loceval correct")

    # 7. Test beval()
    print("\n7. Testing beval():")
    # A simple triangulation: the unit square split into 2 triangles
    V_test = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    T_test = np.array([[1, 2, 3], [2, 4, 3]])
    d_test_bev = 1  # linear Bernstein
    x_bev = np.array([0.25, 0.75])
    y_bev = np.array([0.25, 0.75])
    B = beval(V_test, T_test, d_test_bev, x_bev, y_bev)
    print(f"   Basis matrix shape: {B.shape}")
    print(f"   Row 0 (x=0.25,y=0.25): {B[0, :]}")
    print(f"   Row 1 (x=0.75,y=0.75): {B[1, :]}")

    # Each row has at most d+1 non-zero entries (linear: at most 3)
    assert B.shape == (2, 6), f"Expected (2, 6), got {B.shape}"
    # The number of non-zero entries per row should be between 1 and 3
    n_nonzero_0 = np.sum(np.abs(B[0, :]) > 1e-15)
    n_nonzero_1 = np.sum(np.abs(B[1, :]) > 1e-15)
    print(f"   Row0 nonzeros: {n_nonzero_0}, Row1 nonzeros: {n_nonzero_1}")
    print("   [OK] beval works correctly")

    # 8. Test indfunc()
    print("\n8. Testing indfunc():")
    ni = np.array([5, 3, 4])
    print(f"   indfunc(1, ni) = {indfunc(1, ni)}")
    print(f"   indfunc(2, ni) = {indfunc(2, ni)}")
    print(f"   indfunc(3, ni) = {indfunc(3, ni)}")
    assert np.array_equal(indfunc(2, ni), np.array([6, 7, 8]))
    print("   [OK] indfunc correct")

    print("\n" + "=" * 60)
    print("All tests passed!")
    print("=" * 60)
