"""
Basis function construction pipeline module
===========================================
Combines the BPST spatial basis functions with the Fourier/B-spline temporal basis functions.

Contains:
- Spatial basis construction pipeline: smoothness -> QR -> orthonormalisation -> basis matrix -> penalty matrix
- Temporal basis functions: Fourier (sin/cos) and B-spline
- Orthonormalisation helpers

Paper reference: the basis expansions of Shen et al. (JASA) Eq(7)-(8)
"""

import numpy as np
from scipy.linalg import qr, null_space
from scipy.interpolate import BSpline
import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bpst_basis import beval
from triangulation import smoothness, energy


# ==============================================================================
# Orthonormalisation helpers
# ==============================================================================

def orthonormalize(X: np.ndarray) -> np.ndarray:
    """Orthonormalise the columns of a matrix by QR decomposition

    Parameters:
        X: input matrix (n x p)

    Returns:
        the orthonormalised matrix (n x p) satisfying Q^T @ Q = I_p
    """
    Q, _ = np.linalg.qr(X)
    return Q


def construct_spatial_basis(V: np.ndarray, T: np.ndarray, d: int, r: int,
                            stations: np.ndarray) -> dict:
    """Construct the spatial Bernstein polynomial basis functions (full pipeline)

    Pipeline of the spatial basis construction:
    1. build the smoothness constraint matrix H
    2. QR-decompose H^T to obtain the null space
    3. QR-orthonormalise the null space
    4. evaluate the basis functions at the observation points
    5. build the penalty matrix
    6. final orthonormalisation

    Paper Eq(7): \\|\\theta_b\\|^2 = 1 and \\Theta^T\\Theta = I_J

    Parameters:
        V: triangulation vertices (n_vertices, 2)
        T: triangle vertex indices (n_tri, 3), 1-based
        d: polynomial degree (usually d=3)
        r: smoothness order (usually r=1)
        stations: observation point coordinates (n_obs, 2)

    Returns:
        dict with:
        - B: raw basis matrix (n_obs, n_basis_raw)
        - basis: normalised basis matrix (n_obs, n_basis_reduced); its columns
          are orthogonal but NOT unit norm -- basis^T basis = (n_obs / domain_area) * I
          (the ortho = R_z^-1 * sqrt(n/area) convention of step 3), not the identity
        - P: penalty matrix (n_basis_reduced, n_basis_reduced)
        - Q2: null space of the smoothness constraints
        - omat: overall evaluation matrix (n_obs, n_basis_reduced)
    """
    ntri = T.shape[0]
    nbasis_per_tri = (d + 1) * (d + 2) // 2
    nbasis_raw = ntri * nbasis_per_tri

    x_se = stations[:, 0]
    y_se = stations[:, 1]

    # Step 1: smoothness constraint matrix H
    H = smoothness(V, T, d, r)

    # Step 2: QR-decompose H^T and take the null space Q2 (numerical rank)
    # Column-pivoted QR is required: only pivoting sorts the diagonal of the triangular factor in descending order,
    # which is what makes Q[:, rank:] the true null space of H. np.linalg.qr does not pivot, so for a rank-deficient H it
    # cannot separate the null space (it once produced ||H@Q2||~1.7 instead of ~0, and the basis column space matched on only 71/96).
    Q_full, R_full, _ = qr(H.T, mode='full', pivoting=True)
    R_diag = np.abs(np.diag(R_full))
    numerical_rank = int(np.sum(R_diag > 1e-10 * np.max(R_diag)))
    Q2 = Q_full[:, numerical_rank:]

    if Q2.shape[1] == 0:
        raise ValueError(f"No basis functions remain after smoothness constraints. "
                         f"Try increasing degree d (current d={d}) or reducing r (current r={r}). "
                         f"nbasis_raw={nbasis_raw}, n_constraints={numerical_rank}")

    # Step 3: Monte Carlo L2 orthonormalisation
    #   Z = B @ Q2 → QR(Z) → ortho = R_z^{-1} * sqrt(n/area) → omat → basis
    B = beval(V, T, d, x_se, y_se)

    from triangulation import triarea
    domain_area = abs(sum(
        triarea(V[T[i, 0] - 1], V[T[i, 1] - 1], V[T[i, 2] - 1])
        for i in range(T.shape[0])))

    Z = B @ Q2
    # Pivoting QR is used for numerical stability
    Q_z, R_z, piv = qr(Z, mode='economic', pivoting=True)
    R_diag_z = np.abs(np.diag(R_z))
    effective_rank = int(np.sum(R_diag_z > 1e-10 * np.max(R_diag_z)))

    # Key point: scipy pivoted QR satisfies Z[:, piv]=Q_z@R_z. For basis=B@omat to be orthonormal
    # (basis=Q_z*c) we need omat=Q2[:, piv]@R_z^{-1}, i.e. Q2 is always reordered by piv.
    # The reordering is required with or without truncation -- the full-rank branch once missed it, so basis=Z@R_z^{-1}
    # was not orthonormal (off-diagonal Gram ~587 instead of ~0) and did not match the expected orthonormal basis.
    keep = piv[:effective_rank]
    Q2 = Q2[:, keep]
    R_z = R_z[:effective_rank, :effective_rank]
    n_basis = effective_rank

    # Numerical safety: R_z can be close to singular, so lstsq is used as a fallback
    try:
        ortho = np.linalg.solve(R_z, np.eye(n_basis)) * np.sqrt(B.shape[0] / domain_area)
    except np.linalg.LinAlgError:
        ortho = np.linalg.lstsq(R_z, np.eye(n_basis), rcond=None)[0] * np.sqrt(B.shape[0] / domain_area)
    omat = Q2 @ ortho
    basis = B @ omat

    # Step 4: penalty matrix P = omat^T @ K @ omat
    K = energy(V, T, d, 1)
    P = omat.T @ K @ omat

    # Numerical normalisation: scale P to O(1) so the penalty parameter lambda is meaningful across scales
    # the median of the diagonal entries is used as the normalising factor
    P_diag_med = np.median(np.abs(np.diag(P)))
    if P_diag_med > 1e-8:
        P = P / P_diag_med

    return {
        'B': B, 'basis': basis, 'P': P, 'Q2': Q2, 'omat': omat,
        'n_basis': n_basis, 'nbasis_raw': nbasis_raw, 'nbasis_per_tri': nbasis_per_tri,
    }


# ==============================================================================
# Temporal basis functions
# ==============================================================================

def fourier_basis(t: np.ndarray, nbasis: int, period: float = 12.0) -> np.ndarray:
    """Construct the Fourier temporal basis matrix

    phi_1(t) = 1
    phi_{2k}(t) = sin(2*pi*k*t/period),  k = 1,...,K
    phi_{2k+1}(t) = cos(2*pi*k*t/period), k = 1,...,K

    where nbasis = 2*K + 1 (constant term included)

    Parameters:
        t: time points (n_times,)
        nbasis: number of basis functions (odd, >= 1)
        period: period

    Returns:
        basis matrix (n_times, nbasis)
    """
    t = np.atleast_1d(np.asarray(t, dtype=float))
    n = len(t)
    K = (nbasis - 1) // 2

    basis = np.ones((n, nbasis))
    omega = 2 * np.pi / period

    for k in range(1, K + 1):
        basis[:, 2 * k - 1] = np.sin(omega * k * t)
        basis[:, 2 * k] = np.cos(omega * k * t)

    return basis


def fourier_penalty(nbasis: int, period: float = 12.0) -> np.ndarray:
    """Construct the roughness penalty matrix of the Fourier basis

    The penalty matrix is diagonal:
    diag(0, (2*pi*k/period)^4, (2*pi*k/period)^4, ...)

    Second-difference-style roughness penalty on the Fourier coefficients.

    Parameters:
        nbasis: number of basis functions
        period: period

    Returns:
        penalty matrix (nbasis, nbasis)
    """
    K = (nbasis - 1) // 2
    P = np.zeros((nbasis, nbasis))
    omega = 2 * np.pi / period

    for k in range(1, K + 1):
        penalty = (omega * k) ** 4
        P[2 * k - 1, 2 * k - 1] = penalty
        P[2 * k, 2 * k] = penalty

    return P


def center_basis(basis: np.ndarray) -> np.ndarray:
    """Centre the basis matrix (subtract the column mean)

    Mirrors the centring constraint of paper Eq(4)-(5):
    \\int_\\Omega \\mu = \\int_1^T \\nu = 0

    Parameters:
        basis: basis matrix (n x p)

    Returns:
        the centred basis matrix
    """
    return basis - basis.mean(axis=0)


def construct_temporal_basis(t: np.ndarray, nbasis_fourier: int = 11,
                             period: float = 12.0) -> dict:
    """Construct the complete temporal basis (Fourier + centring)

    Parameters:
        t: time points (n_times,)
        nbasis_fourier: number of Fourier basis functions
        period: period

    Returns:
        dict with:
        - basis: centred Fourier basis
        - Pt: penalty matrix
        - n_basis: number of basis functions
        - raw_basis: the uncentred basis
    """
    fbasis = fourier_basis(t, nbasis_fourier, period)
    cfbasis = center_basis(fbasis)
    Pt = fourier_penalty(nbasis_fourier, period)

    return {
        'basis': cfbasis,
        'Pt': Pt,
        'n_basis': nbasis_fourier,
        'raw_basis': fbasis,
    }


# ==============================================================================
# PC basis construction (for the \\bar{B} matrix of the FPCs)
# ==============================================================================

def construct_pc_basis(V: np.ndarray, T: np.ndarray, d: int, r: int,
                       stations: np.ndarray, n_pc_basis: int) -> dict:
    """Construct the spatial basis functions \\bar{\\bb}(x,y) used by the FPC function

    Similar to construct_spatial_basis, but possibly with a different number of basis functions

    Paper Eq(8): \\bar{\\bb}(x,y)^T \\Theta \\alpha_t

    Parameters:
        same as construct_spatial_basis
        n_pc_basis: number of FPC basis functions requested by the caller (usually
            n_phi); kept for API symmetry only -- the number of basis functions that
            comes back is set by the numerical rank of the construction, see Returns

    Returns:
        dict with bar_B, bar_basis, bar_P, ...
    """
    # Raw basis functions
    ntri = T.shape[0]
    nbasis_per_tri = (d + 1) * (d + 2) // 2

    x_se = stations[:, 0]
    y_se = stations[:, 1]

    H = smoothness(V, T, d, r)
    # Pivoted QR for the null space (same as construct_spatial_basis; see the comment there)
    Q_full, R_full, _ = qr(H.T, mode='full', pivoting=True)
    R_diag = np.abs(np.diag(R_full))
    numerical_rank = int(np.sum(R_diag > 1e-10 * np.max(R_diag)))
    Q2 = Q_full[:, numerical_rank:]

    bar_B = beval(V, T, d, x_se, y_se)

    from triangulation import triarea
    domain_area = abs(sum(
        triarea(V[T[i, 0] - 1], V[T[i, 1] - 1], V[T[i, 2] - 1])
        for i in range(T.shape[0])))

    Z_bar = bar_B @ Q2
    Qz_bar, Rz_bar, piv_bar = qr(Z_bar, mode='economic', pivoting=True)
    R_diag_z = np.abs(np.diag(Rz_bar))
    eff_rank = int(np.sum(R_diag_z > 1e-10 * np.max(R_diag_z)))

    # Reorder Q2 by piv_bar with or without truncation (makes bar_basis orthonormal; see construct_spatial_basis)
    Q2 = Q2[:, piv_bar[:eff_rank]]
    Rz_bar = Rz_bar[:eff_rank, :eff_rank]
    n_basis = eff_rank

    try:
        ortho_bar = np.linalg.solve(Rz_bar, np.eye(n_basis)) * np.sqrt(bar_B.shape[0] / domain_area)
    except np.linalg.LinAlgError:
        ortho_bar = np.linalg.lstsq(Rz_bar, np.eye(n_basis), rcond=None)[0] * np.sqrt(bar_B.shape[0] / domain_area)
    bar_omat = Q2 @ ortho_bar
    bar_basis = bar_B @ bar_omat

    K = energy(V, T, d, 1)
    bar_P = bar_omat.T @ K @ bar_omat

    # Numerical normalisation: same as construct_spatial_basis
    P_diag_med = np.median(np.abs(np.diag(bar_P)))
    if P_diag_med > 1e-8:
        bar_P = bar_P / P_diag_med

    return {
        'bar_B': bar_B, 'bar_basis': bar_basis, 'bar_P': bar_P,
        'Q2_orth': bar_omat, 'bar_omat': bar_omat, 'n_basis': n_basis,
    }


# ==============================================================================
# Module tests
# ==============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("basis_construction.py Unit Tests")
    print("=" * 60)

    # Simple triangulation
    V_test = np.array([[0.0, 0.0], [2.0, 0.0], [0.0, 2.0], [2.0, 2.0]])
    T_test = np.array([[1, 2, 3], [2, 4, 3]])

    # Random observation points
    np.random.seed(42)
    n_stations = 50
    stations = np.random.uniform(0.2, 1.8, (n_stations, 2))

    # 1. Test the spatial basis construction
    print("\n1. construct_spatial_basis(d=2, r=1):")
    result = construct_spatial_basis(V_test, T_test, d=2, r=1, stations=stations)
    print(f"   n_basis = {result['n_basis']}")
    print(f"   basis shape: {result['basis'].shape}")
    print(f"   P shape: {result['P'].shape}")
    print(f"   nbasis_raw: {result['nbasis_raw']}")

    # Check orthonormality: this normalisation gives basis^T basis = (n/area) * I, not I
    # (ortho = R_z^{-1} sqrt(n/area), see construct_spatial_basis Step 3)
    Q = result['basis']
    ortho_check = Q.T @ Q
    scale = n_stations / 4.0  # V_test is the [0,2]^2 square, area 4
    target = scale * np.eye(ortho_check.shape[0])
    assert np.allclose(ortho_check, target, rtol=1e-6, atol=1e-6 * scale), \
        f"Basis not orthogonal: expected {scale}*I"
    print(f"   [OK] Basis orthogonal (Q^T Q = {scale:.2f} * I)")

    # Check the symmetry of the penalty matrix
    P = result['P']
    assert np.allclose(P, P.T), "Penalty matrix not symmetric!"
    print("   [OK] Penalty matrix is symmetric")

    # 2. Test the Fourier basis
    print("\n2. Fourier basis (nbasis=5, T=24):")
    t = np.arange(1, 25)
    fbasis = fourier_basis(t, nbasis=5, period=12.0)
    print(f"   Fourier basis shape: {fbasis.shape}")
    assert fbasis.shape == (24, 5)
    print("   [OK]")

    # 3. Test the Fourier penalty matrix
    print("\n3. Fourier penalty (nbasis=5):")
    Pt = fourier_penalty(nbasis=5, period=12.0)
    print(f"   Penalty shape: {Pt.shape}")
    print(f"   Penalty diagonal: {np.diag(Pt)}")
    assert Pt.shape == (5, 5)
    assert Pt[0, 0] == 0  # no penalty on the constant term
    print("   [OK]")

    # 4. Test the centring
    print("\n4. center_basis():")
    X = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    Xc = center_basis(X)
    print(f"   Original:\n{X}")
    print(f"   Centered:\n{Xc}")
    assert np.allclose(Xc.mean(axis=0), [0, 0])
    print("   [OK] Centered means = 0")

    # 5. Test the complete temporal basis construction
    print("\n5. construct_temporal_basis():")
    t_result = construct_temporal_basis(t, nbasis_fourier=5, period=12.0)
    print(f"   basis shape: {t_result['basis'].shape}")
    print(f"   Pt shape: {t_result['Pt'].shape}")
    print("   [OK]")

    # 6. Test the PC basis construction
    print("\n6. construct_pc_basis():")
    pc_result = construct_pc_basis(V_test, T_test, d=2, r=1, stations=stations, n_pc_basis=6)
    print(f"   bar_basis shape: {pc_result['bar_basis'].shape}")
    print("   [OK]")

    print("\n" + "=" * 60)
    print("All tests passed!")
    print("=" * 60)
