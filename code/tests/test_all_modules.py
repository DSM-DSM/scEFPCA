#!/usr/bin/env python
"""
Comprehensive test: unit tests for every module
===============================
Verifies the correctness of the implementation module by module
"""

import sys
import os
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))


def test_bpst_basis():
    """Test the BPST basis-function module"""
    from models.bpst_basis import degree, indices, bary, locate, de_cast_step, loceval, beval, indfunc

    # degree
    assert abs(degree(10) - 3.0) < 1e-10

    # indices
    idx = indices(2)
    assert idx.shape == (6, 3)
    assert np.all(idx.sum(axis=1) == 2)

    # bary
    v1, v2, v3 = np.array([0.0, 0.0]), np.array([1.0, 0.0]), np.array([0.0, 1.0])
    lam = bary(v1, v2, v3, np.array([0.25, 0.5]), np.array([0.25, 0.0]))
    assert np.allclose(lam.sum(axis=1), 1.0)

    # de_cast_step
    B_in = np.array([[1.0], [2.0], [3.0]])
    B_out = de_cast_step(np.array([0.3]), np.array([0.3]), np.array([0.4]), B_in)
    assert abs(B_out.ravel()[0] - 2.1) < 1e-10

    # loceval
    val = loceval(np.array([0.3]), np.array([0.3]), np.array([0.4]), np.array([1.0, 2.0, 3.0]))
    assert abs(val.ravel()[0] - 2.1) < 1e-10

    # beval (simple triangulation)
    V = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    T = np.array([[1, 2, 3], [2, 4, 3]])
    B = beval(V, T, 1, np.array([0.25, 0.75]), np.array([0.25, 0.75]))
    assert B.shape == (2, 6)

    # indfunc
    ni = np.array([5, 3, 4])
    assert np.array_equal(indfunc(2, ni), np.array([6, 7, 8]))

    return True


def test_triangulation():
    """Test the triangulation module"""
    from models.triangulation import triarea, tdata, mkcc, flip, build, energy, smoothness, refine

    V = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    T = np.array([[1, 2, 3], [2, 4, 3]])

    # triarea
    assert abs(triarea(V[0], V[1], V[2]) - 0.5) < 1e-10

    # tdata
    Edges, TE, TV, EV = tdata(V, T)
    assert Edges.shape[1] == 2

    # mkcc
    T_ccw = mkcc(V, T)
    assert T_ccw.shape == T.shape

    # flip
    Mf = flip(np.array([[1, 2], [3, 4], [5, 6]]))
    assert np.allclose(Mf[0], [5, 6])

    # build
    M = build(1)
    assert M.shape == (3, 3)

    # energy
    K = energy(V, T, 2, 1)
    assert K.shape == (12, 12)

    # smoothness
    H = smoothness(V, T, 2, 1)
    assert H.shape[1] == 12

    # refine
    Vr, Tr = refine(V, T, "total", "four")
    assert Tr.shape[0] > T.shape[0]

    return True


def test_basis_construction():
    """Test the basis construction"""
    from models.basis_construction import fourier_basis, fourier_penalty, center_basis

    # Fourier basis
    fb = fourier_basis(np.arange(1, 25), nbasis=5, period=12.0)
    assert fb.shape == (24, 5)

    # Fourier penalty
    Pt = fourier_penalty(5, 12.0)
    assert Pt.shape == (5, 5)
    assert Pt[0, 0] == 0

    # Center
    Xc = center_basis(np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]))
    assert np.allclose(Xc.mean(axis=0), [0, 0])

    return True


def test_data_generation():
    """Test the data generation"""
    from models.data_generation import generate_simulation_data, stations, ar2

    # stations
    np.random.seed(42)
    st = stations(20)
    in_hole = (0.5 < st[:, 0]) & (st[:, 0] < 1.5) & (0.5 < st[:, 1]) & (st[:, 1] < 1.5)
    assert np.sum(in_hole) == 0

    # ar2
    a = ar2(0.8, 0.1, 1.0, 500)
    assert len(a) == 500

    # generate data
    data = generate_simulation_data(10, 20, "bernoulli", seed=42)
    assert set(np.unique(data['z'])).issubset({0, 1})
    assert data['z'].shape[0] == 200

    data_p = generate_simulation_data(10, 20, "poisson", seed=42)
    assert data_p['z'].shape[0] == 200

    return True


def test_cross_validation():
    """Test the cross validation"""
    from models.cross_validation import CrossValidator, get_default_grid

    cv = CrossValidator(K_fold=5, family="bernoulli")
    z_test = np.array([0, 1, 0, 1])
    g0 = cv._init_gamma(z_test)
    assert np.allclose(g0, np.log(19) * (2 * z_test - 1))

    grid = get_default_grid("bernoulli", "VEM")
    assert 'grid_mus' in grid
    assert 'grid_mut' in grid
    assert 'grid_pc' in grid

    return True


def test_em_bridge():
    """Test the EM bridge"""
    from estimation.em_bridge import create_em_bridge, b_prime, b_prime_prime

    x = np.array([-1.0, 0.0, 1.0])
    bp = b_prime(x, "bernoulli")
    bpp = b_prime_prime(x, "bernoulli")
    assert np.allclose(bp, 1.0 / (1.0 + np.exp(-x)))

    bridge = create_em_bridge("bernoulli", "VEM")
    assert bridge.family == "bernoulli"
    assert bridge.method == "VEM"

    # optim_sphere
    nb = 5
    A_test = np.eye(nb) + 0.5 * np.ones((nb, nb))
    m_test = np.random.RandomState(42).randn(nb)
    theta0 = np.random.RandomState(43).randn(nb)
    theta0 = theta0 / np.linalg.norm(theta0)
    theta_opt = bridge.optim_sphere(theta0, m_test, A_test)
    assert abs(np.linalg.norm(theta_opt) - 1.0) < 1e-10

    return True


def test_em_runner_integration():
    """Integration test: the full simulation pipeline"""
    from estimation.em_runner import run_single_simulation
    from estimation.model_config import ModelConfig

    config = ModelConfig(
        family="bernoulli", method="VEM",
        n_time=5, n_per_time=20,
        J=2, p=2, d=3, r=1,
        nbasis_fourier=5,
        max_iter_em=3, max_iter_init=2,
        seed=42,
    )

    result = run_single_simulation(config, skip_cv=True, penalty=np.array([10.0, 0.1, 10.0]))

    required_keys = ['angle_rho', 'TMIAE_mean', 'sigma', 'K1', 'K2', 'iterEM']
    for key in required_keys:
        assert key in result, f"Missing key: {key}"

    assert result['iterEM'] > 0
    assert result['sigma'] > 0

    return True


def test_result_manager():
    """Test the result manager"""
    import tempfile
    import shutil
    from results.result_manager import ResultManager

    tmpdir = tempfile.mkdtemp()
    try:
        mgr = ResultManager(tmpdir, "bernoulli", "VEM", 200, 600)
        mgr.save_checkpoint(1, {'angle_rho': 12.5, 'seed': 1})
        loaded = mgr.load_checkpoint(1)
        assert loaded is not None
        seeds = mgr.get_completed_seeds()
        assert 1 in seeds
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)

    return True


# ==============================================================================
# Main test entry point
# ==============================================================================

if __name__ == "__main__":
    tests = [
        ("BPST Basis Functions", test_bpst_basis),
        ("Triangulation Operations", test_triangulation),
        ("Basis Construction", test_basis_construction),
        ("Data Generation", test_data_generation),
        ("Cross Validation", test_cross_validation),
        ("EM Bridge (Pure Python)", test_em_bridge),
        ("EM Runner (Integration)", test_em_runner_integration),
        ("Result Manager", test_result_manager),
    ]

    print("=" * 60)
    print("sEFPC Python - Comprehensive Test Suite")
    print("=" * 60)

    passed = 0
    failed = 0

    for name, test_fn in tests:
        try:
            test_fn()
            print(f"  [PASS] {name}")
            passed += 1
        except Exception as e:
            print(f"  [FAIL] {name}: {e}")
            failed += 1
            import traceback
            traceback.print_exc()

    print("\n" + "=" * 60)
    print(f"Results: {passed} passed, {failed} failed out of {len(tests)} tests")
    print("=" * 60)

    if failed > 0:
        sys.exit(1)
