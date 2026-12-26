"""Tests unitaires validant numériquement les théorèmes mathématiques du projet."""

from __future__ import annotations

from pathlib import Path
import sys
import numpy as np
import pytest
from scipy import integrate, stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from approx_prob import empirical, fourier_cantor, kernels, metrics, operators


def test_mollifiers_integrate_to_one() -> None:
    """Chaque approximation de l'unité doit être positive d'intégrale 1."""
    for eps in [0.15, 0.7]:
        g_int, _ = integrate.quad(lambda x: float(kernels.gaussian_kernel(x, eps)), -20 * eps, 20 * eps)
        c_int, _ = integrate.quad(lambda x: float(kernels.cauchy_kernel(x, eps)), -np.inf, np.inf)
        b_int, _ = integrate.quad(lambda x: float(kernels.bump_kernel(x, eps)), -eps, eps)
        e_int, _ = integrate.quad(lambda x: float(kernels.epanechnikov_kernel(x, eps)), -eps, eps)
        assert np.isclose(g_int, 1.0, atol=1e-10)
        assert np.isclose(c_int, 1.0, atol=1e-8)
        assert np.isclose(b_int, 1.0, atol=1e-10)
        assert np.isclose(e_int, 1.0, atol=1e-10)


def test_heaviside_lp_scaling_and_linf_failure() -> None:
    """Chemin Ex. 5.4.1 : ||varphi_eps * H - H||_{L^p} ~ eps^{1/p} mais >= 1/2 en L^infty."""
    for p in [1.0, 2.0, 4.0]:
        e1 = kernels.heaviside_lp_error_compact(0.02, p, "gaussian", window=2.0)
        e2 = kernels.heaviside_lp_error_compact(0.005, p, "gaussian", window=2.0)
        # Ratio doit valoir (0.02 / 0.005)^(1/p) = 4^(1/p)
        assert np.isclose(e1 / e2, 4.0 ** (1.0 / p), rtol=1e-4)
    assert kernels.heaviside_lp_error_compact(1e-4, np.inf, "bump", window=2.0) == 0.5


def test_fejer_vs_dirichlet_properties() -> None:
    """Fejér est positif de masse 1 ; les constantes de Lebesgue de Dirichlet croissent comme (4/pi^2) ln N."""
    theta = np.linspace(-np.pi, np.pi, 4001)
    for n in [5, 20]:
        k_vals = kernels.fejer_kernel(theta, n)
        assert np.all(k_vals >= -1e-14)
        mass = float(np.trapezoid(k_vals, theta) / (2.0 * np.pi))
        assert np.isclose(mass, 1.0, atol=1e-3)
    l10 = kernels.dirichlet_lebesgue_constant(10)
    l50 = kernels.dirichlet_lebesgue_constant(50)
    assert l50 > l10 > 1.5


def test_mmd_h1_parseval_identity() -> None:
    """Vérifie l'identité de Plancherel entre MMD_{H^1} spatial (noyau de Laplace) et spectral."""
    atoms_x = np.array([-1.2, 0.3, 1.7])
    wx = np.array([0.2, 0.5, 0.3])
    atoms_y = np.array([-0.5, 0.8])
    wy = np.array([0.4, 0.6])

    spatial = metrics.mmd_h1_discrete(atoms_x, wx, atoms_y, wy)
    phi_x = lambda xi: np.sum(wx[:, None] * np.exp(1j * atoms_x[:, None] * xi[None, :]), axis=0)
    phi_y = lambda xi: np.sum(wy[:, None] * np.exp(1j * atoms_y[:, None] * xi[None, :]), axis=0)
    spectral = metrics.mmd_h1_fourier(phi_x, phi_y, xi_limit=2500.0)
    assert np.isclose(spatial, spectral, rtol=1e-3, atol=1e-4)


def test_metrics_dirac_and_outlier_behavior() -> None:
    """Vérifie la séparation entre TV/Kolmogorov, Wasserstein W_1/W_2 et MMD_{H^1}."""
    m_small = metrics.metrics_gaussian_to_dirac(1e-3)
    assert m_small["tv"] == 1.0
    assert m_small["kolmogorov"] == 0.5
    assert np.isclose(m_small["w1"], 1e-3 * np.sqrt(2.0 / np.pi), rtol=1e-12)
    assert np.isclose(m_small["w2"], 1e-3, rtol=1e-12)
    assert m_small["mmd_h1"] < 0.05

    m_out = metrics.metrics_outlier_perturbation(100.0)
    assert np.isclose(m_out["tv"], 0.01, rtol=1e-12)
    assert m_out["mmd_h1"] < 0.01
    # W_1 -> 1 et W_2 ~ sqrt(n) = 10
    assert np.isclose(m_out["w1"], 1.0, atol=1e-4)
    assert 9.5 < m_out["w2"] < 10.5


def test_cantor_moments_and_fourier_non_decay() -> None:
    """Moments exacts de Cantor (E[X]=1/2, Var(X)=1/8) et récurrence |Phi(pi*3^m)| = const > 0."""
    atoms, weights = fourier_cantor.cantor_atoms(depth=12)
    mean = float(atoms @ weights)
    var = float(((atoms - mean) ** 2) @ weights)
    assert np.isclose(mean, 0.5, atol=1e-5)
    assert np.isclose(var, 0.125, atol=1e-5)

    ref = fourier_cantor.cantor_recurrence_modulus(n_terms=40)
    assert 0.45 < ref < 0.48
    for m in [0, 1, 2, 3, 4]:
        val = abs(complex(fourier_cantor.cantor_char_fn(np.pi * (3**m), n_terms=45)))
        assert np.isclose(val, ref, rtol=1e-9)


def test_trotter_clt_and_bernstein_voronovskaya() -> None:
    """Contraction de Trotter, décroissance O(n^{-1/2}) et théorème de Voronovskaya pour Bernstein."""
    x = np.linspace(-4.0, 4.0, 201)
    f = lambda u: np.exp(-u * u)
    e16 = operators.trotter_rademacher_sup_error(16, f, x)
    e256 = operators.trotter_rademacher_sup_error(256, f, x)
    # Pour Rademacher (symétrique, 3e moment nul !), la décroissance est même en O(1/n)
    assert e256 < e16 / 10.0

    # Smoothed TV converge vers 0 alors que TV non lissé vaut 1
    tv_16 = operators.smoothed_clt_tv_rademacher(16, eps=0.3)
    tv_128 = operators.smoothed_clt_tv_rademacher(128, eps=0.3)
    assert tv_128 < tv_16 < 0.05

    # Voronovskaya : n (B_n f(x) - f(x)) -> x(1-x)/2 * f''(x) pour f(x) = x^3 (f''(x) = 6x)
    x0 = np.array([0.4])
    f_cube = lambda u: u**3
    bn = operators.bernstein_operator(f_cube, x0, n=500)[0]
    voro_emp = 500.0 * (bn - 0.4**3)
    voro_exact = 0.5 * 0.4 * 0.6 * (6.0 * 0.4)
    assert np.isclose(voro_emp, voro_exact, rtol=1e-2)


def test_kde_exact_mise_and_haar_martingale_pythagoras() -> None:
    """Vérifie la formule exacte du MISE (vitesse n^{-4/5}) et l'orthogonalité martingale de Haar."""
    target = empirical.GaussianMixture1D((0.4, 0.6), (-1.5, 1.5), (0.55, 0.85))
    h1, m1 = target.optimal_bandwidth(1000)
    h2, m2 = target.optimal_bandwidth(10000)
    # Ratio h2/h1 ~ 10^{-1/5} = 0.631 ; m2/m1 ~ 10^{-4/5} = 0.1585
    assert 0.58 < h2 / h1 < 0.68
    assert 0.13 < m2 / m1 < 0.19

    # Propriété de tour (martingale) : moyenne de deux cellules filles = cellule mère
    f = lambda u: np.sin(2.0 * np.pi * u) + u**2
    _, m3 = empirical.haar_dyadic_projection(f, level=3)
    _, m4 = empirical.haar_dyadic_projection(f, level=4)
    parent_from_children = 0.5 * (m4[0::2] + m4[1::2])
    assert np.allclose(m3, parent_from_children, atol=1e-12)

    # Identité de Pythagore : ||P_m f||^2 + ||f - P_m f||^2 = ||f||^2 et somme télescopique
    stats_h = empirical.haar_martingale_l2_errors(f, max_level=7)
    norm_f_sq = float(stats_h["norm_f_sq"][0])
    assert np.allclose(stats_h["proj_norms_sq"] + stats_h["errors_sq"], norm_f_sq, atol=1e-10)
    assert np.isclose(
        stats_h["proj_norms_sq"][-1] - stats_h["proj_norms_sq"][0],
        float(np.sum(stats_h["increment_norms_sq"])),
        atol=1e-12,
    )
