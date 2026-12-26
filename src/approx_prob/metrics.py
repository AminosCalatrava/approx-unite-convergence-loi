"""Distances sur l'espace des mesures de probabilité P(R).

Implémente et compare :
- Distance en variation totale d_TV
- Distance de Kolmogorov d_K
- Distances de Wasserstein W_1 et W_2 (en dimension 1)
- Maximum Mean Discrepancy (MMD) dans l'espace de Sobolev H^1(R),
  dont le noyau reproduisant est le noyau de Laplace k(x, y) = 1/2 exp(-|x - y|)
  (solution fondamentale de u - u'' = delta_0, Chemin Thm 8.3.2).
"""

from __future__ import annotations

from typing import Callable
import numpy as np
from scipy import integrate, special, stats


def laplace_rkhs_kernel(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Noyau reproduisant de H^1(R) : k(x, y) = 1/2 exp(-|x - y|)."""
    return 0.5 * np.exp(-np.abs(x - y))


def mmd_h1_fourier(
    phi_mu: Callable[[np.ndarray], np.ndarray],
    phi_nu: Callable[[np.ndarray], np.ndarray],
    xi_limit: float = 2500.0,
    n_pts: int = 100001,
) -> float:
    """Calcule MMD_{H^1}(mu, nu) = ||mu - nu||_{H^{-1}(R)} par formule de Plancherel.

    MMD_{H^1}^2(mu, nu) = (1 / (2*pi)) int_{-infty}^{+infty} |phi_mu(xi) - phi_nu(xi)|^2 / (1 + xi^2) dxi.
    """
    xi = np.linspace(-xi_limit, xi_limit, n_pts)
    diff = np.asarray(phi_mu(xi)) - np.asarray(phi_nu(xi))
    integrand = (diff.real**2 + diff.imag**2) / (1.0 + xi * xi)
    val_sq = max(0.0, float(np.trapezoid(integrand, xi) / (2.0 * np.pi)))
    return float(np.sqrt(val_sq))


def mmd_h1_discrete(
    atoms_x: np.ndarray,
    weights_x: np.ndarray,
    atoms_y: np.ndarray,
    weights_y: np.ndarray,
) -> float:
    """Calcule exactement MMD_{H^1}(mu, nu) pour deux mesures discrètes finies."""
    ax = np.asarray(atoms_x, dtype=float)
    wx = np.asarray(weights_x, dtype=float)
    ay = np.asarray(atoms_y, dtype=float)
    wy = np.asarray(weights_y, dtype=float)
    k_xx = laplace_rkhs_kernel(ax[:, None], ax[None, :])
    k_yy = laplace_rkhs_kernel(ay[:, None], ay[None, :])
    k_xy = laplace_rkhs_kernel(ax[:, None], ay[None, :])
    mmd_sq = float(wx @ k_xx @ wx + wy @ k_yy @ wy - 2.0 * (wx @ k_xy @ wy))
    return float(np.sqrt(max(0.0, mmd_sq)))


def wasserstein_1_discrete(
    atoms_x: np.ndarray,
    weights_x: np.ndarray,
    atoms_y: np.ndarray,
    weights_y: np.ndarray,
) -> float:
    """Distance de Wasserstein W_1 exacte entre deux lois discrètes sur R : int |F_X - F_Y|."""
    ax = np.asarray(atoms_x, dtype=float)
    wx = np.asarray(weights_x, dtype=float)
    ay = np.asarray(atoms_y, dtype=float)
    wy = np.asarray(weights_y, dtype=float)

    pts = np.unique(np.concatenate([ax, ay]))
    idx_x = np.searchsorted(pts, ax)
    idx_y = np.searchsorted(pts, ay)
    pmf_x = np.zeros_like(pts)
    pmf_y = np.zeros_like(pts)
    np.add.at(pmf_x, idx_x, wx)
    np.add.at(pmf_y, idx_y, wy)
    cdf_x = np.cumsum(pmf_x)
    cdf_y = np.cumsum(pmf_y)
    diffs = np.diff(pts)
    return float(np.sum(np.abs(cdf_x[:-1] - cdf_y[:-1]) * diffs))


def metrics_gaussian_to_dirac(eps: float) -> dict[str, float]:
    """Distances exactes entre N(0, eps^2) et delta_0."""
    if eps <= 0:
        raise ValueError("eps doit être strictement positif.")
    # Formules exactes :
    # d_TV = 1 (absolument continue vs singulière)
    # d_K = 1/2 (saut de 1 en 0 vs 1/2)
    # W_1 = E[|eps Z|] = eps * sqrt(2/pi)
    # W_2 = sqrt(E[(eps Z)^2]) = eps
    # MMD_{H^1} via Plancherel (spectre pairs => 1/pi * int_0^infty (1 - e^{-eps^2 xi^2/2})^2 / (1+xi^2) dxi)
    def integrand(xi: float) -> float:
        return float(((1.0 - np.exp(-0.5 * (eps * xi) ** 2)) ** 2) / (1.0 + xi * xi))

    val, _ = integrate.quad(integrand, 0.0, np.inf, epsabs=1e-12, epsrel=1e-11, limit=300)
    mmd = float(np.sqrt(max(0.0, val / np.pi)))
    return {
        "eps": float(eps),
        "tv": 1.0,
        "kolmogorov": 0.5,
        "w1": float(eps * np.sqrt(2.0 / np.pi)),
        "w2": float(eps),
        "mmd_h1": mmd,
    }


def metrics_outlier_perturbation(n: float) -> dict[str, float]:
    """Distances entre nu_n = (1 - 1/n) N(0,1) + (1/n) delta_n et gamma = N(0,1).

    Illustre le lien entre convergence dans W_p et intégrabilité uniforme d'ordre p :
    nu_n => gamma, donc d_TV, d_K, MMD_{H^1} -> 0, mais W_1(nu_n, gamma) -> 1
    et W_2(nu_n, gamma) ~ sqrt(n) -> +infty !
    """
    if n <= 1.0:
        raise ValueError("n doit être strictement supérieur à 1.")
    w = 1.0 / n
    phi_n = float(stats.norm.pdf(n))
    Phi_n = float(stats.norm.cdf(n))

    d_tv = w
    d_k = w * Phi_n
    # Exact : W_1 = (1/n) [int_{-infty}^n Phi(x) dx + int_n^{+infty} (1 - Phi(x)) dx]
    #             = (1/n) [n(2 Phi(n) - 1) + 2 phi(n)]
    w1 = float(2.0 * Phi_n - 1.0 + 2.0 * phi_n / n)

    # W_2 exact par intégration des quantiles sur [0, 1] :
    # u1 = (1 - w) * Phi(n), u2 = u1 + w.
    u1 = (1.0 - w) * Phi_n
    u2 = u1 + w

    def f_inv_nu(u: float) -> float:
        if u <= u1:
            return float(stats.norm.ppf(u / (1.0 - w)))
        if u <= u2:
            return float(n)
        return float(stats.norm.ppf((u - w) / (1.0 - w)))

    def q_sq(u: float) -> float:
        return (f_inv_nu(u) - float(stats.norm.ppf(u))) ** 2

    # Découpage exact aux 3 zones pour éviter la discontinuité de dérivée en u1 et u2
    i1, _ = integrate.quad(q_sq, 1e-12, u1, epsabs=1e-9, epsrel=1e-8, limit=200)
    i2, _ = integrate.quad(q_sq, u1, u2, epsabs=1e-9, epsrel=1e-8, limit=200)
    i3 = 0.0
    if 1.0 - u2 > 1e-12:
        i3, _ = integrate.quad(q_sq, u2, 1.0 - 1e-12, epsabs=1e-9, epsrel=1e-8, limit=200)
    w2 = float(np.sqrt(max(0.0, i1 + i2 + i3)))

    # MMD_{H^1}(nu_n, gamma) = (1/n) MMD_{H^1}(delta_n, gamma)
    # Exact en espace : k(n,n) = 1/2 ; E[k(Z1, Z2)] = 1/2 E[e^{-|sqrt(2) Z|}] = e * erfc(1) ;
    # E[k(n, Z)] = 1/2 E[e^{-|n - Z|}].
    # Formule analytique pour E[e^{-|a - Z|}] avec Z ~ N(0,1) :
    # E[e^{-|a-Z|}] = e^{1/2 - a} Phi(a - 1) + e^{1/2 + a} (1 - Phi(a + 1))
    # (attention aux grands a : utiliser erfcx pour stabilité numérique !).
    e_k_gg = 0.5 * float(special.erfcx(1.0))  # 1/2 * e^{1} erfc(1) = E[1/2 e^{-|Z1-Z2|}]
    # Vérifions E[e^{-|sqrt(2)Z|}] = 2 * int_0^infty e^{-sqrt(2)z} e^{-z^2/2}/sqrt(2pi) dz
    # = e^{1} erfc(1) = erfcx(1). Donc E[1/2 e^{-|Z1-Z2|}] = 0.5 * erfcx(1).
    # Pour E[e^{-|n - Z|}] = int_{-infty}^n e^{-(n-z)} phi(z) dz + int_n^{infty} e^{-(z-n)} phi(z) dz :
    # Terme 1 : e^{1/2 - n} Phi(n - 1) = 0.5 * e^{-n^2/2} * erfcx((1 - n)/sqrt(2)) ...
    # Plus simple : int_0^infty e^{-t} (phi(n-t) + phi(n+t)) dt, borné et lisse !
    term_cross, _ = integrate.quad(
        lambda t: 0.5 * np.exp(-t) * (stats.norm.pdf(n - t) + stats.norm.pdf(n + t)),
        0.0,
        40.0,
        epsabs=1e-13,
        epsrel=1e-12,
    )
    mmd_delta_gamma_sq = max(0.0, 0.5 + e_k_gg - 2.0 * term_cross)
    mmd = float(w * np.sqrt(mmd_delta_gamma_sq))

    return {
        "n": float(n),
        "tv": float(d_tv),
        "kolmogorov": float(d_k),
        "w1": w1,
        "w2": w2,
        "mmd_h1": mmd,
    }
