"""Méthode des opérateurs de Trotter (1959), TCL lissé, Berry-Esseen et opérateurs de Bernstein.

Relie les opérateurs bornés sur C_0(R) (contractions par convolution T_mu f(x) = E[f(x + X)]),
la démonstration opératorielle du Théorème Central Limite, le lissage gaussien de la distance
en variation totale, et l'interprétation probabiliste des polynômes de Bernstein (Chemin Thm 2.5.1).
"""

from __future__ import annotations

from typing import Callable
import numpy as np
from scipy import special, stats


def rademacher_scaled_sum_pmf(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Loi exacte de S_n = (1/sqrt(n)) sum_{i=1}^n eps_i avec P(eps_i = +-1) = 1/2.

    Utilise gammaln pour rester numériquement exact même pour n grand.
    """
    if n < 1:
        raise ValueError("n doit être un entier >= 1.")
    k = np.arange(0, n + 1, dtype=float)
    log_pmf = (
        special.gammaln(n + 1.0)
        - special.gammaln(k + 1.0)
        - special.gammaln(n - k + 1.0)
        - n * np.log(2.0)
    )
    weights = np.exp(log_pmf)
    weights /= np.sum(weights)
    atoms = (2.0 * k - n) / np.sqrt(n)
    return atoms, weights


def trotter_operator_discrete(
    x: np.ndarray,
    f: Callable[[np.ndarray], np.ndarray],
    atoms: np.ndarray,
    weights: np.ndarray,
) -> np.ndarray:
    """Évalue (T_mu f)(x) = E[f(x + X)] = sum_k w_k f(x + a_k)."""
    x_arr = np.asarray(x, dtype=float)
    return np.asarray(f(x_arr[:, None] + atoms[None, :]) @ weights, dtype=float)


def trotter_operator_gaussian(
    x: np.ndarray,
    f: Callable[[np.ndarray], np.ndarray],
    sigma: float = 1.0,
    n_quad: int = 80,
) -> np.ndarray:
    """Évalue (T_{N(0, sigma^2)} f)(x) = E[f(x + sigma Z)] par quadrature de Gauss-Hermite."""
    nodes, weights = np.polynomial.hermite.hermgauss(n_quad)
    z_nodes = np.sqrt(2.0) * sigma * nodes
    z_weights = weights / np.sqrt(np.pi)
    x_arr = np.asarray(x, dtype=float)
    return np.asarray(f(x_arr[:, None] + z_nodes[None, :]) @ z_weights, dtype=float)


def bernoulli_scaled_sum_pmf(n: int, p: float = 0.2) -> tuple[np.ndarray, np.ndarray]:
    """Loi exacte de S_n = sum_{i=1}^n (B_i - p) / sqrt(n p (1 - p)), B_i ~ Bern(p)."""
    if n < 1 or not (0.0 < p < 1.0):
        raise ValueError("n >= 1 et 0 < p < 1 requis.")
    k = np.arange(0, n + 1, dtype=float)
    log_pmf = (
        special.gammaln(n + 1.0)
        - special.gammaln(k + 1.0)
        - special.gammaln(n - k + 1.0)
        + k * np.log(p)
        + (n - k) * np.log(1.0 - p)
    )
    weights = np.exp(log_pmf)
    weights /= np.sum(weights)
    atoms = (k - n * p) / np.sqrt(n * p * (1.0 - p))
    return atoms, weights


def trotter_rademacher_sup_error(
    n: int,
    f: Callable[[np.ndarray], np.ndarray],
    x_grid: np.ndarray,
    target_gaussian: np.ndarray | None = None,
) -> float:
    """Calcule sup_{x in x_grid} |T_{S_n} f(x) - T_{N(0,1)} f(x)| pour S_n de Rademacher."""
    atoms, weights = rademacher_scaled_sum_pmf(n)
    t_sn = trotter_operator_discrete(x_grid, f, atoms, weights)
    t_g = target_gaussian if target_gaussian is not None else trotter_operator_gaussian(x_grid, f, sigma=1.0)
    return float(np.max(np.abs(t_sn - t_g)))


def trotter_bernoulli_sup_error(
    n: int,
    p: float,
    f: Callable[[np.ndarray], np.ndarray],
    x_grid: np.ndarray,
    target_gaussian: np.ndarray | None = None,
) -> float:
    """Calcule sup_{x in x_grid} |T_{S_n} f(x) - T_{N(0,1)} f(x)| pour S_n de Bernoulli(p) centrée réduite."""
    atoms, weights = bernoulli_scaled_sum_pmf(n, p=p)
    t_sn = trotter_operator_discrete(x_grid, f, atoms, weights)
    t_g = target_gaussian if target_gaussian is not None else trotter_operator_gaussian(x_grid, f, sigma=1.0)
    return float(np.max(np.abs(t_sn - t_g)))


def kolmogorov_distance_rademacher(n: int) -> float:
    """Distance de Kolmogorov exacte sup_{x in R} |F_{S_n}(x) - Phi(x)| pour S_n de Rademacher."""
    atoms, weights = rademacher_scaled_sum_pmf(n)
    cdf_right = np.cumsum(weights)
    cdf_left = np.concatenate([[0.0], cdf_right[:-1]])
    phi_vals = stats.norm.cdf(atoms)
    return float(max(np.max(np.abs(cdf_right - phi_vals)), np.max(np.abs(cdf_left - phi_vals))))


def smoothed_clt_tv_rademacher(n: int, eps: float, x_max: float = 7.0, n_grid: int = 4001) -> float:
    """Distance en variation totale d_TV(Law(S_n) * G_eps, N(0, 1 + eps^2)).

    Contraste avec le cas non régularisé où d_TV(Law(S_n), N(0,1)) = 1 pour tout n !
    """
    if eps <= 0:
        raise ValueError("eps doit être strictement positif.")
    atoms, weights = rademacher_scaled_sum_pmf(n)
    x = np.linspace(-x_max, x_max, n_grid)
    dx = x[1] - x[0]

    # Densité de Law(S_n) * G_eps
    inv_sqrt = 1.0 / (np.sqrt(2.0 * np.pi) * eps)
    diff = x[:, None] - atoms[None, :]
    dens_smooth = inv_sqrt * (np.exp(-0.5 * (diff / eps) ** 2) @ weights)
    dens_target = stats.norm.pdf(x, loc=0.0, scale=np.sqrt(1.0 + eps * eps))
    # d_TV = (1/2) ||f - g||_{L^1}
    return float(0.5 * np.trapezoid(np.abs(dens_smooth - dens_target), x))


def bernstein_operator(
    f: Callable[[np.ndarray], np.ndarray],
    x: np.ndarray,
    n: int,
) -> np.ndarray:
    """Polynôme de Bernstein (B_n f)(x) = E[f(Bin(n, x) / n)] (Chemin Thm 2.5.1)."""
    if n < 1:
        raise ValueError("n doit être un entier >= 1.")
    x_arr = np.asarray(x, dtype=float)
    k = np.arange(0, n + 1, dtype=int)
    f_vals = np.asarray(f(k / float(n)), dtype=float)
    # stats.binom.pmf(k, n, x) est exact et stable en 0 et 1
    probs = stats.binom.pmf(k[None, :], n, x_arr[:, None])
    return np.asarray(probs @ f_vals, dtype=float)
