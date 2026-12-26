r"""Approximations de l'unité (noyaux régularisants) et noyaux trigonométriques.

Implémente les approximations de l'unité sur R (gaussienne, Cauchy/Poisson,
bosse C^\infty à support compact de Chemin Prop. 5.4.1, Epanechnikov, rectangulaire)
ainsi que les noyaux de Dirichlet et de Fejér sur le tore T = [-pi, pi].
"""

from __future__ import annotations

from functools import lru_cache
import numpy as np
from scipy import integrate, special


@lru_cache(maxsize=1)
def bump_norm_constant() -> float:
    """Constante de normalisation C = int_{-1}^{1} exp(-1/(1-x^2)) dx."""
    val, _ = integrate.quad(lambda t: np.exp(-1.0 / (1.0 - t * t)), -1.0, 1.0, epsabs=1e-14, epsrel=1e-13)
    return float(val)


def gaussian_kernel(x: np.ndarray | float, eps: float) -> np.ndarray:
    """Noyau gaussien G_eps(x) = (2*pi*eps^2)^{-1/2} exp(-x^2 / (2*eps^2))."""
    if eps <= 0:
        raise ValueError("eps doit être strictement positif.")
    arr = np.asarray(x, dtype=float)
    return np.exp(-0.5 * (arr / eps) ** 2) / (np.sqrt(2.0 * np.pi) * eps)


def gaussian_cdf(x: np.ndarray | float, eps: float) -> np.ndarray:
    """Fonction de répartition associée à G_eps : Phi(x / eps)."""
    if eps <= 0:
        raise ValueError("eps doit être strictement positif.")
    arr = np.asarray(x, dtype=float)
    return 0.5 * (1.0 + special.erf(arr / (np.sqrt(2.0) * eps)))


def gaussian_char_fn(xi: np.ndarray | float, eps: float) -> np.ndarray:
    """Transformée de Fourier / fonction caractéristique de G_eps : exp(-eps^2 xi^2 / 2)."""
    arr = np.asarray(xi, dtype=float)
    return np.exp(-0.5 * (eps * arr) ** 2)


def cauchy_kernel(x: np.ndarray | float, eps: float) -> np.ndarray:
    """Noyau de Poisson / Cauchy P_eps(x) = (1/pi) * eps / (eps^2 + x^2)."""
    if eps <= 0:
        raise ValueError("eps doit être strictement positif.")
    arr = np.asarray(x, dtype=float)
    return (eps / np.pi) / (eps * eps + arr * arr)


def cauchy_cdf(x: np.ndarray | float, eps: float) -> np.ndarray:
    """Fonction de répartition associée à P_eps."""
    if eps <= 0:
        raise ValueError("eps doit être strictement positif.")
    arr = np.asarray(x, dtype=float)
    return 0.5 + np.arctan(arr / eps) / np.pi


def cauchy_char_fn(xi: np.ndarray | float, eps: float) -> np.ndarray:
    """Transformée de Fourier / fonction caractéristique de P_eps : exp(-eps |xi|)."""
    arr = np.asarray(xi, dtype=float)
    return np.exp(-eps * np.abs(arr))


def bump_kernel(x: np.ndarray | float, eps: float) -> np.ndarray:
    """Noyau C^infty à support compact [-eps, eps] (cf. Chemin Prop. 5.4.1)."""
    if eps <= 0:
        raise ValueError("eps doit être strictement positif.")
    arr = np.asarray(x, dtype=float)
    u = arr / eps
    out = np.zeros_like(u, dtype=float)
    mask = np.abs(u) < 1.0
    out[mask] = np.exp(-1.0 / (1.0 - u[mask] ** 2)) / (bump_norm_constant() * eps)
    return out


def bump_cdf(x: np.ndarray | float, eps: float) -> np.ndarray:
    """Fonction de répartition associée au noyau bosse C^infty sur [-eps, eps]."""
    if eps <= 0:
        raise ValueError("eps doit être strictement positif.")
    arr = np.asarray(x, dtype=float)
    u = arr / eps
    scalar_input = arr.ndim == 0
    u_flat = np.atleast_1d(u).ravel()
    out = np.empty_like(u_flat, dtype=float)
    c_norm = bump_norm_constant()
    for idx, val in enumerate(u_flat):
        if val <= -1.0:
            out[idx] = 0.0
        elif val >= 1.0:
            out[idx] = 1.0
        else:
            integral, _ = integrate.quad(
                lambda t: np.exp(-1.0 / (1.0 - t * t)),
                -1.0,
                float(val),
                epsabs=1e-13,
                epsrel=1e-12,
            )
            out[idx] = integral / c_norm
    res = out.reshape(u.shape)
    return float(res) if scalar_input else res


def epanechnikov_kernel(x: np.ndarray | float, h: float) -> np.ndarray:
    """Noyau d'Epanechnikov K_h(x) = (3/(4h)) (1 - (x/h)^2)_+."""
    if h <= 0:
        raise ValueError("h doit être strictement positif.")
    arr = np.asarray(x, dtype=float)
    u = arr / h
    return np.where(np.abs(u) <= 1.0, 0.75 * (1.0 - u * u) / h, 0.0)


def rectangular_kernel(x: np.ndarray | float, h: float) -> np.ndarray:
    """Noyau rectangulaire uniforme sur [-h, h]."""
    if h <= 0:
        raise ValueError("h doit être strictement positif.")
    arr = np.asarray(x, dtype=float)
    return np.where(np.abs(arr) <= h, 0.5 / h, 0.0)


def indicator_interval_convolved(
    x: np.ndarray,
    eps: float,
    kernel_name: str = "gaussian",
    a: float = 0.0,
    b: float = 1.0,
) -> np.ndarray:
    """Calcule (varphi_eps * 1_{[a, b]})(x) = F_eps(x - a) - F_eps(x - b)."""
    cdf_map = {
        "gaussian": gaussian_cdf,
        "cauchy": cauchy_cdf,
        "bump": bump_cdf,
    }
    if kernel_name not in cdf_map:
        raise ValueError(f"Noyau inconnu : {kernel_name}")
    cdf = cdf_map[kernel_name]
    return np.asarray(cdf(x - a, eps), dtype=float) - np.asarray(cdf(x - b, eps), dtype=float)


def heaviside_lp_error_compact(
    eps: float,
    p: float,
    kernel_name: str = "gaussian",
    window: float = 2.0,
) -> float:
    """Calcule ||varphi_eps * H - H||_{L^p([-window, window])} pour H = 1_{[0, +infty)}.

    Pour p = np.inf, retourne la norme L^infty exacte (toujours >= 1/2 pour un noyau pair,
    cf. Exercice 5.4.1 du cours de J.-Y. Chemin).
    """
    cdf_map = {
        "gaussian": gaussian_cdf,
        "cauchy": cauchy_cdf,
        "bump": bump_cdf,
    }
    if kernel_name not in cdf_map:
        raise ValueError(f"Noyau inconnu : {kernel_name}")
    cdf = cdf_map[kernel_name]
    if np.isinf(p):
        # Par symétrie et continuité en 0 : lim_{x -> 0^+} |F_eps(x) - 1| = 1/2
        # et lim_{x -> 0^-} |F_eps(x) - 0| = 1/2 ; erreur décroissante avec |x|.
        return 0.5

    # Par parité du noyau : |F_eps(x) - H(x)| = 1 - F_eps(|x|).
    def integrand(x: float) -> float:
        tail = float(1.0 - cdf(x, eps))
        return tail**p

    upper = min(window, eps) if kernel_name == "bump" else window
    # Découpage adaptatif près de 0 pour une haute précision lorsque eps est petit.
    split = min(upper, 10.0 * eps)
    val1, _ = integrate.quad(integrand, 0.0, split, epsabs=1e-13, epsrel=1e-11, limit=200)
    val2 = 0.0
    if upper > split:
        val2, _ = integrate.quad(integrand, split, upper, epsabs=1e-13, epsrel=1e-11, limit=200)
    return float((2.0 * (val1 + val2)) ** (1.0 / p))


def dirichlet_kernel(theta: np.ndarray, n: int) -> np.ndarray:
    """Noyau de Dirichlet D_n(theta) = sin((n + 1/2) theta) / sin(theta / 2)."""
    th = np.asarray(theta, dtype=float)
    denom = np.sin(0.5 * th)
    num = np.sin((n + 0.5) * th)
    return np.where(np.abs(denom) < 1e-12, float(2 * n + 1), num / np.where(np.abs(denom) < 1e-12, 1.0, denom))


def fejer_kernel(theta: np.ndarray, n: int) -> np.ndarray:
    """Noyau de Fejér K_n(theta) = (1/(n+1)) (sin((n+1)theta/2) / sin(theta/2))^2 >= 0."""
    th = np.asarray(theta, dtype=float)
    denom = np.sin(0.5 * th)
    num = np.sin(0.5 * (n + 1) * th)
    safe_denom = np.where(np.abs(denom) < 1e-12, 1.0, denom)
    return np.where(np.abs(denom) < 1e-12, float(n + 1), (num / safe_denom) ** 2 / (n + 1))


def dirichlet_lebesgue_constant(n: int) -> float:
    """Constante de Lebesgue L_n = (1/(2*pi)) int_{-pi}^{pi} |D_n(theta)| dtheta."""
    # Par parité : (1/pi) int_0^pi |D_n(theta)| dtheta, intégrée sur chaque arche entre zéros.
    m = n + 0.5
    zeros = np.linspace(0.0, np.pi, int(np.floor(m)) + 1)
    nodes = np.unique(np.concatenate([np.arange(0, n + 1) * (np.pi / m), [np.pi]]))
    total = 0.0
    for a, b in zip(nodes[:-1], nodes[1:]):
        val, _ = integrate.quad(
            lambda t: abs(float(dirichlet_kernel(np.array([t]), n)[0])),
            float(a),
            float(b),
            epsabs=1e-11,
            epsrel=1e-10,
        )
        total += val
    return float(total / np.pi)


def square_wave_fourier_sums(theta: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Somme partielle de Fourier S_n et moyenne de Cesàro sigma_n de f(theta) = sgn(sin(theta)).

    Coefficients : f(theta) ~ (4/pi) sum_{k >= 0} sin((2k+1) theta) / (2k+1).
    """
    th = np.asarray(theta, dtype=float)
    s_n = np.zeros_like(th)
    sigma_n = np.zeros_like(th)
    for k in range(1, n + 1, 2):
        term = (4.0 / np.pi) * np.sin(k * th) / k
        s_n += term
        sigma_n += (1.0 - k / (n + 1.0)) * term
    return s_n, sigma_n
