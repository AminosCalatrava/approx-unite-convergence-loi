"""Estimateur à noyau de Parzen-Rosenblatt (KDE) et martingale conditionnelle de Haar.

Relie :
1. La convolution de la mesure empirique hat{mu}_n par une approximation de l'unité K_h,
   avec formule analytique exacte du MISE (biais^2 + variance) pour mélanges gaussiens.
2. L'opérateur de régularisation par moyennes locales P_m f (Chemin Ex. 5.3.2),
   identifié à l'espérance conditionnelle E[f | F_m] sur la filtration dyadique
   (martingale fermée convergeant p.s. et dans L^p par le théorème de Lévy, MU4MA011 Thm 4.21).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable
import numpy as np
from scipy import integrate, optimize, stats

from .kernels import epanechnikov_kernel, gaussian_kernel, rectangular_kernel


@dataclass(frozen=True)
class GaussianMixture1D:
    """Mélange fini de lois gaussiennes 1D avec calcul exact du MISE de Parzen-Rosenblatt."""

    weights: tuple[float, ...]
    means: tuple[float, ...]
    stds: tuple[float, ...]

    def __post_init__(self) -> None:
        if not (len(self.weights) == len(self.means) == len(self.stds)):
            raise ValueError("weights, means et stds doivent avoir la même longueur.")
        if not np.isclose(sum(self.weights), 1.0):
            raise ValueError("La somme des poids doit valoir 1.")

    def pdf(self, x: np.ndarray) -> np.ndarray:
        x_arr = np.asarray(x, dtype=float)
        out = np.zeros_like(x_arr, dtype=float)
        for w, m, s in zip(self.weights, self.means, self.stds):
            out += w * stats.norm.pdf(x_arr, loc=m, scale=s)
        return out

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        comps = rng.choice(len(self.weights), size=n, p=self.weights)
        means = np.asarray(self.means)[comps]
        stds = np.asarray(self.stds)[comps]
        return rng.normal(loc=means, scale=stds)

    def _gaussian_l2_inner(self, extra_var: float) -> float:
        """Calcule sum_{j,k} w_j w_k phi_{sqrt(s_j^2 + s_k^2 + extra_var)}(m_j - m_k)."""
        total = 0.0
        for wj, mj, sj in zip(self.weights, self.means, self.stds):
            for wk, mk, sk in zip(self.weights, self.means, self.stds):
                scale = np.sqrt(sj * sj + sk * sk + extra_var)
                total += wj * wk * float(stats.norm.pdf(mj - mk, loc=0.0, scale=scale))
        return float(total)

    def exact_kde_mise(self, n: int, h: float) -> tuple[float, float, float]:
        """Formule analytique exacte (Marron-Wand) du MISE pour noyau gaussien K_h.

        Retourne (MISE, Biais^2, Variance).
        """
        if n < 1 or h <= 0:
            raise ValueError("n >= 1 et h > 0 requis.")
        norm_f_sq = self._gaussian_l2_inner(0.0)
        cross = self._gaussian_l2_inner(h * h)
        norm_kf_sq = self._gaussian_l2_inner(2.0 * h * h)

        bias_sq = max(0.0, norm_kf_sq - 2.0 * cross + norm_f_sq)
        k_l2_sq = 1.0 / (2.0 * np.sqrt(np.pi) * h)
        variance = max(0.0, (k_l2_sq - norm_kf_sq) / float(n))
        return float(bias_sq + variance), float(bias_sq), float(variance)

    def optimal_bandwidth(self, n: int) -> tuple[float, float]:
        """Trouve la fenêtre optimale h*(n) minimisant exactement MISE(n, h)."""
        res = optimize.minimize_scalar(
            lambda log_h: self.exact_kde_mise(n, float(np.exp(log_h)))[0],
            bounds=(-7.0, 2.0),
            method="bounded",
            options={"xatol": 1e-10},
        )
        h_star = float(np.exp(res.x))
        mise_star = float(res.fun)
        return h_star, mise_star


def kde_evaluate(
    x_grid: np.ndarray,
    samples: np.ndarray,
    h: float,
    kernel: str = "gaussian",
) -> np.ndarray:
    """Évalue l'estimateur de Parzen-Rosenblatt (hat{mu}_n * K_h)(x)."""
    k_map = {
        "gaussian": gaussian_kernel,
        "epanechnikov": epanechnikov_kernel,
        "rectangular": rectangular_kernel,
    }
    if kernel not in k_map:
        raise ValueError(f"Noyau inconnu : {kernel}")
    k_fn = k_map[kernel]
    x_arr = np.asarray(x_grid, dtype=float)
    s_arr = np.asarray(samples, dtype=float)
    out = np.zeros_like(x_arr, dtype=float)
    block = 256
    for i in range(0, x_arr.size, block):
        diff = x_arr[i : i + block, None] - s_arr[None, :]
        out[i : i + block] = np.mean(k_fn(diff, h), axis=1)
    return out


def empirical_mise_mc(
    target: GaussianMixture1D,
    n: int,
    h: float,
    n_trials: int,
    rng: np.random.Generator,
    x_grid: np.ndarray,
    kernel: str = "gaussian",
) -> float:
    """Estime E[||hat{f}_{n,h} - f||_{L^2}^2] par Monte Carlo."""
    f_true = target.pdf(x_grid)
    ise_vals = np.empty(n_trials, dtype=float)
    for t in range(n_trials):
        samples = target.sample(n, rng)
        f_hat = kde_evaluate(x_grid, samples, h, kernel=kernel)
        ise_vals[t] = float(np.trapezoid((f_hat - f_true) ** 2, x_grid))
    return float(np.mean(ise_vals))


def haar_dyadic_projection(
    f: Callable[[np.ndarray], np.ndarray],
    level: int,
    n_quad_per_cell: int = 16,
) -> tuple[np.ndarray, np.ndarray]:
    """Calcule l'espérance conditionnelle P_m f = E[f | F_m] sur la partition dyadique de [0, 1].

    Retourne (edges, cell_means) où edges a taille 2^level + 1 et cell_means taille 2^level.
    """
    if level < 0 or level > 14:
        raise ValueError("level doit être compris entre 0 et 14.")
    n_cells = 1 << level
    edges = np.linspace(0.0, 1.0, n_cells + 1)
    # Quadrature de Gauss-Legendre vectorisée sur chaque intervalle [a_j, b_j]
    gl_nodes, gl_weights = np.polynomial.legendre.leggauss(n_quad_per_cell)
    t_unit = 0.5 * (gl_nodes + 1.0)  # dans [0, 1]
    w_unit = 0.5 * gl_weights
    left = edges[:-1, None]
    width = 1.0 / n_cells
    pts = left + width * t_unit[None, :]
    cell_means = np.asarray(f(pts) @ w_unit, dtype=float)
    return edges, cell_means


def eval_piecewise_dyadic(x: np.ndarray, cell_means: np.ndarray) -> np.ndarray:
    """Évalue la fonction en escalier définie par les moyennes dyadiques sur [0, 1]."""
    n_cells = cell_means.size
    x_arr = np.asarray(x, dtype=float)
    idx = np.clip(np.floor(x_arr * n_cells).astype(int), 0, n_cells - 1)
    return cell_means[idx]


def haar_martingale_l2_errors(
    f: Callable[[np.ndarray], np.ndarray],
    max_level: int = 10,
) -> dict[str, np.ndarray]:
    """Calcule ||P_m f - f||_{L^2([0,1])}^2 et les normes d'accroissements orthogonaux ||P_{m+1}f - P_m f||_{L^2}^2."""
    # ||f||_{L^2}^2 par quadrature fine
    norm_f_sq, _ = integrate.quad(
        lambda t: float(f(np.array([t]))[0]) ** 2,
        0.0,
        1.0,
        epsabs=1e-12,
        epsrel=1e-11,
        limit=300,
    )
    levels = np.arange(0, max_level + 1)
    proj_norms_sq = np.empty(max_level + 1, dtype=float)
    errors_sq = np.empty(max_level + 1, dtype=float)
    for m in levels:
        _, means = haar_dyadic_projection(f, int(m))
        p_norm_sq = float(np.mean(means**2))
        proj_norms_sq[m] = p_norm_sq
        # Par Pythagore (projection orthogonale dans L^2) : ||f - P_m f||^2 = ||f||^2 - ||P_m f||^2
        errors_sq[m] = max(0.0, norm_f_sq - p_norm_sq)
    increment_norms_sq = np.diff(proj_norms_sq)
    return {
        "levels": levels,
        "norm_f_sq": np.array([norm_f_sq]),
        "proj_norms_sq": proj_norms_sq,
        "errors_l2": np.sqrt(errors_sq),
        "errors_sq": errors_sq,
        "increment_norms_sq": np.maximum(0.0, increment_norms_sq),
    }
