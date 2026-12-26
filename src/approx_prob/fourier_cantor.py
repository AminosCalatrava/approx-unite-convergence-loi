"""Mesure singulière continue de Cantor : régularisation gaussienne et spectre de Fourier.

Construction exacte de l'approximation hiérarchique mu_C^{(m)} de la loi de
X = sum_{k=1}^infty 2 eps_k / 3^k (eps_k ~ Bernoulli(1/2) i.i.d.),
régularisation mu_C * G_eps et étude de la non-décroissance de la transformée
de Fourier-Stieltjes Phi_{mu_C}(t) = exp(it/2) prod_{k=1}^infty cos(t / 3^k)
(échec du lemme de Riemann-Lebesgue).
"""

from __future__ import annotations

import numpy as np
from scipy import special


def cantor_atoms(depth: int = 12) -> tuple[np.ndarray, np.ndarray]:
    """Retourne les 2^depth atomes équiprobables de l'étape `depth` de l'ensemble de Cantor."""
    if depth < 1 or depth > 16:
        raise ValueError("depth doit être compris entre 1 et 16.")
    atoms = np.array([0.0], dtype=float)
    for k in range(1, depth + 1):
        shift = 2.0 / (3.0**k)
        atoms = np.concatenate([atoms, atoms + shift])
    weights = np.full(atoms.shape, 1.0 / atoms.size, dtype=float)
    return atoms, weights


def cantor_regularized_density(x: np.ndarray, eps: float, depth: int = 12) -> np.ndarray:
    """Évalue la densité C^infty (mu_C * G_eps)(x) par convolution exacte sur 2^depth atomes."""
    if eps <= 0:
        raise ValueError("eps doit être strictement positif.")
    atoms, weights = cantor_atoms(depth=depth)
    x_arr = np.asarray(x, dtype=float)
    # Calcul par blocs pour limiter l'empreinte mémoire sur les grilles fines
    out = np.zeros_like(x_arr, dtype=float)
    norm_factor = 1.0 / (np.sqrt(2.0 * np.pi) * eps)
    inv_two_eps2 = 0.5 / (eps * eps)
    block = 256
    for i in range(0, x_arr.size, block):
        xb = x_arr[i : i + block, None]
        diff = xb - atoms[None, :]
        out[i : i + block] = norm_factor * (np.exp(-inv_two_eps2 * diff * diff) @ weights)
    return out


def cantor_regularized_cdf(x: np.ndarray, eps: float, depth: int = 12) -> np.ndarray:
    """Évalue la fonction de répartition lissée F_{mu_C * G_eps}(x)."""
    if eps <= 0:
        raise ValueError("eps doit être strictement positif.")
    atoms, weights = cantor_atoms(depth=depth)
    x_arr = np.asarray(x, dtype=float)
    out = np.zeros_like(x_arr, dtype=float)
    scale = 1.0 / (np.sqrt(2.0) * eps)
    block = 256
    for i in range(0, x_arr.size, block):
        xb = x_arr[i : i + block, None]
        vals = 0.5 * (1.0 + special.erf((xb - atoms[None, :]) * scale))
        out[i : i + block] = vals @ weights
    return out


def cantor_exact_cdf(x: np.ndarray, depth: int = 14) -> np.ndarray:
    """Escalier du diable F_{mu_C}(x) approché par la mesure discrète d'ordre `depth`."""
    atoms, _ = cantor_atoms(depth=depth)
    atoms_sorted = np.sort(atoms)
    counts = np.searchsorted(atoms_sorted, np.asarray(x, dtype=float), side="right")
    return counts / float(atoms_sorted.size)


def cantor_char_fn(t: np.ndarray | float, n_terms: int = 30) -> np.ndarray:
    """Fonction caractéristique Phi_{mu_C}(t) = exp(i t / 2) prod_{k=1}^{n_terms} cos(t / 3^k)."""
    t_arr = np.asarray(t, dtype=float)
    k = np.arange(1, n_terms + 1, dtype=float)
    # Produit sur l'axe des k
    factors = np.cos(t_arr[..., None] / (3.0**k))
    prod = np.prod(factors, axis=-1)
    return np.exp(0.5j * t_arr) * prod


def cantor_recurrence_modulus(n_terms: int = 40) -> float:
    """Valeur exacte de |Phi_{mu_C}(pi * 3^m)| = prod_{j=1}^infty |cos(pi / 3^j)| > 0."""
    j = np.arange(1, n_terms + 1, dtype=float)
    return float(np.prod(np.abs(np.cos(np.pi / (3.0**j)))))
