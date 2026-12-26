"""Approximations de l'unité, dualité faible-* et convergence en loi.

Bibliothèque numérique accompagnant le mémoire de synthèse reliant
l'analyse fonctionnelle (MU4MA005) et les probabilités approfondies (MU4MA011).
"""

from . import empirical, fourier_cantor, kernels, metrics, operators

__all__ = [
    "kernels",
    "metrics",
    "fourier_cantor",
    "operators",
    "empirical",
]
