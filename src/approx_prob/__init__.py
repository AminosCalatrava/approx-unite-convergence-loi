"""Approximations de l'unité, dualité faible-* et convergence en loi.

Bibliothèque numérique accompagnant le mémoire de synthèse reliant
l'analyse fonctionnelle (UM4MA305, Ayman Moussa) et les probabilités approfondies (UM4MA311, Thierry Lévy).
"""

from . import empirical, fourier_cantor, kernels, metrics, operators

__all__ = [
    "kernels",
    "metrics",
    "fourier_cantor",
    "operators",
    "empirical",
]
