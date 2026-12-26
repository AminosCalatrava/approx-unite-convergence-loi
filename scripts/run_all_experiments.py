"""Génère les 6 figures de publication et le résumé quantitatif results/summary.json.

Usage :
    python scripts/run_all_experiments.py
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from approx_prob import empirical, fourier_cantor, kernels, metrics, operators

FIG_DIR = ROOT / "figures"
RES_DIR = ROOT / "results"
FIG_DIR.mkdir(parents=True, exist_ok=True)
RES_DIR.mkdir(parents=True, exist_ok=True)

# Palette sobre et contrastée de niveau publication académique
COLORS = {
    "navy": "#1B4965",
    "crimson": "#C1121F",
    "teal": "#2A9D8F",
    "amber": "#E76F51",
    "plum": "#6D597A",
    "slate": "#264653",
    "gold": "#E9C46A",
}


def configure_matplotlib() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "mathtext.fontset": "cm",
        "font.size": 10.5,
        "axes.labelsize": 11,
        "axes.titlesize": 11.5,
        "legend.fontsize": 9.2,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    })


def save_figure(fig: plt.Figure, stem: str) -> None:
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


def exp1_mollifiers_and_heaviside() -> dict:
    """Figure 1 : Approximations de l'unité -> delta_0 et échec L^infty sur Heaviside (Chemin Ex. 5.4.1)."""
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.3))

    # Panel A : Concentration des 3 noyaux vers delta_0
    ax = axes[0]
    x = np.linspace(-2.2, 2.2, 1200)
    eps_vals = [0.6, 0.25, 0.1]
    alphas = [0.45, 0.72, 1.0]
    styles = [":", "--", "-"]
    for eps, alpha, ls in zip(eps_vals, alphas, styles):
        ax.plot(x, kernels.gaussian_kernel(x, eps), color=COLORS["navy"], alpha=alpha, ls=ls, lw=1.7,
                label=rf"$G_{{\varepsilon}}$ ($\varepsilon={eps}$)")
    ax.plot(x, kernels.bump_kernel(x, 0.25), color=COLORS["crimson"], lw=1.7, ls="-.",
            label=r"Bosse $\mathcal{D}(\mathbb{R})$ ($\varepsilon=0.25$)")
    ax.plot(x, kernels.cauchy_kernel(x, 0.25), color=COLORS["teal"], lw=1.6, ls="-",
            label=r"Cauchy $P_\varepsilon$ ($\varepsilon=0.25$)")
    ax.set_title(r"(a) Concentration $\varphi_\varepsilon \Rightarrow \delta_0$")
    ax.set_xlabel(r"$x$")
    ax.set_ylabel(r"$\varphi_\varepsilon(x)$")
    ax.set_ylim(0, 4.5)
    ax.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=8.3)

    # Panel B : Régularisation de Heaviside H = 1_{[0, +\infty)}
    ax = axes[1]
    xh = np.linspace(-1.2, 1.2, 1000)
    H = (xh >= 0).astype(float)
    ax.step(xh, H, where="post", color="black", lw=2.0, label=r"$H = \mathbf{1}_{\mathbb{R}_+}$")
    for eps, col in [(0.4, COLORS["amber"]), (0.15, COLORS["teal"]), (0.04, COLORS["navy"])]:
        ax.plot(xh, kernels.gaussian_cdf(xh, eps), color=col, lw=1.7, label=rf"$G_{{\varepsilon}}\star H$ ($\varepsilon={eps}$)")
    ax.annotate(r"Saut $\geq 1/2$ en $0$", xy=(0.02, 0.5), xytext=(0.35, 0.28),
                arrowprops=dict(arrowstyle="->", color=COLORS["crimson"], lw=1.2),
                color=COLORS["crimson"], fontsize=9.5, fontweight="bold")
    ax.scatter([0.0], [0.5], color=COLORS["crimson"], zorder=5, s=36)
    ax.set_title(r"(b) Régularisation de Heaviside (Ex. 5.4.1)")
    ax.set_xlabel(r"$x$")
    ax.set_ylabel(r"$(G_\varepsilon \star H)(x)$")
    ax.set_ylim(-0.05, 1.08)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=8.5)

    # Panel C : Erreur ||G_eps * H - H||_{L^p([-2, 2])} vs eps (log-log)
    ax = axes[2]
    eps_grid = np.geomspace(1e-3, 0.5, 18)
    p_list = [(1.0, COLORS["navy"], "o", r"$p=1$ (pente $1$)"),
              (2.0, COLORS["teal"], "s", r"$p=2$ (pente $1/2$)"),
              (4.0, COLORS["amber"], "^", r"$p=4$ (pente $1/4$)"),
              (np.inf, COLORS["crimson"], "D", r"$p=\infty$ (plateau $1/2$)")]
    slopes = {}
    errors_at_001 = {}
    for p, col, mk, lbl in p_list:
        errs = np.array([kernels.heaviside_lp_error_compact(float(e), p, "gaussian", window=2.0) for e in eps_grid])
        ax.loglog(eps_grid, errs, color=col, marker=mk, ms=4.2, lw=1.7, label=lbl)
        if np.isfinite(p):
            slope = float(np.polyfit(np.log(eps_grid[:8]), np.log(errs[:8]), 1)[0])
            slopes[f"p={int(p)}"] = round(slope, 5)
            errors_at_001[f"p={int(p)}"] = float(kernels.heaviside_lp_error_compact(0.01, p, "gaussian", window=2.0))
        else:
            slopes["p=inf"] = 0.0
            errors_at_001["p=inf"] = 0.5

    ax.set_title(r"(c) Convergence $L^p$ vs échec $L^\infty$")
    ax.set_xlabel(r"Échelle $\varepsilon$")
    ax.set_ylabel(r"$\|G_\varepsilon \star H - H\|_{L^p([-2,2])}$")
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=8.3)

    fig.tight_layout()
    save_figure(fig, "fig1_mollifiers_heaviside_dirac")
    return {
        "bump_norm_constant": kernels.bump_norm_constant(),
        "heaviside_lp_slopes": slopes,
        "heaviside_errors_eps_0.01": errors_at_001,
    }


def exp2_prokhorov_vague_vs_narrow() -> dict:
    """Figure 2 : Convergence vague (C_0') vs étroite (C_b'), tension et critère de Lévy."""
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.3))

    # Panel A : Fuite de masse pour nu_n = 1/2 N(0,1) + 1/2 N(n,1)
    ax = axes[0]
    x = np.linspace(-4.5, 16.5, 1200)
    for n, col, ls in [(2, COLORS["amber"], ":"), (6, COLORS["teal"], "--"), (12, COLORS["navy"], "-")]:
        dens = 0.5 * stats.norm.pdf(x, 0, 1) + 0.5 * stats.norm.pdf(x, n, 1)
        ax.plot(x, dens, color=col, ls=ls, lw=1.7, label=rf"$\nu_{{{n}}} = \frac{{1}}{{2}}\mathcal{{N}}(0,1)+\frac{{1}}{{2}}\mathcal{{N}}({n},1)$")
    ax.plot(x, 0.5 * stats.norm.pdf(x, 0, 1), color=COLORS["crimson"], lw=2.0, label=r"Limite vague $\frac{1}{2}\mathcal{N}(0,1)$")
    ax.set_title(r"(a) Fuite de masse à l'infini ($\nu_n \to_{\mathrm{vague}}\,\frac{1}{2}\gamma$)")
    ax.set_xlabel(r"$x$")
    ax.set_ylabel(r"Densité")
    ax.set_ylim(0, 0.31)
    ax.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=8.0)

    # Panel B : Masse sur le compact [-R, R] (R=4) pour 3 suites
    ax = axes[1]
    n_vals = np.arange(1, 31)
    R = 4.0
    # Suite 1 (tendue, convergente en loi) : mu_n = (1 - 1/n) N(0, 1) + (1/n) delta_n
    mass_tight = (1.0 - 1.0 / n_vals) * (2.0 * stats.norm.cdf(R) - 1.0) + (1.0 / n_vals) * (n_vals <= R)
    # Suite 2 (non tendue, perte de moitié) : nu_n = 1/2 N(0,1) + 1/2 N(n,1)
    mass_half = 0.5 * (2.0 * stats.norm.cdf(R) - 1.0) + 0.5 * (stats.norm.cdf(R - n_vals) - stats.norm.cdf(-R - n_vals))
    # Suite 3 (non tendue, perte totale) : eta_n = N(0, n)
    mass_zero = 2.0 * stats.norm.cdf(R / np.sqrt(n_vals)) - 1.0

    ax.plot(n_vals, mass_tight, color=COLORS["navy"], marker="o", ms=3.5, lw=1.8, label=r"Tendue : $(1-\frac{1}{n})\gamma + \frac{1}{n}\delta_n$")
    ax.plot(n_vals, mass_half, color=COLORS["crimson"], marker="s", ms=3.5, lw=1.8, label=r"Non tendue : $\frac{1}{2}\gamma + \frac{1}{2}\mathcal{N}(n,1)$")
    ax.plot(n_vals, mass_zero, color=COLORS["teal"], marker="^", ms=3.5, lw=1.8, label=r"Non tendue : $\mathcal{N}(0, n)$")
    ax.axhline(0.5, color=COLORS["crimson"], ls=":", alpha=0.6)
    ax.axhline(1.0, color="black", ls=":", alpha=0.45)
    ax.set_title(rf"(b) Masse capturée dans $[-{int(R)}, {int(R)}]$")
    ax.set_xlabel(r"$n$")
    ax.set_ylabel(r"$\mathbb{P}(|X_n| \leq 4)$")
    ax.set_ylim(-0.03, 1.06)
    ax.legend(loc="lower right", frameon=True, framealpha=0.94, fontsize=8.0)

    # Panel C : Théorème de continuité de Paul Lévy : discontinuité en 0 pour eta_n = N(0, n)
    ax = axes[2]
    t = np.linspace(-3.0, 3.0, 1000)
    for n, col, ls in [(1, COLORS["amber"], ":"), (5, COLORS["teal"], "--"), (30, COLORS["navy"], "-")]:
        ax.plot(t, np.exp(-0.5 * n * t * t), color=col, ls=ls, lw=1.7, label=rf"$\Phi_{{\mathcal{{N}}(0,{n})}}(t) = e^{{-{n}t^2/2}}$")
    ax.scatter([0.0], [1.0], color=COLORS["crimson"], s=45, zorder=6, label=r"Limite $\mathbf{1}_{\{0\}}(t)$ (discontinue !)")
    ax.plot([-3, -0.04], [0, 0], color=COLORS["crimson"], lw=1.6, alpha=0.8)
    ax.plot([0.04, 3], [0, 0], color=COLORS["crimson"], lw=1.6, alpha=0.8)
    ax.set_title(r"(c) Échec de Lévy : discontinuité en $0$")
    ax.set_xlabel(r"Fréquence $t$")
    ax.set_ylabel(r"$\Phi_{\eta_n}(t)$")
    ax.set_ylim(-0.06, 1.12)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=8.0)

    fig.tight_layout()
    save_figure(fig, "fig2_vague_vs_narrow_tightness")
    return {
        "mass_in_minus4_4_at_n30": {
            "tight_outlier": float(mass_tight[-1]),
            "half_escaping": float(mass_half[-1]),
            "gaussian_var_n": float(mass_zero[-1]),
        }
    }


def exp3_cantor_and_fejer() -> dict:
    """Figure 3 : Mesure de Cantor (régularisation & échec de Riemann-Lebesgue) + Fejér vs Dirichlet."""
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.4))

    # Panel A : Régularisation gaussienne mu_C * G_eps de la mesure de Cantor
    ax = axes[0]
    x = np.linspace(-0.08, 1.08, 1200)
    for eps, col, lw in [(0.08, COLORS["amber"], 1.5), (0.02, COLORS["teal"], 1.6), (0.004, COLORS["navy"], 1.25)]:
        dens = fourier_cantor.cantor_regularized_density(x, eps, depth=12)
        ax.plot(x, dens, color=col, lw=lw, label=rf"$\mu_C \star G_{{\varepsilon}}$ ($\varepsilon={eps}$)")
    ax.set_title(r"(a) Régularisation fractale $\mu_C \star G_\varepsilon \in C^\infty$")
    ax.set_xlabel(r"$x$")
    ax.set_ylabel(r"Densité $(\mu_C \star G_\varepsilon)(x)$")
    ax.set_xlim(-0.08, 1.08)
    ax.set_ylim(-0.1, 4.55)
    ax.legend(loc="upper center", frameon=True, framealpha=0.94, fontsize=8.2)

    # Panel B : Spectre |Phi_{mu_C}(t)| et récurrences pi * 3^m vs spectre amorti
    ax = axes[1]
    t = np.linspace(0.0, 90.0, 4000)
    mod_cantor = np.abs(fourier_cantor.cantor_char_fn(t, n_terms=25))
    mod_damped = mod_cantor * np.exp(-0.5 * (0.04 * t) ** 2)
    ax.plot(t, mod_cantor, color=COLORS["navy"], lw=1.1, alpha=0.88, label=r"$|\Phi_{\mu_C}(t)|$ (non décroissant)")
    ax.plot(t, mod_damped, color=COLORS["teal"], lw=1.6, ls="--", label=r"$|\Phi_{\mu_C \star G_{0.04}}(t)| \in L^1$")
    # Récurrences exactes t_m = pi * 3^m
    t_rec = np.array([np.pi * (3**m) for m in range(4)])  # pi, 3pi, 9pi, 27pi (~84.82)
    val_rec = np.abs(fourier_cantor.cantor_char_fn(t_rec, n_terms=30))
    ax.scatter(t_rec, val_rec, color=COLORS["crimson"], s=42, zorder=6,
               label=rf"Pics $t_m=\pi 3^m$ ($|\Phi|\approx {val_rec[0]:.3f}$)")
    ax.axhline(val_rec[0], color=COLORS["crimson"], ls=":", lw=1.1, alpha=0.7)
    ax.set_title("(b) Échec de Riemann–Lebesgue pour $\\mu_C$")
    ax.set_xlabel(r"Fréquence $t$")
    ax.set_ylabel(r"$|\Phi(t)|$")
    ax.set_ylim(-0.02, 1.08)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=8.0)

    # Panel C : Noyau de Dirichlet (Gibbs) vs Noyau de Fejér (positif) sur l'onde carrée
    ax = axes[2]
    theta = np.linspace(-np.pi, np.pi, 1600)
    square = np.sign(np.sin(theta))
    s_n, sigma_n = kernels.square_wave_fourier_sums(theta, n=25)
    ax.plot(theta, square, color="black", lw=1.4, ls=":", label=r"Onde carrée $\mathrm{sgn}(\sin\theta)$")
    ax.plot(theta, s_n, color=COLORS["crimson"], lw=1.4, label=r"Dirichlet $S_{25}(f)$ (Gibbs)")
    ax.plot(theta, sigma_n, color=COLORS["navy"], lw=1.8, label=r"Fejér $\sigma_{25}(f)$ ($K_{25}\geq 0$)")
    ax.set_title(r"(c) Dirichlet (Gibbs) vs Fejér (positif) sur $\mathbb{T}$")
    ax.set_xlabel(r"$\theta$")
    ax.set_ylabel(r"Amplitude")
    ax.set_xlim(-np.pi, np.pi)
    ax.set_ylim(-1.32, 1.32)
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=8.0)

    fig.tight_layout()
    save_figure(fig, "fig3_cantor_and_fejer")

    lebesgue_consts = {str(n): kernels.dirichlet_lebesgue_constant(n) for n in [5, 15, 25, 50]}
    gibbs_overshoot = float(np.max(s_n) - 1.0)
    fejer_max = float(np.max(sigma_n))
    return {
        "cantor_recurrence_modulus_pi": fourier_cantor.cantor_recurrence_modulus(),
        "cantor_recurrence_at_27pi": float(val_rec[-1]),
        "gibbs_overshoot_n25": gibbs_overshoot,
        "fejer_max_n25": fejer_max,
        "dirichlet_lebesgue_constants": lebesgue_consts,
    }


def exp4_trotter_clt_and_bernstein() -> dict:
    """Figure 4 : Méthode des opérateurs de Trotter, TCL lissé vs TV, et opérateurs de Bernstein."""
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.4))

    # Panel A : Vitesse de Trotter-Lindeberg sur f(x) = exp(-x^2) in C_0^3 vs distance de Kolmogorov
    ax = axes[0]
    f_test = lambda x: np.exp(-x * x)
    # ||f'''||_infty pour f(x) = e^{-x^2} : f'''(x) = (-8 x^3 + 12 x) e^{-x^2}
    xg_fine = np.linspace(-5.0, 5.0, 20001)
    f3_inf = float(np.max(np.abs((-8.0 * xg_fine**3 + 12.0 * xg_fine) * np.exp(-xg_fine**2))))
    x_grid = np.linspace(-4.5, 4.5, 601)
    t_gauss = operators.trotter_operator_gaussian(x_grid, f_test, sigma=1.0)

    n_grid = np.array([2, 4, 8, 16, 32, 64, 128, 256, 512])
    err_trotter_rad = np.array([operators.trotter_rademacher_sup_error(int(n), f_test, x_grid, t_gauss) for n in n_grid])
    err_trotter_asym = np.array([operators.trotter_bernoulli_sup_error(int(n), 0.2, f_test, x_grid, t_gauss) for n in n_grid])
    # Borne de Trotter pour Bernoulli(0.2) : E[|X|^3] = (0.2*(0.8)^3 + 0.8*(0.2)^3) / (0.16)^(3/2) = 1.7
    p_b = 0.2
    e_x3_asym = (p_b * (1 - p_b) ** 3 + (1 - p_b) * p_b**3) / ((p_b * (1 - p_b)) ** 1.5)
    e_z3 = float(2.0 * np.sqrt(2.0 / np.pi))
    trotter_bound = (f3_inf / 6.0) * (e_x3_asym + e_z3) / np.sqrt(n_grid)
    d_kolm = np.array([operators.kolmogorov_distance_rademacher(int(n)) for n in n_grid])

    ax.loglog(n_grid, trotter_bound, color=COLORS["crimson"], ls="--", lw=1.4, label=r"Borne Trotter $O(n^{-1/2})$")
    ax.loglog(n_grid, err_trotter_asym, color=COLORS["amber"], marker="^", ms=4.5, lw=1.8,
              label=r"$\|T_{S_n}f - T_G f\|_\infty$ ($\mathcal{B}(0.2)$, $\sim n^{-1/2}$)")
    ax.loglog(n_grid, err_trotter_rad, color=COLORS["navy"], marker="o", ms=4.5, lw=1.8,
              label=r"$\|T_{S_n}f - T_G f\|_\infty$ (Rademacher, $\sim n^{-1}$)")
    ax.loglog(n_grid, d_kolm, color=COLORS["teal"], marker="s", ms=4.2, lw=1.6, label=r"$d_K(S_n, \mathcal{N}(0,1))$ ($\sim n^{-1/2}$)")
    ax.set_title("(a) TCL opératoriel de Trotter & Berry–Esseen")
    ax.set_xlabel(r"$n$")
    ax.set_ylabel(r"Erreur")
    ax.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=7.6)

    # Panel B : Lissage gaussien du TCL discret (d_TV = 1 sans lissage vs d_TV -> 0 avec G_eps)
    ax = axes[1]
    n_sm = np.array([2, 4, 8, 16, 32, 64, 128, 256])
    ax.loglog(n_sm, np.ones_like(n_sm, dtype=float), color=COLORS["crimson"], lw=2.0, ls="--",
              label=r"Sans lissage : $d_{\mathrm{TV}}(S_n, G) \equiv 1$")
    tv_results = {}
    for eps, col, mk in [(0.15, COLORS["amber"], "^"), (0.35, COLORS["teal"], "s"), (0.7, COLORS["navy"], "o")]:
        tv_vals = np.array([operators.smoothed_clt_tv_rademacher(int(n), eps) for n in n_sm])
        ax.loglog(n_sm, tv_vals, color=col, marker=mk, ms=4.3, lw=1.7,
                  label=rf"$d_{{\mathrm{{TV}}}}(S_n \star G_{{{eps}}}, G \star G_{{{eps}}})$")
        tv_results[f"eps={eps}"] = {"n=16": float(tv_vals[3]), "n=256": float(tv_vals[-1])}
    ax.set_title(r"(b) Régularisation du TCL en variation totale")
    ax.set_xlabel(r"$n$")
    ax.set_ylabel(r"Distance en variation totale $d_{\mathrm{TV}}$")
    ax.set_ylim(1e-4, 2.0)
    ax.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=8.0)

    # Panel C : Polynômes de Bernstein (Chemin Thm 2.5.1) — régulier C^2 (1/n) vs non-lisse (1/sqrt(n))
    ax = axes[2]
    n_bern = np.array([4, 8, 16, 32, 64, 128, 256, 512])
    xb = np.linspace(0.0, 1.0, 1001)
    f_smooth = lambda u: np.sin(np.pi * u)
    f_kink = lambda u: np.abs(u - 0.5)
    err_smooth = np.array([float(np.max(np.abs(operators.bernstein_operator(f_smooth, xb, int(n)) - f_smooth(xb)))) for n in n_bern])
    err_kink = np.array([float(np.max(np.abs(operators.bernstein_operator(f_kink, xb, int(n)) - f_kink(xb)))) for n in n_bern])
    # Voronovskaya asymptotique pour sin(pi x) : sup |x(1-x)/2 * (-pi^2 sin(pi x))| / n = pi^2 / (8 n)
    voro_asymp = (np.pi**2 / 8.0) / n_bern

    ax.loglog(n_bern, err_kink, color=COLORS["crimson"], marker="s", ms=4.3, lw=1.7,
              label=r"$f(x)=|x-\frac{1}{2}|$ ($\sim n^{-1/2}$)")
    ax.loglog(n_bern, err_smooth, color=COLORS["navy"], marker="o", ms=4.3, lw=1.7,
              label=r"$f(x)=\sin(\pi x)$ ($\sim n^{-1}$)")
    ax.loglog(n_bern, voro_asymp, color=COLORS["teal"], ls="--", lw=1.5,
              label=r"Voronovskaya $\frac{\pi^2}{8n}$")
    ax.set_title(r"(c) Opérateurs de Bernstein $B_n f$ (Thm 2.5.1)")
    ax.set_xlabel(r"Degré $n$")
    ax.set_ylabel(r"$\|B_n f - f\|_\infty$")
    ax.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=8.0)

    fig.tight_layout()
    save_figure(fig, "fig4_trotter_clt_smoothing")

    slope_trotter_rad = float(np.polyfit(np.log(n_grid[-5:]), np.log(err_trotter_rad[-5:]), 1)[0])
    slope_trotter_asym = float(np.polyfit(np.log(n_grid[-5:]), np.log(err_trotter_asym[-5:]), 1)[0])
    slope_bern_smooth = float(np.polyfit(np.log(n_bern[-5:]), np.log(err_smooth[-5:]), 1)[0])
    slope_bern_kink = float(np.polyfit(np.log(n_bern[-5:]), np.log(err_kink[-5:]), 1)[0])
    return {
        "trotter_rademacher_slope": round(slope_trotter_rad, 4),
        "trotter_asymmetric_slope": round(slope_trotter_asym, 4),
        "trotter_rademacher_error_n256": float(err_trotter_rad[-2]),
        "trotter_asymmetric_error_n256": float(err_trotter_asym[-2]),
        "kolmogorov_rademacher_n256": float(d_kolm[-2]),
        "smoothed_tv": tv_results,
        "bernstein_smooth_slope": round(slope_bern_smooth, 4),
        "bernstein_kink_slope": round(slope_bern_kink, 4),
    }


def exp5_probability_metrics() -> dict:
    """Figure 5 : Hiérarchie des distances sur P(R) : d_TV, d_K, W_1, W_2 et MMD_{H^1}."""
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.7))

    # Panel A : Approximation de l'unité gaussienne N(0, eps^2) -> delta_0
    ax = axes[0]
    eps_vals = np.geomspace(1e-3, 1.0, 18)
    recs_a = [metrics.metrics_gaussian_to_dirac(float(e)) for e in eps_vals]

    ax.loglog(eps_vals, [r["tv"] for r in recs_a], color=COLORS["crimson"], ls="--", lw=2.0, label=r"$d_{\mathrm{TV}} \equiv 1$")
    ax.loglog(eps_vals, [r["kolmogorov"] for r in recs_a], color=COLORS["amber"], ls="-.", lw=1.9, label=r"$d_K \equiv 1/2$")
    ax.loglog(eps_vals, [r["mmd_h1"] for r in recs_a], color=COLORS["plum"], marker="D", ms=4.2, lw=1.8, label=r"$\mathrm{MMD}_{H^1} = \|\cdot\|_{H^{-1}}$ ($\sim \varepsilon^{1/2}$)")
    ax.loglog(eps_vals, [r["w2"] for r in recs_a], color=COLORS["navy"], marker="o", ms=4.2, lw=1.8, label=r"$W_2 = \varepsilon$")
    ax.loglog(eps_vals, [r["w1"] for r in recs_a], color=COLORS["teal"], marker="s", ms=4.0, lw=1.7, label=r"$W_1 = \varepsilon\sqrt{2/\pi}$")
    ax.set_title(r"(a) Suite régularisante $\mathcal{N}(0, \varepsilon^2) \Rightarrow \delta_0$")
    ax.set_xlabel(r"Échelle $\varepsilon$")
    ax.set_ylabel(r"Distance à $\delta_0$")
    ax.set_ylim(5e-4, 2.5)
    ax.legend(loc="lower right", frameon=True, framealpha=0.93, fontsize=8.5)

    # Panel B : Perturbation non uniformément intégrable nu_n = (1-1/n)N(0,1) + (1/n)delta_n -> N(0,1)
    ax = axes[1]
    n_vals = np.geomspace(2.0, 200.0, 18)
    recs_b = [metrics.metrics_outlier_perturbation(float(n)) for n in n_vals]

    ax.loglog(n_vals, [r["w2"] for r in recs_b], color=COLORS["crimson"], marker="^", ms=4.5, lw=1.9,
              label=r"$W_2(\nu_n, \gamma) \sim \sqrt{n} \to +\infty$")
    ax.loglog(n_vals, [r["w1"] for r in recs_b], color=COLORS["amber"], marker="s", ms=4.3, lw=1.9,
              label=r"$W_1(\nu_n, \gamma) \to 1$ (non-$L^1$-UI)")
    ax.loglog(n_vals, [r["tv"] for r in recs_b], color=COLORS["navy"], marker="o", ms=4.2, lw=1.8,
              label=r"$d_{\mathrm{TV}}(\nu_n, \gamma) = 1/n \to 0$")
    ax.loglog(n_vals, [r["kolmogorov"] for r in recs_b], color=COLORS["teal"], ls="--", lw=1.8,
              label=r"$d_K(\nu_n, \gamma) = \Phi(n)/n \to 0$")
    ax.loglog(n_vals, [r["mmd_h1"] for r in recs_b], color=COLORS["plum"], marker="D", ms=4.0, lw=1.7,
              label=r"$\mathrm{MMD}_{H^1}(\nu_n, \gamma) = O(1/n) \to 0$")
    ax.axhline(1.0, color=COLORS["amber"], ls=":", alpha=0.6)
    ax.set_title(r"(b) Perturbation non-UI $\nu_n = (1-\frac{1}{n})\gamma + \frac{1}{n}\delta_n \Rightarrow \gamma$")
    ax.set_xlabel(r"$n$")
    ax.set_ylabel(r"Distance à $\gamma = \mathcal{N}(0, 1)$")
    ax.legend(loc="lower left", frameon=True, framealpha=0.93, fontsize=8.3)

    fig.tight_layout()
    save_figure(fig, "fig5_probability_metrics")

    slope_mmd_dirac = float(np.polyfit(np.log(eps_vals[:7]), np.log([r["mmd_h1"] for r in recs_a[:7]]), 1)[0])
    return {
        "gaussian_to_dirac_eps_0.01": metrics.metrics_gaussian_to_dirac(0.01),
        "mmd_h1_dirac_slope": round(slope_mmd_dirac, 4),
        "outlier_n100": metrics.metrics_outlier_perturbation(100.0),
    }


def exp6_kde_and_haar_martingale() -> dict:
    """Figure 6 : Parzen-Rosenblatt (biais-variance, vitesse n^{-4/5}) & martingale de Haar."""
    rng = np.random.default_rng(42)
    target = empirical.GaussianMixture1D(
        weights=(0.4, 0.6),
        means=(-1.5, 1.5),
        stds=(0.55, 0.85),
    )

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4))

    # Panel A : 3 régimes de fenêtre h pour n = 500
    ax = axes[0]
    x_plot = np.linspace(-4.2, 4.8, 800)
    samples = target.sample(500, rng)
    h_opt_500, mise_opt_500 = target.optimal_bandwidth(500)
    ax.plot(x_plot, target.pdf(x_plot), color="black", lw=2.0, label=r"Densité cible $f$")
    ax.plot(x_plot, empirical.kde_evaluate(x_plot, samples, 0.06, "gaussian"),
            color=COLORS["crimson"], lw=1.1, alpha=0.85, label=r"Sous-lissage ($h=0.06$)")
    ax.plot(x_plot, empirical.kde_evaluate(x_plot, samples, h_opt_500, "gaussian"),
            color=COLORS["navy"], lw=1.9, label=rf"Optimal ($h^\star={h_opt_500:.2f}$)")
    ax.plot(x_plot, empirical.kde_evaluate(x_plot, samples, 0.95, "gaussian"),
            color=COLORS["teal"], lw=1.7, ls="--", label=r"Sur-lissage ($h=0.95$)")
    ax.set_title(r"(a) Estimateur $\widehat{f}_{n,h} = \widehat{\mu}_n \star G_h$ ($n=500$)")
    ax.set_xlabel(r"$x$")
    ax.set_ylabel(r"Densité")
    ax.set_ylim(0, 0.41)
    ax.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=8.0)

    # Panel B : Compromis Biais^2 / Variance exact (Marron-Wand) + Monte Carlo + vitesse minimax n^{-4/5}
    ax = axes[1]
    h_grid = np.geomspace(0.04, 1.2, 80)
    mises, biases, variances = zip(*(target.exact_kde_mise(500, float(h)) for h in h_grid))
    ax.loglog(h_grid, mises, color=COLORS["navy"], lw=2.0, label=r"MISE exact ($n=500$)")
    ax.loglog(h_grid, biases, color=COLORS["teal"], ls="--", lw=1.6, label=r"$\mathrm{Biais}^2 = \|G_h \star f - f\|_{L^2}^2$")
    ax.loglog(h_grid, variances, color=COLORS["amber"], ls="-.", lw=1.6, label=r"Variance $\approx \|G\|_{L^2}^2/(nh)$")

    # Vérification Monte Carlo sur 8 valeurs de h
    h_mc = np.geomspace(0.06, 0.9, 8)
    x_int = np.linspace(-5.5, 6.0, 501)
    mc_mises = [empirical.empirical_mise_mc(target, 500, float(h), 40, rng, x_int, "gaussian") for h in h_mc]
    ax.loglog(h_mc, mc_mises, color=COLORS["crimson"], marker="o", ls="none", ms=5.0, label="Monte Carlo (40 tirages)")
    ax.axvline(h_opt_500, color=COLORS["navy"], ls=":", alpha=0.65)
    ax.set_title("(b) Compromis biais–variance ($n=500$)")
    ax.set_xlabel(r"Fenêtre $h$")
    ax.set_ylabel(r"Erreur quadratique intégrée (MISE)")
    ax.set_ylim(5e-4, 0.25)
    ax.legend(loc="upper center", frameon=True, framealpha=0.92, fontsize=7.8)

    # Panel C : Martingale conditionnelle de Haar P_m f = E[f | F_m] (Chemin Ex. 5.3.2 <-> Lévy Thm 4.21)
    ax = axes[2]
    f_haar = lambda u: np.sin(2.0 * np.pi * u) + 0.6 * np.abs(u - 0.35)
    xh = np.linspace(0.0, 1.0, 1000)
    ax.plot(xh, f_haar(xh), color="black", lw=2.0, label=r"$f(u)$ sur $[0,1]$")
    for lvl, col, lw in [(2, COLORS["amber"], 1.5), (3, COLORS["teal"], 1.5), (5, COLORS["navy"], 1.3)]:
        _, means = empirical.haar_dyadic_projection(f_haar, lvl)
        ax.plot(xh, empirical.eval_piecewise_dyadic(xh, means), color=col, lw=lw,
                label=rf"$P_{lvl} f = \mathbb{{E}}[f \mid \mathcal{{F}}_{lvl}]$ ($2^{lvl}$ cellules)")
    ax.set_title(r"(c) Martingale de Haar $P_m f \to f$ (Ex. 5.3.2 / Thm 4.21)")
    ax.set_xlabel(r"$u \in [0, 1]$")
    ax.set_ylabel(r"Valeur")
    ax.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=8.0)

    fig.tight_layout()
    save_figure(fig, "fig6_kde_and_haar_martingale")

    # Vérification de la pente minimax MISE*(n) ~ n^{-4/5} et h*(n) ~ n^{-1/5}
    n_scaling = [100, 300, 1000, 3000, 10000, 30000]
    h_stars = []
    mise_stars = []
    for n in n_scaling:
        hs, ms = target.optimal_bandwidth(n)
        h_stars.append(hs)
        mise_stars.append(ms)
    slope_h = float(np.polyfit(np.log(n_scaling[-4:]), np.log(h_stars[-4:]), 1)[0])
    slope_mise = float(np.polyfit(np.log(n_scaling[-4:]), np.log(mise_stars[-4:]), 1)[0])

    haar_stats = empirical.haar_martingale_l2_errors(f_haar, max_level=8)
    return {
        "kde_n500_h_star": h_opt_500,
        "kde_n500_mise_star": mise_opt_500,
        "kde_scaling_h_slope": round(slope_h, 4),
        "kde_scaling_mise_slope": round(slope_mise, 4),
        "kde_n10000_h_star": h_stars[4],
        "kde_n10000_mise_star": mise_stars[4],
        "haar_l2_error_level0": float(haar_stats["errors_l2"][0]),
        "haar_l2_error_level4": float(haar_stats["errors_l2"][4]),
        "haar_l2_error_level8": float(haar_stats["errors_l2"][8]),
    }


def main() -> None:
    configure_matplotlib()
    print("[1/6] Expérience 1 : Approximations de l'unité & Heaviside...")
    r1 = exp1_mollifiers_and_heaviside()
    print("[2/6] Expérience 2 : Convergence vague vs étroite & Prokhorov...")
    r2 = exp2_prokhorov_vague_vs_narrow()
    print("[3/6] Expérience 3 : Mesure de Cantor & noyaux de Fejér/Dirichlet...")
    r3 = exp3_cantor_and_fejer()
    print("[4/6] Expérience 4 : Méthode de Trotter, TCL lissé & Bernstein...")
    r4 = exp4_trotter_clt_and_bernstein()
    print("[5/6] Expérience 5 : Distances de probabilité (TV, K, W1, W2, MMD_H1)...")
    r5 = exp5_probability_metrics()
    print("[6/6] Expérience 6 : KDE Parzen-Rosenblatt & martingale de Haar...")
    r6 = exp6_kde_and_haar_martingale()

    summary = {
        "exp1_mollifiers": r1,
        "exp2_prokhorov": r2,
        "exp3_cantor_fejer": r3,
        "exp4_trotter_bernstein": r4,
        "exp5_metrics": r5,
        "exp6_kde_haar": r6,
    }
    out_path = RES_DIR / "summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Terminé ! Figures sauvegardées dans {FIG_DIR} et résultats dans {out_path}.")


if __name__ == "__main__":
    main()
