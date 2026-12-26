# Approximations de l'unité, Dualité Faible-$\star$ et Convergence en Loi

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-1B4965.svg)](https://www.python.org/)
[![LaTeX](https://img.shields.io/badge/LaTeX-21%20pages-1D6F66.svg)](latex/main.pdf)
[![Tests](https://img.shields.io/badge/pytest-8%20passed-2E7D32.svg)](tests/test_approx_prob.py)
[![License: MIT](https://img.shields.io/badge/License-MIT-A4161A.svg)](LICENSE)

> **Passerelle mathématique et numérique entre les cours de Master 1 de Sorbonne Université** :
> *Bases d'Analyse Fonctionnelle* (**UM4MA305**, CM d'Ayman Moussa ; polycopié de référence de Jean-Yves Chemin) et *Probabilités Approfondies* (**UM4MA311**, Thierry Lévy).

Ce dépôt rassemble un **mémoire mathématique complet en LaTeX** ([`latex/main.pdf`](latex/main.pdf), 21 pages) et une **bibliothèque Python testée** (`src/approx_prob/`) accompagnée de **6 expériences numériques reproductibles** confrontant chaque théorème à des calculs exacts et des simulations.

---

## Idée directrice : l'interface entre analyse forte et convergence faible

En analyse fonctionnelle, les *approximations de l'unité* $(\varphi_\varepsilon)_{\varepsilon > 0}$ servent à régulariser les fonctions de $L^p(\mathbb{R}^d)$ par convolution ($\|\varphi_\varepsilon \star f - f\|_{L^p} \to 0$) et à établir la densité de $\mathcal{D}(\mathbb{R}^d)$. En probabilités approfondies, la *convergence en loi* décrit l'évolution asymptotique des lois de variables aléatoires, culminant dans le théorème de continuité de Paul Lévy et le Théorème Central Limite.

Dès que $\varphi \ge 0$ vérifie $\int \varphi = 1$, la famille $\varphi_\varepsilon(x) = \varepsilon^{-d}\varphi(x/\varepsilon)$ est la loi de $\varepsilon Z$, et un pont structural complet relie les deux cours :

| Chapitre | Cours d'Analyse Fonctionnelle (UM4MA305) | Cours de Probabilités Approfondies (UM4MA311) | Validation numérique (`summary.json`) |
| :--- | :--- | :--- | :--- |
| **1. Suites régularisantes & $\delta_0$** | Thm. 5.4.5, Ex. 5.4.1 (Heaviside), non-fermeture faible-$\star$ de $L^1$ (pp. 104–108) | Convergence en loi $\varepsilon Z \to 0$, Slutsky, lemme de Scheffé et échec en $d_{\mathrm{TV}}$ | Pentes $L^p$ exactes $1/p \in \{1, \tfrac{1}{2}, \tfrac{1}{4}, 0\}$ ; $\|G_\varepsilon \star H - H\|_{L^1} = W_1 = \varepsilon\sqrt{2/\pi}$ |
| **2. Vague vs étroite & Prokhorov** | Séparabilité de $C_0(\mathbb{R}^d)$, compacité faible-$\star$ (Thm. 3.3.4 / Banach–Alaoglu) | Convergence vague vs étroite, tension (*tightness*) et preuve complète de Prokhorov | Masse dans $[-4,4]$ à $n=30$ : tendue $0{,}9666$ vs fuite $0{,}5000$ et $\mathcal{N}(0,30)$ ($0{,}5348$) |
| **3. Fourier, Paul Lévy & divagations** | Noyau gaussien $G_\varepsilon$ (p. 122), $\mathcal{S}'(\mathbb{R}^d)$, noyaux de Dirichlet & Fejér sur $\mathbb{T}$ | **Preuve complète du théorème de continuité de Paul Lévy** (admis dans le cours), mesure de Cantor $\mu_C$ | Récurrence exacte $\|\Phi_{\mu_C}(\pi\cdot 3^m)\| \approx 0{,}466275$ ; Gibbs $8{,}97\%$ supprimé par Fejér |
| **4. TCL opératoriel de Trotter & Bernstein** | Opérateurs sur $(C_0(\mathbb{R}), \|\cdot\|_\infty)$, semi-groupe de la chaleur, Bernstein (Thm. 2.5.1) | **Preuve du TCL sans Fourier** (Trotter 1959), TCL lissé en $d_{\mathrm{TV}}$, Voronovskaya | Pente $-0{,}516$ ($\mathcal{B}(0{,}2)$) vs $-1{,}002$ (Rademacher) ; $d_{\mathrm{TV}}$ lissée chute de $1$ à $2{,}06\times 10^{-4}$ |
| **5. Transport optimal & $\mathrm{MMD}_{H^1}$** | Solution fondamentale de $u - u'' = \delta_0$ (Thm. 8.3.2), noyau reproduisant de $H^1(\mathbb{R})$ | Hiérarchie $d_{\mathrm{TV}}, d_{\mathrm{K}}, W_1, W_2, \mathrm{MMD}_{H^1}$ et rôle de l'intégrabilité uniforme (Chap. 2) | Perturbation $\nu_{100}$ : $d_{\mathrm{TV}} = 0{,}01$, $\mathrm{MMD}_{H^1} = 0{,}00845$, $W_1 = 1{,}00$, $W_2 = 9{,}73$ |
| **6. Parzen–Rosenblatt & martingale de Haar** | Convolution $K_h \star f$, opérateur de moyenne locale dyadique $P_m$ (Ex. 5.3.2) | Mesure empirique $\widehat{\mu}_n \star K_{h_n}$ (MISE exact de Marron–Wand), martingale fermée de Lévy (Thm. 4.21) | Pentes optimales $h^\star \propto n^{-0{,}209}$ et $\mathrm{MISE}^\star \propto n^{-0{,}776}$ ; Haar $L^2$ : $0{,}636 \to 0{,}0048$ |

---

## Aperçu des expériences numériques

### 1. Régularisation de Heaviside et convergence faible-$\star$ vers $\delta_0$
![Approximations de l'unité et régularisation de Heaviside](figures/fig1_mollifiers_heaviside_dirac.png)

### 2. Mesure fractale de Cantor (échec de Riemann–Lebesgue) et noyaux de Dirichlet vs Fejér
![Mesure de Cantor et noyaux de Dirichlet vs Fejér](figures/fig3_cantor_and_fejer.png)

### 3. Preuve opératorielle du TCL (Trotter), lissage gaussien en variation totale et Bernstein
![TCL opératoriel de Trotter, lissage gaussien et opérateurs de Bernstein](figures/fig4_trotter_clt_smoothing.png)

### 4. Hiérarchie des cinq métriques : $d_{\mathrm{TV}}$, $d_{\mathrm{K}}$, $W_1$, $W_2$ et $\mathrm{MMD}_{H^1}$
![Comparaison des cinq distances sur P(R)](figures/fig5_probability_metrics.png)

### 5. Estimateur à noyau de Parzen–Rosenblatt et martingale conditionnelle de Haar
![Estimateur de Parzen-Rosenblatt et martingale de Haar](figures/fig6_kde_and_haar_martingale.png)

*(La figure 2 sur la convergence vague vs étroite et la tension est également disponible dans [`figures/fig2_vague_vs_narrow_tightness.png`](figures/fig2_vague_vs_narrow_tightness.png).)*

---

## Structure du dépôt

```text
approx-unite-convergence-loi/
├── .github/workflows/ci.yml      # Intégration continue : pytest, expériences Python & build LaTeX
├── latex/
│   ├── main.tex                  # Document maître (compatible pdflatex, xelatex, lualatex, tectonic)
│   ├── main.pdf                  # Mémoire compilé (21 pages, 6 figures vectorielles, 15 références)
│   ├── references.bib            # Bibliographie académique complète
│   └── sections/
│       ├── 01_mollifiers_weak_star.tex
│       ├── 02_prokhorov_vague_narrow.tex
│       ├── 03_fourier_levy_cantor.tex
│       ├── 04_trotter_clt_bernstein.tex
│       ├── 05_metrics_wasserstein_mmd.tex
│       └── 06_kde_haar_martingale.tex
├── src/approx_prob/
│   ├── __init__.py
│   ├── kernels.py                # Noyaux (gaussien, Cauchy, bosse C_c^inf), Heaviside, Dirichlet & Fejér
│   ├── metrics.py                # d_TV, d_K, W_1, W_2 et MMD_{H^1} (noyau de Laplace & Plancherel)
│   ├── fourier_cantor.py         # Mesure de Cantor, produit infini caractéristique et lissage fractal
│   ├── operators.py              # Opérateurs de Trotter, TCL lissé en d_TV et polynômes de Bernstein
│   └── empirical.py              # KDE de Parzen-Rosenblatt, MISE exact (Marron-Wand) et martingale de Haar
├── scripts/
│   └── run_all_experiments.py    # Script maître générant les 6 figures (.pdf/.png) et results/summary.json
├── tests/
│   └── test_approx_prob.py       # 8 tests unitaires mathématiques (Parseval, Pythagore, Voronovskaya, etc.)
├── figures/                      # Figures générées (vectorielles PDF pour LaTeX + PNG pour GitHub)
├── results/summary.json          # Valeurs numériques exactes vérifiées et citées dans le mémoire
├── pyproject.toml
├── requirements.txt
└── LICENSE
```

---

## Reproduction complète (Python & LaTeX)

### 1. Environnement Python, tests et régénération des figures

```bash
# Création d'un environnement virtuel et installation en mode éditable
python -m venv .venv
source .venv/bin/activate        # sous Windows PowerShell : .\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"

# Lancer les 8 tests unitaires mathématiques
pytest

# Régénérer toutes les figures (figures/*.pdf, figures/*.png) et results/summary.json
python scripts/run_all_experiments.py
```

### 2. Compilation du mémoire LaTeX

Le document [`latex/main.tex`](latex/main.tex) détecte automatiquement le moteur (`pdflatex`, `xelatex`, `lualatex` ou `tectonic`) :

```bash
cd latex

# Option A : avec tectonic (téléchargement automatique des paquets TeX)
tectonic main.tex

# Option B : avec latexmk / TeX Live classique
latexmk -pdf main.tex

# Option C : chaîne manuelle pdflatex + bibtex
pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```

---

## Auteur & Licence

- **Auteur** : Amine EL MIR — Master 1 Mathématiques et Applications, Sorbonne Université.
- **Licence** : MIT (voir [`LICENSE`](LICENSE)).
