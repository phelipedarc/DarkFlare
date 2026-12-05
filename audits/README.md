# Audits: original code vs papers

One file per model. Each lists every equation, the paper's form, the original code's form, the effect on the light curve, and the decision (paper default; `legacy=True` keeps the code's behaviour).

Findings below come from reading the code only. They are confirmed or dropped when each paper is checked.

## Shared by several scripts

| # | Where | Finding | Effect |
|---|---|---|---|
| S1 | `MCK19/grid_generator_MCK19.py`, `tagawa24/TGW24_Model.py` (`plancks_law`) | Flux = B_λ · 4πR² / 4πD²; a sphere emits πB_λ per unit area, so a factor π is missing (flare and AGN baseline) | flare 1.24 mag too faint |
| S2 | MCK19, Tagawa24 (`temperature_unperturbed_agndisk`) | AGN baseline = single-temperature sphere of radius r_bh, T = 6×10⁵ (M/10⁸)^¼ ṁ^¼ r^{-3/4} K (r in R_g); gives 270–1600 K at 10³–5×10³ R_g | AGN baseline far fainter than a real disk, so the visibility cut almost never applies |
| S3 | all | Absolute magnitudes for TEGLON computed as m − 5(log₁₀ D_L/pc − 1), no K-correction | outside the model; the package returns observed fluxes |
| S4 | all | Light curves cut at 400 or 450 days and padded with NaN or 30.01 | legacy only; package returns 0 µJy when no emission |

## McKernan 2019 (`mck19`) — checked against the paper: see `mck19.md` and `graham20.md`

M1, M2, M5, M6, S1 and S2 confirmed; M3 and M4 are Graham et al. (2020) ingredients mixed into the MCK19 code.

| # | Finding | Effect |
|---|---|---|
| M1 | Rise sin²(πt/2t_ram) and decay exp(−t/t_dec) applied to magnitudes, not flux | shape differs; decay runs to > 60 mag (recorded in the legacy reference) |
| M2 | T_flare = 10⁵ (v_kick / 100 km s⁻¹) K | 2×10⁵ K at 200 km/s; check against paper |
| M3 | Emitting radius = bound-gas radius 0.34 (q/10⁻⁶)^{2/3} (r/10³)^{-1} (v/200)^{-2} R_H (Graham+20 scaling), while duration uses R_H / v_kick | mixed radii; check |
| M4 | t_ram fixed to 20 (M_bh/100) (v/200)^{-3} days (Graham+20), not R/v | check |
| M5 | Disk properties hard-coded at ṁ = 0.05 inside `M_hill` and the AGN baseline; the `rho` argument is ignored | parameter has no effect |
| M6 | Visibility decided once from the g-band peak vs AGN; flare dropped entirely if t_ram > 400 d | legacy rule |

## Graham 2023 (`graham23`) — checked against the paper: see `graham23.md`

No original code. Same Bondi engine as Graham 2020; no ram phase, no diffusion, flare ends at the τ = 1 exit time.

## Tagawa 2024 (`tgw24`) — checked against the paper: see `tgw24.md`

T1–T7 confirmed; more in `tgw24.md` (T8–T10 and paper findings 1–6).

| # | Finding | Effect |
|---|---|---|
| T1 | "i" band (and "Clear") load `lsst2023-u` | i-band light curve is actually u |
| T2 | Photosphere radius fixed at R_diff for all times; T from L via Stefan–Boltzmann at R_diff, while T_bb from the breakout formulae is computed but unused for the SED | check which T the paper uses per phase |
| T3 | Spectral exponents with n = −0.038, n_t = −0.338 hard-coded | check against the paper's density profile |
| T4 | f_acc = 0.5 hard-coded although the comment says f_jet,BHL = 30 ⇒ f_acc = 6 | jet power factor 12 |
| T5 | Three-zone SS disk (see `disk.md`, D1–D3) | inner-zone density wrong by m² |
| T6 | Light curve starts only after t_sph; breakout phase dropped | check |
| T7 | Per-point visibility vs a single-temperature AGN sphere (S2) | legacy rule |

## Rodríguez-Ramírez 2024 (`jrr24`) — checked against the paper: see `jrr24.md`

J1–J6 confirmed; J1 is also in the paper's own figures (its D_L at z = 0.438 is the comoving distance). More in `jrr24.md` (J7–J11 and paper findings 1–7).

| # | Finding | Effect |
|---|---|---|
| J1 | D_L computed as comoving distance (`kind="comoving"`) | flux high by (1+z)², 0.54 mag at z = 0.28 |
| J2 | AGN SED evaluated at observed, not rest-frame, frequency (fixed in JRR25) | AGN colour |
| J3 | AGN SED (Ho 2008 template) rescaled by multiplying log νL_ν by a ratio instead of adding an offset; Lbol/L_Edd hard-coded to 0.1 so the template choice ignores ṁ | AGN SED shape distorted away from 4400 Å |
| J4 | Uses rounded constants (c = 2.9999×10¹⁰, M☉ = 2×10³³, …) | < 1 % |
| J5 | Magnitudes are AGN + flare (total), padded with 30.01 | legacy rule |
| J6 | Flare sampled at 20 points between t_max and t_max + 2.3 t_d only | time sampling, not physics |

## Rodríguez-Ramírez 2025 (`jrr25`) — checked against the paper (v2): see `jrr25.md`

The code implements arXiv:2407.09945**v2**; v1 is a different model. R1, R3, R4, R5 confirmed; R2 revised (the Ho template is the paper's choice). More in `jrr25.md` (R6–R11, paper findings 1–7).

| # | Finding | Effect |
|---|---|---|
| R1 | Upper/lower ejection (`sense = ±1`) chosen with `random.random()` | not reproducible; becomes the option `eruption` |
| R2 | AGN baseline: Ho template (the paper's eqs. 39–41), read at the rest frequency, log multiplied (J3) | ≲ 0.01 dex in the optical |
| R3 | `dataset_discs_comov.h5` not in the repo; the database path cannot run | only the pagn path is reproduced |
| R4 | sdss2010 filters | legacy comparison only |
| R5 | Ejecta mass, volume and energy integrals use 100-step Riemann sums | ≈ 1 % low |

## Chen & Dai 2024 (`chen24`, X-ray family) — checked against the paper: see `chen24.md`

The `models/Chen24` notebook is a stub of a different paper with syntax errors (`kappa =`, `b=`, `term2 - 2*kapppa*Mc`); not used. Implemented from Chen & Dai (2024), ApJ 961, 206; no legacy mode.

## Ma et al. 2024 (`ma24`) — checked against the paper: see `ma24.md`

No original code; no legacy mode. Jet and cocoon dynamics from Chen & Dai (2024); all equations in `darkflare.physics`.
