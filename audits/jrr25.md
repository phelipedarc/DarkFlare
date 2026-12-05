# Audit: Rodríguez-Ramírez, Nemmen & Bom (2025), "Optical and UV Flares from Binary Black Hole Mergers in Active Galactic Nuclei" (arXiv:2407.09945v2) — `jrr25`

Code audited: `models/JRR25/JRR_II_model_functions_darc.py` (`teglon_lc_JRR_II`, `CalcFluxes_SGcalc`, `SG03_disc_h5`, `calcCloud0`, `Ld_A96`, `FluxtoMag`).
Legacy reference: `tests/data/legacy/jrr25.npz` (four cases at D_L = 526 Mpc: upper, lower, a second upper case, and one failing condition 37).

**Paper version.** The code implements **v2** (26 March 2025). v1 (July 2024) is a different model: uniform disk, a Wilkin bow-shock area (v1 eqs. 14–18) and t_h = t_w/2 instead of the wind breakout time. The code still contains v1's bow-shock solver (`AngleSolver`) but never calls it. Everything below refers to v2.

## The paper's model

| Step | Equation | Code |
|---|---|---|
| Cavity r_cav = a (M•/3M_S)^{1/3} | eq. 1 | ✓ |
| Gaussian disk ρ(s) = ρ_c exp(−s²/2h_d²) | eq. 3 | ✓ |
| Heights s_m = tan θ_k r_cav, s_m,w = s_m + sin θ_k R_HL, s_M,w = h_d, s_M = 2h_d | eqs. 5–6, §II A | ✓ |
| Validity R_HL < h_d and s_m,w < h_d | eqs. 4, 7, 37 | ✓ |
| E₀ = η_w η_in 2π (GM•c)² Σ_E / (sin θ_k v_k (c_s² + v_k²)^{3/2}), Σ_E = ∫_{s_m,w}^{h_d} ρ ds | eqs. 13–14 | c_s dropped (R6); Riemann sum (R5) |
| V₀^±, M₀^± from the wedge areas A (k = tan θ_w / tan θ_k) | eqs. 16–20 | ✓, Riemann sums (R5) |
| t₀ = r_cav/(v_k cos θ_k) + R_HL/v_k + t_bo, t_bo from Weaver et al. (1977) | eqs. 25–26 | ✓ |
| R₀ = (3V₀/4π)^{1/3}, u₀ = (E₀/M₀)^{1/2}, T₀ = (E₀/2a_rV₀)^{1/4} | eqs. 23, 27–28 | ✓ |
| t_ph = (9κM₀/4π³cu₀)^{1/2}, L₀ = a_r c (2πT₀R₀)⁴/(27κM₀), t_g = √2 t_ph | eqs. 30, 32 | b = 13.8, κ with m_p (R8) |
| L(t′) = L₀ exp(−t′²/t_g² − 2R₀t′/(u₀t_g²)) for t′ ≥ t₀ + t_ph | eq. 31 | time measured from t₀ + t_ph (finding 2) |
| Flux, delay, duration | eqs. 34–36 | ✓ |
| AGN: Ho (2008) template, f_n with f_c = 3 | eqs. 39–41 | log multiplied, not shifted (as JRR24 J3) |
| Detectable: r_ν = F_ν/F_ν,host ≥ 0.25 | §III | not applied (R10) |
| Disk: Sirko & Goodman via pagn, outer edge a_max = 10⁴ (M_S/10⁸ M☉)^{−1/2} R_g | §II, eq. A1 | ✓ (pagn solve per call) |

The closed forms used here: ∫_a^b sⁿ e^{−s²/2h²} ds for n = 0, 1, 2 in terms of erf and exp, so the volumes and masses of eqs. 16–19 (quadratics in s times the Gaussian) are exact.

## Checks against the paper

- **Delays (Figs. 4–5)**, upper eruption, θ_k = 10°, M• = 20 M☉, η_in = 0.1, η_w = 0.05, θ_w = 45°, ṁ = 0.025, D_L = 1600 Mpc: all eight printed delays are reproduced to < 1 %. M_S = 10⁶ M☉: 16.2, 11.4, 30.0, 22.6 d vs 16.3, 11.5, 30.3, 22.7 d. M_S = 10⁷ M☉: 42.3, 32.3, 76.8, 62.1 d vs 42.6, 32.5, 77.4, 62.5 d. The original code gives the same values to 0.3 %.
- **Delay components (Fig. 10)**: t_cav dominates and t_ph is small (e.g. 12.7 + 3.0 + 0.25 + 0.23 d for 10⁶ M☉, a = 9000 R_g, 300 km/s), as the paper states.
- **Fig. 6** (10⁶ M☉, a = 9000 R_g, ṁ = 0.025, z = 0.04, SDSS g, onset at t_ph as in the paper): upper flare at 300 km/s peaks 0.47 mag above the AGN at 13.2 d; the figure shows ≈ 0.5 mag at ≈ 14 d. Our AGN baseline is ≈ 0.2 mag brighter than the figure's (reading accuracy of the figure; not resolved).
- **Upper vs lower (§III B)**: lower ejections are more massive, later and longer, as stated.

## Findings

| # | Where | Finding | Effect |
|---|---|---|---|
| 1 | §II A, after eq. 20 | the summary gives s_m,w = tan θ_**w** r_cav + sin θ_k R_HL, contradicting eq. 5 (tan θ_**k**) | typo; eq. 5 used (as the code) |
| 2 | eq. 31 | written in t′ (time since the coalescence) but switched on at t′ = t₀ + t_ph; the decay is meant in the time since t₀ + t_ph, with R = R₀ + u₀(t′ − t₀) (eq. 24) | as printed the flare would start e-folds below L₀; the code uses the time since t₀ + t_ph |
| 3 | eq. 31 | the flare jumps to L₀ at t₀ + t_ph (no rise, Fig. 3); the Arnett (1980) sphere with initial thermal energy declines from t₀ | the shift ignores cooling before t_ph; in Fig. 6's case the g-band peak is ≈ 0.2 mag brighter than the unshifted solution |
| 4 | eq. 30 | "κ_T the Thomson cross section": it is the electron-scattering opacity; X is not given | the code uses X = 0.85 (κ = 0.37 cm²/g) |
| 5 | eqs. 13, 26 | c_s appears in E₀ (eq. 13) but not in t_bo (eq. 26) | ≲ 1 % for v_k ≫ c_s |
| 6 | §II C | ṁ_S down to 0.005 | the shipped SG03 table starts at 0.01 |
| 7 | eqs. 4, 7 | no flare at all when R_HL ≥ h_d or s_m,w ≥ h_d | a cliff in parameter space (slow kicks, heavy remnants) |

Unlike JRR24, the luminosity distance is a real luminosity distance here (the code uses WMAP9 D_L; the paper Planck18).

## Original code vs paper

| # | Finding | Effect |
|---|---|---|
| R1 | upper/lower ejection chosen with `random.random()` | not reproducible; becomes the option `eruption` |
| R2 | AGN baseline is the Ho template (eqs. 39–41), read at the rest-frame frequency (JRR24's J2 fixed) but rescaled by multiplying log νL_ν (JRR24's J3) and as a step function | ≲ 0.01 dex in the optical |
| R3 | `CalcFluxes` reads `dataset_discs_comov.h5`, not in the repository; `teglon_lc_JRR_II` uses `CalcFluxes_SGcalc`, which solves the disk with pagn on each call | only the pagn path is reproduced |
| R4 | SDSS 2010 filters | legacy comparison only |
| R5 | E₀, M₀, V₀ from 100-step left Riemann sums | M₀ ≈ 1.3 %, E₀ ≈ 0.6 % low |
| R6 | E₀ uses v_k⁴ instead of v_k (c_s² + v_k²)^{3/2} | < 1 % |
| R7 | disk at a taken as the geometric mean of the two bracketing pagn radii | negligible (10⁴ points) |
| R8 | rounded constants (M☉ = 2×10³³ g), κ = σ_T/(μ_e m_p), b = 13.8 | < 1 % |
| R9 | `teglon_lc_JRR_II` hard-codes η_w = 0.05, η_in = 0.1, ṁ = 0.05 and D_L = 526 Mpc (S240413p); its redshift argument is unused; its `th_0_deg` argument is θ_w | every grid redshift gives the same light curve |
| R10 | 15 samples from t_max to t_max + 2.5 t_g, then the AGN alone; magnitudes are AGN + flare; the AGN-only point at 0.5 t_max is overwritten by the NaN padding; the curve is dropped if the 0.99 t_max point is after 450 d; no r_th cut | legacy rules |
| R11 | v1's bow-shock solver `AngleSolver` is still in the file, unused | — |

## Decisions (2026-12-04)

| Choice | Decision |
|---|---|
| Paper version | v2 (matches the code) |
| Onset | Arnett cooling from t₀ (`onset="emergence"`), as chosen for `jrr24`; `onset="t_max"` gives eq. 31 as meant (from t₀ + t_ph) |
| Eruption | option `eruption="upper"` (default; Figs. 4–5) or `"lower"` |
| Disk | Sirko & Goodman (table), outer edge a_max (eq. A1) on by default; `"ss"`, `"fkr"`, `"free"` available |
| Integrals | closed form (erf), c_s included as in eq. 13 |
| AGN / visibility | Ho template of eqs. 39–41 (rest frame, log offset), r_ν ≥ 0.25 |
| Parameters | M_S (10⁶), ṁ (0.025), M• (20 M☉), a (9000 R_g), v_k (300 km/s), θ_k (10°), θ_w (45°), η_in (0.1), η_w (0.05): the paper's fiducial values and ranges (§II C); θ_w prior [15°, 75°] chosen here (the paper uses 45° only) |

## Verification

- `legacy=True` (with pagn) matches the recorded outputs to < 0.0007 mag (SDSS g, r, i) with the same flare samples; photosphere T and R agree to 10⁻¹⁵; the window and condition-37 cases are empty as in the code. Without pagn the legacy disk falls back to the table (warning).
- Paper chain vs legacy chain on the same parameters: H, ρ within 2–3 % (table vs direct solve), E₀, M₀ within 5 %, t₀ within 1 %.
- NumPy and JAX agree to 10⁻¹³; gradients finite. 300 points: ≈ 12 ms NumPy, ≈ 1.3 ms JAX.
