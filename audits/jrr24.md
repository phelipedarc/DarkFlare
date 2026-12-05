# Audit: Rodríguez-Ramírez et al. (2024), MNRAS 527, 6076, "Optical emission model for Binary Black Hole merger remnants travelling through discs of Active Galactic Nuclei" — `jrr24`

Code audited: `models/JRR24/S231206cc_JUAN_onecocoon_model.py` (`lightcurve_dustextinction_juanPUBLISHED`, `CalcFluxes_juanpublished`, `calcCloud0`, `Ld_A96`, `nulnu`, `H_SS`, `rho_SS`).
Legacy reference: `tests/data/legacy/jrr24.npz` (two cases at z = 0.2825; case 0 starts after the 400-day window).

## The paper's model

A BBH merges above the disk (z₀ > h_d); the kicked remnant enters the disk, accretes, and one of its jet cocoons (jets roughly parallel to the disk) emerges on the observer's side and cools like a supernova envelope.

| Step | Equation | Code |
|---|---|---|
| Entry delay t_ent = (z₀ − h_d)/(v_k cos θ_k) | eq. 1 | ✓ with z₀ = 5 h_d fixed (J8) |
| Jet formation t_j = f_β R_HL/v_k, R_HL = 2GM•/v_k², f_β = 2 | eqs. 2–3 | ✓ |
| Cocoon condition h_d > f_β R_HL | eq. 4 | ✓ |
| E₀ = L_j t_bh, t_bh = 2h_d/(v_k cos θ_k) − f_β R_HL/v_k | eqs. 5–6 | ✓ |
| L_j = Ṁ c², Ṁ = f_acc 4π ρ (GM•)²/(c_s² + v_k²)^{3/2}, f_acc = 0.1 | eqs. 7–8 | c_s dropped (J7) |
| M_c = ρ π r_c² z_H | eq. 9 | ✓ |
| Breakout time t_c: 2h_d − f_β R_HL cos θ_k = r_c/cos θ_k + sin θ_k (z_H − tan θ_k r_c) + t_c v_k cos θ_k; the right side equals r_c cos θ_k + z_H sin θ_k + t_c v_k cos θ_k | eq. 10 | grid search (J10) |
| z_H = c∫β_H dt, r_c = c∫β_c dt, β_H = (1 + L̃^{−1/2})^{−1}, β_c = (θ₀/2) L̃^{1/2}, L̃ = A (L_j/ρθ₀⁴c⁵)^{2/5} t^{−4/5}, A = 0.7 | eqs. 11–14 | closed forms ✓ (checked against numerical integration to 10⁻⁸) |
| R₀ = (3V₀/4π)^{1/3}; E_k = E_th = E₀/2; a T₀⁴ V₀ = E_th; u₀ = (2E_k/M₀)^{1/2} | eqs. 16–20 | ✓ |
| t_d = κM₀/(bcR), b = 4π³/9; t_max = (κM₀/bcu₀)^{1/2} | eqs. 21–22 | b = 13.8 (13.78), κ with m_p (J4) |
| L(t′) = (4π a b c/3) T₀⁴R₀⁴/(κM₀) exp{−[(t′−t_max)²/t_g² + 2R₀(t′−t_max)/(u₀t_g²)]}, t_g² = 2 t_d,0 t_h,0; R = R₀ + u₀ t′ | eq. 23 | ✓ (the prefactor is E_th/t_d,0) |
| T_eff = (L/4πR²σ)^{1/4}; νF_ν = ν′π(R/D_L)² B_ν′(T_eff), ν′ = (1+z)ν | eqs. 24–27 | D_L is the comoving distance (J1) |
| Delay t_pGW = (1+z)(t_ent + t_j + t_c + t_max) | eq. 29 | ✓ |
| AGN: νL_ν = (f_n/l_ref) νL_ν,ref, Ho (2008) template, f_n = 10⁴⁴ (M_s/10⁸)(Ṁ_s c²/L_Edd)(10/f_c), f_c = 3 | eq. 28 | J2, J3 |
| Distinguishable flare: > 50 % of the AGN (|Δm| ≳ 0.5 mag) | §4 | not applied (J5) |

## Checks against the paper

- **Delays (Fig. 4, first SED at t_max)** with the code's disk (FKR, α = 0.3): 16.65, 78.1, 20.9, 104.9 d vs the paper's 16.9, 75.9, 20.7, 100.7 d (≤ 4 %). The original code gives 16.7, 78.4, 20.9, 105.2 d, so the residual is in the paper's own runs, not in the port.
- **Fig. 2 components** (150 M☉, M_s = 3×10⁷ M☉, ṁ = 0.03, a = 5000 R_g, v_k = 1000 km/s, observer frame): t_ent = 45 d, t_j = 1.3 d, t_c = 4.4 d, t_max = 14 d, as in the figure.
- **Fig. 6** (M_s = 5×10⁶ M☉, ṁ = 0.05, a = 5000 R_g, 750 km/s, 100 M☉, g band at t_max): flare/AGN = 0.85 with the code's AGN evaluation; the figure gives r_ν ≈ −0.1…0 (ratio 0.9–1).
- **Fig. 4 SEDs**: the peak frequencies match if the figure's axis is rest-frame (it then lines up with the Ho template, which is rest-frame); the peak νL_ν is 2–2.7 times ours, consistent with the (1+z)² = 2.07 of finding 1. This reading is an inference: the plotting script is not in the repository.
- **Collimated regime (§2.1)**: L̃(t_c) ~ 10⁻³–10⁻² for all cases above, as the paper assumes.

## Findings

| # | Where | Finding | Effect |
|---|---|---|---|
| 1 | §3, footnote 2, Figs. 4, 5, 8 | D_L = 1734.166 Mpc at z = 0.438 is exactly the Planck18 **comoving** distance (D_L = 2494 Mpc); the code computes "D_L" with `kind="comoving"` (J1) | fluxes (1+z)² too bright: 0.79 mag at z = 0.438; in Fig. 8 0.57, 1.02, 1.81 mag at z = 0.3, 0.6, 1.3, so the detection horizons quoted (ZTF z ~ 0.25, DECam 0.9, LSST 1.3; §4.2) are overestimated. Flare/AGN ratios (Fig. 6) and all delays (Figs. 2, 3, 7) are unaffected |
| 2 | §3 | "Shakura & Sunyaev" disk without α; the code uses the gas-pressure/Kramers zone (FKR eq. 5.49) at all radii with α = 0.3 | reproduces the paper's delays; the zone is not checked against the radii used |
| 3 | §3.3, eq. 23 | the flare is switched on at full brightness at t_max (time shifted by t_max, no rise); the unshifted Arnett (1980) sphere with initial thermal energy declines monotonically from emergence | the shift ignores cooling between emergence and t_max: ≈ 0.6 mag brighter in g at the package defaults |
| 4 | eq. 23 vs eq. 26 | t′ denotes both the time since emergence (eq. 23, with R = R₀ + u₀t′) and the rest-frame time since the GW (eq. 26) | notation only; eq. 29 makes the meaning clear |
| 5 | eq. 4 | the cocoon exists only if h_d > f_β R_HL; below, no flare at all | a step in parameter space (slow kicks, heavy remnants, thin disks) |
| 6 | §2.2 | the emerging cocoon expands into vacuum and its R₀ is set from the cylinder volume; vertical stratification and bending are neglected (stated, §5) | model limitation |
| 7 | App. A | the orbit calculation only motivates z₀/h_d ~ 5–100; it is not part of the light-curve model | z₀/h_d is a free parameter |

## Original code vs paper

| # | Finding | Effect |
|---|---|---|
| J1 | D_L from `cu.redshift_distance(Planck18, kind="comoving")` | flux (1+z)² too bright (finding 1) |
| J2 | AGN template evaluated at the observed frequency, F_ν = L_ν(ν_obs)/4πD² (no (1+z), no shift to ν_rest) | AGN colour; in g at z = 0.44 the AGN is 1.4 times fainter than with ν_rest |
| J3 | template rescaled by multiplying log νL_ν by lum_base/lum_ref (not adding the offset); reference at the nearest grid point to 4400 Å; `Lbol_Ledd = 0.1` hard-coded, so always the L/L_Edd = 0.1–1 template; νL_ν between grid points is the geometric mean of the two neighbours (a step function) | ≲ 0.01 dex in the optical, large in the radio |
| J4 | rounded constants (M☉ = 2×10³³ g, c = 2.9999×10¹⁰, G = 6.672×10⁻⁸), κ = σ_T/(μ_e m_p) instead of m_u, b = 13.8 | ≲ 1 % in the cocoon quantities |
| J5 | magnitudes are AGN + flare; points outside the flare padded with 30.01; AGN-only points at 0.5 and 0.99 t_max; the whole curve dropped if the 0.5 t_max point is after 400 d; no 50 % visibility cut | legacy rules |
| J6 | 20 samples from t_max to t_max + 2.3 t_g, then the AGN alone | the decay is truncated at 2.3 t_g |
| J7 | Ṁ uses v_k³ instead of (c_s² + v_k²)^{3/2}; `cs = 50 km/s` defined but unused | < 1 % (c_s ≲ 20 km/s ≪ v_k) |
| J8 | z₀/h_d = 5 (`zz0`), α = 0.3 fixed | not parameters |
| J9 | `lightcurve_dustextinction_juanPUBLISHED` defaults θ_k = 3°, θ₀ = 8°; the paper uses 8° and 15° | defaults only |
| J10 | eq. 10 solved on a fixed grid [0, 1.2 t₀] with step 5×10⁻⁴ t₀, t₀ = (2h_d/cθ₀B^{1/2})^{5/3}; no crossing raises `UnboundLocalError` | 10⁻⁴ accuracy; possible crash |
| J11 | LSST 2016 filters (and SDSS in the paper); `light_curve_Juan_bbhmodel` unpacks 8 values from a 4-tuple when `dust_ext=False` | outside the model |

## Decisions (confirmed 2026-12-04)

| Choice | Decision |
|---|---|
| Disk | Sirko & Goodman table by default (consistency with the other models); `disk="fkr"` (α = 0.3, the paper's code), `"ss"` and `"free"` available |
| Onset | Arnett cooling sphere from the moment the cocoon emerges (`onset="emergence"`): continuous, monotonic L; `onset="t_max"` gives the paper's eq. 23 as printed |
| End of the flare | no cut (the code's 2.3 t_g truncation dropped) |
| AGN baseline | Ho (2008) template for L/L_Edd = 0.1–1 (as the code), normalised by eq. 28 with f_c = 3, in log space, at rest-frame frequency, with (1+z) and D_L |
| Visibility | flare > 50 % of the AGN band flux (§4) |
| D_L | true luminosity distance (finding 1) |
| Eq. 10 | 64 bisection steps in ln t plus two Newton steps (exact, JAX-differentiable through the implicit-function theorem) |
| Parameters | M_s (5×10⁶ M☉), ṁ (0.05), M• (100 M☉), a (5000 R_g), v_k (800 km/s), z₀/h_d (5), θ_k (8°), θ₀ (15°); f_β = 2, f_acc = 0.1, A = 0.7, α_k = ½, X = 0.85 fixed as in the paper |

## Verification

- `legacy=True` matches the recorded outputs of the original code to < 0.0007 mag (LSST 2016 g, r, i) with the same 20 flare samples; photosphere T and R agree to 10⁻¹⁵.
- On the same disk the paper chain agrees with the legacy chain to < 2 % (t_c, M₀, E₀, R₀, T₀, u₀, t_max).
- NumPy and JAX agree to 10⁻¹⁵; JAX gradients finite. 300 points: ≈ 12 ms NumPy, ≈ 1.5 ms JAX.
