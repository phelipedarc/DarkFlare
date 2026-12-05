# Audit: Tagawa et al. (2024), "Shock Cooling and Breakout Emission for Optical Flares Associated with Gravitational Wave Events" (arXiv:2310.18392) — `tgw24`

Code audited: `models/tagawa24/TGW24_Model.py` (`lightcurve_tgw24_model`, `temperature_bb` and helpers).
Legacy reference: `tests/data/legacy/tgw24.npz` (two cases, z = 0.2825, D_L = 1467 Mpc as hard-coded in the script).

## The paper's model

A jet from the accreting merger remnant is reoriented at merger and drills through the AGN disk; the shocked gas (cocoon) breaks out and then expands. The paper fits the Graham et al. (2023) flares **inversely** (observables → disk properties, §2.2.2, §2.3.2). The package needs the **forward** model (disk properties → light curve), which follows from the same equations:

| Step | Equation | Code |
|---|---|---|
| Capture rate ṁ_BHL = f_c r_w r_h ρ (c_s² + v_BH² + v_sh²)^{1/2} ≈ f_c r_h ρ r_Hill H Ω | eq. 1 (first line, with the paper's approximation r_w(c_s²+v_sh²)^{1/2} ≈ r_Hill H Ω) | uses the normalised second line, which assumes r_h = r_Hill (r_Hill < H) |
| Jet power L_j = η_j ṁ c², with f_jet/BHL ≡ f_c f_acc η_j | eq. 2 | η_j = 0.49, f_acc = 0.5, f_c = 10 ⇒ **f_jet/BHL = 2.45** although the comment says 30 (T4) |
| Head velocity β_h⁵ = L_j/(ρ t_break² θ₀⁴ c⁵), t_break = (3/5) H f_corr/(β_FS c), β_FS = (7/6) β_h ⇒ closed form β_h³ = L_j / (ρ θ₀⁴ c⁵ [(3/5)(6/7) H f_corr/c]²) | eqs. 3–4 | ✓ same closed form |
| Cocoon β_c = β_h θ₀; m_BO = 2π H³ f_corr³ θ₀² ρ; e_BO = ½ m_BO β_c² c² | eqs. 5–6 | ✓ |
| t_diff = (κ m_BO / 4π c v_ej)^{1/2}; R_diff = v_ej t_diff | eq. 9 | ✓ |
| R_BO = (V_BO/4π)^{1/3}, V_BO = m_BO/ρ | §2.2.1 | R_BO from eq. 12; identical (both are mass conservation) ✓ |
| L_SC = e_BO R_BO / (t_diff R_diff) | eq. 11 | ✓ |
| T_BB = (u_γ/a)^{1/4}, u_γ = L_SC τ_ej / (4π R_diff² c), τ_ej = c/v_ej | eqs. 15–16 | ✓ |
| T_BB,0 = (7 ρ β_c² c² / 2a)^{1/4} | eq. 25 | ✓ |
| L(t′), T(t′) with t′ = t − t_break: plateau to t_pl = 1/(β_c² c κ ρ), planar decline to t_sph = R_BO/(β_c c), spherical phase to t_diff, then cooling envelope | eqs. 23–24 | phases ✓, but see T2, T3, T6, T8 |

## Checks against the paper

- **Table 2 is reproduced by the forward chain** when it is given Table 1 masses and Table 2's R_BH, h_AGN, ρ_AGN and f_jet/BHL (θ₀ = 0.2, f_corr = 3). For pairs 1, 4, 5, 9 and 11: β_c within 10–25 %, L_jet within a factor 1.5, T_BB within 15 %, t_break within a factor 2, and the ZTF-band luminosity (eq. 17) within 0.2 dex of Table 1. t_diff comes out 25–65 % longer than the observed durations; Table 2 rounds h and ρ to one digit and t_diff ∝ H^{3/2} ρ^{1/2} β_c^{-1/2}. Pair 6 gives β_h ≈ 4 (relativistic), consistent with the paper calling it unrealistic.
- With eq. 1's general form, r_h = min(r_Hill, H), L_jet matches Table 2 better than with the normalised second line (pair 1: 1.0×10⁴⁸ vs 1.3×10⁴⁸; Table 2: 1×10⁴⁸).
- The ZTF-band luminosity that reproduces Table 1 is eq. 17 **as printed**, which is π too low (see finding 4).

## Findings

| # | Where | Finding | Effect |
|---|---|---|---|
| 1 | eq. 24, last row | T = T_BB (t′²/t_diff² − 1)^{−1/2} diverges at t′ = t_diff, contradicting the stated smooth matching (§2.4) and Fig. 3b, where T keeps falling as ~t′^{−0.4…−0.5} past t_diff | typo; the code implements it literally (but does not use it for the SED, T2) |
| 2 | §2.4 | n and n_T are "determined so that L and T evolve smoothly at t_diff", so they depend on the parameters | code hard-codes n = −0.038, n_T = −0.338 (T3) |
| 3 | eq. 1 | the normalised second line holds only when r_Hill < H; at the paper's radii r_Hill/H ≈ 0.8–1.5 | ≤ 30 % in L_j here; larger elsewhere |
| 4 | eq. 17, Fig. 3c | ∫ 2hν³/c²/(e^{hν/kT}−1) dν over all ν equals σT⁴/π, so the band fraction lacks a factor π | Table 1 luminosities are matched only without the π, so Table 2 assumes optical luminosities π too low; Fig. 3c is also π (1.24 mag) too faint: the forward model gives a pair-1 g-band peak of 16.6 mag at 3 Gpc, the figure 17.9 |
| 5 | §2.4, Fig. 3 | the thermal model is valid only while τ_ej > 1, i.e. t′ < t_diff/√β_c (≈ 2.2 t_diff for β_c = 0.2) | the light curve after that is not defined |
| 6 | §2.3, §3.2 | the jet-head breakout scenario explains the optical flares with **non-thermal** emission whose SED is in Paper I (Tagawa et al. 2023b), not here | not implementable from this paper |

## Original code vs paper

| # | Finding | Effect |
|---|---|---|
| T1 | "i" band (and "Clear") load `lsst2023-u` | i-band light curve is actually u |
| T2 | the SED uses T_eff = (L/4πσR_diff²)^{1/4} at a fixed R_diff for all times, not T(t′) of eq. 24 | colours differ; T_BB/T_eff = (4β_c)^{−1/4} at t_diff |
| T3 | n = −0.038, n_T = −0.338 hard-coded | L discontinuous at t_diff for most parameters |
| T4 | f_jet/BHL = 2.45 (f_acc = 0.5) while the comment says 30; not a parameter | jet power 12 times below the comment; Table 2 ranges 2–3000 |
| T5 | three-zone Shakura–Sunyaev disk (`audits/disk.md` D1–D3); α = 0.1 | at the paper's radii (10³–6×10⁴ r_g) the disk is in the middle/outer zones, so the open inner-zone questions (D1, D3) do not matter here |
| T6 | output only for t′ > t_sph; the time axis is t′ (no t_break offset) | breakout plateau and planar phase dropped (X-ray, mostly irrelevant in the optical) |
| T7 | no (1+z) time dilation; z = 0.2825 and D_L = 1467 Mpc hard-coded, while the grid loops over `zrs_range` without using it | all grid redshifts are the same light curve |
| T8 | blackbody flux B_λ 4πR²/4πD² (S1) | 1.24 mag too faint |
| T9 | AGN baseline: one sphere of radius R_BH at T = 6×10⁵ (M/10⁸)^{+1/4} ṁ^{1/4} (R/r_s)^{−3/4} (S2) | AGN far fainter than a disk |
| T10 | visibility: a point is kept only where the flare is brighter than that AGN sphere in g; the same g-band mask is applied to r and "i" | legacy rule |

## Decisions (confirmed 2026-12-04)

| Choice | Decision |
|---|---|
| Model direction | forward: disk at the merger radius → light curve, from eqs. 1–16, 23–25 |
| Temperature after t_diff | T = T_BB (t′/t_diff)^{−1/2}: continuous, follows Fig. 3b (finding 1) |
| After τ_ej = 1 | the formulas continue (smooth for gradients); t_thin = t_diff/√β_c is returned by `Tagawa2024.cocoon` |
| Disk | Sirko & Goodman table by default, for consistency with the other models; `disk="ss"` (three-zone Shakura–Sunyaev, α = 0.1, the paper's choice) and `disk="free"` available |
| Capture rate | eq. 1 with r_h = min(r_Hill, H) (finding 3); `capture="normalised"` gives the second line |
| n, n_T | solved for continuity of L and T at t_diff (§2.4); n clipped to [−0.5, 5] where no physical solution exists (L stays continuous) |
| Phases | all, from t′ = t − t_break = 0 (plateau, planar, spherical, cooling envelope) |
| Photosphere | T from eq. 24, R from L = 4πR²σT⁴ |
| Parameters | f_jet/BHL (default 30, loguniform [1, 300]: the paper's feasibility limit), f_corr (3, uniform [1, 5] ≈ [1, 1/θ₀]), θ₀ (0.2 rad, loguniform [0.05, 0.5]); κ_ej = 0.4 cm² g⁻¹ fixed |
| AGN baseline / visibility | Shakura–Sunyaev disk, 6–10⁴ r_g; flare > 10 % of the AGN band flux (the Graham et al. 2023 cut) |
| Jet-head breakout scenario | not implemented (non-thermal SED from Paper I, finding 6) |

## Verification

- `legacy=True` matches the recorded outputs of the original code to < 0.0013 mag where brighter than 40 mag, with identical visibility masks; H, ρ, v_ej, t_pl, t_sph, t_diff, t_break agree to 10⁻¹².
- Table 2 pair 1 from its own inputs: β_c = 0.17 (0.2), L_jet = 1.0×10⁴⁸ erg/s (1×10⁴⁸), T_BB = 1.38×10⁴ K (1.4×10⁴), t_break = 0.85 d (0.9).
- Fig. 3 pair 1: plateau 7×10⁴⁸ erg/s at 6×10⁵ K until 280 s, planar decline to t_sph = 1.9×10⁵ s; the continuity condition gives n = −0.039, the value hard-coded in the original code (−0.038); g-band peak at t_diff, π brighter than the figure (finding 4).
- L and T continuous at t_pl, t_sph and t_diff to 10⁻⁹; NumPy and JAX agree to 10⁻⁹ with finite gradients. 300 points: ≈ 14 ms NumPy, ≈ 1.3 ms JAX.
