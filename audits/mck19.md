# Audit: McKernan et al. (2019), ApJL 884, L50 — `mck19`

Code audited: `models/MCK19/grid_generator_MCK19.py` (`light_curve_hotspot_McKernan_2019`; the notebook holds copies of the same functions).
Legacy reference: `tests/data/legacy/mck19.npz`.

The code's light curve combines both papers. It takes the delay, emitting radius and rise shape from Graham et al. (2020, `audits/graham20.md`), and the duration from McKernan et al. (2019).

## Paper physics used by the model

| Quantity | McKernan 2019 | Code | Status |
|---|---|---|---|
| Hill radius | R_H = a (q/3)^{1/3}, q = M_b/M_SMBH, a in r_g = GM/c² | same (`duration_flare`, `M_hill`) | ✓ |
| Gas mass in Hill sphere | V_gas = 4/3 π R_H³ − 2/3 π (R_H−H)² [3R_H − (R_H−H)] if R_H ≥ H, else V_Hill (eq. 4); M_Hill = ρ V_gas | same, but only printed (energy), not used in the light curve | ✓ (unused) |
| Kick energy | E_kick = ½ M_Hill v_kick² ≈ 10⁴⁷ erg (M_Hill/M☉)(v/100 km s⁻¹)² | same, printed only | ✓ (unused) |
| **Shock temperature** | T ~ (m_H/k_B) v_kick² ~ O(10⁵) K (v_kick/100 km s⁻¹)² | `1e5 * (v/100 km/s)` K — **linear in v** | ✗ **M2**: at 200 km/s the code gives 2×10⁵ K, the paper 4×10⁵ K |
| Duration | O(R_H/v_kick) | R_H/v_kick, ×(1+z) | ✓ |
| Emergence | t_UV, with duration ≈ 5 t_UV | Graham t_ram = 20 d (M_bh/100)(v/200)⁻³ | ✗ (Graham 2020 timescale) |
| **Emitting area** | hotspot of radius R_H (area ratio (R_H/R_disk)², §2.5) | Graham's bound-gas radius R_bound = 0.34 (q/10⁻⁶)^{2/3}(a/10³)⁻¹(v/200)⁻² R_H | ✗ (Graham 2020 radius) |
| Flux of the hotspot | blackbody at T over the hotspot area | B_λ · 4πR²/(4πD²); **missing π** | ✗ **S1**: −1.24 mag |
| **AGN baseline** | unperturbed thin disk, T(r) = T_max r^{−3/4}, T_max ≈ 6×10⁵ (M/10⁸)^{∓1/4} (ṁ)^{1/4} K, integrated over the disk (R_disk ~ 10⁴ r_g) | single-temperature **sphere of radius a** at T(a); exponent +1/4; ṁ fixed to 0.05 | ✗ **S2**: 270–1600 K, AGN essentially invisible |
| R_H < H | flare obscured: delayed by t_Hill = H²κρ/c, emerges at T_eff ≈ ((3/8)τ + 1/(4τ))^{−1/4} T₀, τ = κΣ/2 | not modelled (prints "weak delayed flare") | missing |
| Light-curve shape | not specified beyond emergence and duration | sin² rise to t_ram, then exp(−(t−t_ram)/t_dur), **applied to magnitudes** | ✗ **M1** |
| Visibility | flux ratio to the AGN disk (5 % threshold in Figs. 1–2) | whole flare dropped if peak g fainter than AGN, or t_ram > 400 d | legacy rule |

Notes:
- The PDF text of T_max is garbled; physically T_max ∝ M^{−1/4} at fixed Eddington ratio (T⁴ ∝ G M Ṁ / R³ with R ∝ M, Ṁ ∝ M). The code uses +1/4. **Confirmed by the paper's figures:** with M^{−1/4} the package reproduces Figs. 1 and 2 (g-band hotspot/AGN ratio, ṁ = 0.1: log ratio −2.09 / +0.01 at log a = 2.7 / 3.75 for 10⁶ M☉, −2.04 / +0.06 for 10⁹ M☉; paper ≈ −2.0 / 0.0 for both). With +1/4 the two masses differ by 4 dex (+0.71 / +2.81 vs −3.41 / −1.31).
- The temperature prefactor: (m_H/k_B)v² is 1.2×10⁶ K at 100 km/s; the paper's "O(10⁵) K" matches the strong-shock Rankine–Hugoniot value 3μm_p v²/(16 k_B) = 1.4×10⁵ K (μ = 0.6). See "T ∝ v²" below.

## T ∝ v_kick² is not a typo (M2)

The paper writes the square four times: §2.1 (E_kick ∝ v² dissipated "at temperature T ~ O(10⁵) K (v_kick/10² km s⁻¹)²"), §2.3 (T ~ (m_H/k_B) v_kick²), §2.5 ("a temperature dependent only on v_kick²"), and the same form T = (1/3)(m_H/k_B)(Δv)² for the other collisions in §2.1.

Derivation from the paper's own energy: the Hill gas (mass M_Hill, N = M_Hill/m_H particles) collides with a comparable mass of disk gas at relative speed v_kick and dissipates E_kick = ½ M_Hill v_kick² (§2.1). If that energy thermalises, (3/2) N k_B T = ½ M_Hill v_kick², so T = m_H v_kick²/(3 k_B) = 4.0×10⁵ K (v/100 km s⁻¹)². M_Hill cancels, which is why §2.5 says T depends only on v_kick. The Rankine–Hugoniot strong-shock limit gives the same scaling, k_B T = (3/16) μ m_p v², 1.4×10⁵ K (v/100 km s⁻¹)² for μ = 0.6. A temperature linear in v would need a second velocity scale (e.g. T ∝ v c_s), which the paper never introduces. The code's linear form is the error; the prefactor (1, 1.4 or 4 ×10⁵ K) is only fixed to order of magnitude by the paper.

## Energy budget (decided 2026-12-04: keep the figures' blackbody)

The paper's text and its figures use two different luminosities:

- Text (abstract, §2.3): L ≈ E_kick / duration, e.g. "O(10⁴²) erg s⁻¹ (t_UV/2 d)⁻¹ (M_Hill/M☉)(v/100)²" and "∼10⁴¹ erg s⁻¹" for M_SMBH = 10⁹ M☉.
- Figs. 1–2 (reproduced by the package): a blackbody at T₀ over the whole Hill sphere, L = 4πR_H²σT₀⁴.

With M_Hill = ρ V_gas (eq. 4, SG03 disk, ṁ = 0.1), M_b = 65 M☉, v = 100 km/s, T₀ = 10⁵ K, the blackbody radiates far more than E_kick:

| M_SMBH | a [r_g] | L_BB [erg/s] | E_BB / E_kick | T for L = E_kick/t over area R_H |
|---|---|---|---|---|
| 10⁶ | 500 | 3×10⁴¹ | 4×10² | 2×10⁴ K |
| 10⁶ | 10³ | 1.2×10⁴² | 1.5×10³ | 1.6×10⁴ K |
| 10⁸ | 10³ | 5.6×10⁴⁴ | 8×10³ | 1.0×10⁴ K |
| 10⁹ | 10³ | 1.2×10⁴⁶ | 4×10⁵ | 4×10³ K |
| 10⁹ | 5600 | 4×10⁴⁷ | 7×10⁷ | 1.1×10³ K |

(In the Toomre-Q = 1 part of SG03, ρ = Ω²/2πG, so M_Hill = (2/9) M_b = 14 M☉ whatever a and M_SMBH.) The current paper version follows the figures, and so overestimates the energy by 10³–10⁸. The paper itself calls its estimates upper limits.

Decision: keep the figures' version (L = 4πR_H²σT₀⁴), so the model matches the published Figs. 1–2. No energy-limited option is added; fits should read the result as the paper's upper limit.
- `M_hill` ignores its `rho` argument and recomputes ρ at ṁ = 0.05 (M5); the value is only printed.
- Peak magnitudes are AB in `lsst2023` g, r, i; outputs converted to absolute magnitudes for TEGLON.

## Legacy behaviour to reproduce with `legacy=True`

T = 10⁵ (v/100) K; R = R_bound; rise sin²(π t / 2 t_ram) over [0, 0.98 t_ram) and decay exp(−(t − t_ram)/t_dur) over [t_ram, t_ram + 3 t_dur), both in magnitude between the AGN magnitude and the peak magnitude; peak magnitude from B_λ·R²/D² (no π); AGN magnitude from a sphere of radius a at T_max (M/10⁸)^{1/4} 0.05^{1/4} a^{−3/4}; t_ram = 20 d (M_bh/100)(v/200)⁻³; all times ×(1+z); NaN if the peak is fainter than the AGN or t_ram(1+z) > 400 d.

## Decisions for the paper version (confirmed 2026-12-04)

| Choice | Decision |
|---|---|
| Temperature | T₀ = 10⁵ K (v_kick/100 km s⁻¹)², as written in the paper |
| Emitting radius and time profile | R_H; sin² rise over t_UV = R_H/(5 v_kick), then exponential decay with e-folding R_H/v_kick, in flux |
| R_H < H | paper reprocessing: emergence between t(H − R_H) and t(H), t(d) = d² κρ(z = H)/c = d² τ/(e H c); T_eff = ((3/8)τ + 1/(4τ))^{−1/4} T₀; decay time max(R_H/v, t₂ − t₁); same radiated energy |
| AGN baseline | thin disk, T_max ∝ M^{−1/4} ṁ^{1/4}, 6–10⁴ r_g, face-on |
| Visibility | flare > 5 % of the AGN band flux (paper Figs. 1–2); `visibility_ratio` option |
| Disk (for R_H < H) | SG03 table (τ = pagn κρH); `disk="free"` gives H/a and ρ as parameters, τ = κ_es ρ H |

Note: for τ ≲ 1 the factor ((3/8)τ + 1/(4τ))^{−1/4} exceeds 1 (max 1.13 at τ = 0.82); the formula is used as written.

## Verification

- `legacy=True` matches the recorded outputs of the original code to < 0.002 mag wherever the light curve is brighter than 40 mag (`tests/test_mck19_graham20.py`).
- Paper Figs. 1–2 reproduced to ≈ 0.1–0.3 dex (see the note on T_max above).
- Radiated energy is identical for buried and open hotspots (to 0.2 %).
- NumPy and JAX agree to 10⁻¹⁵; gradients finite.
