# Audit: Graham et al. (2020), PRL 124, 251102 (arXiv:2006.14122) — `graham20`

No dedicated code exists; the MCK19 script uses three of its scalings (R_bound, t_ram, sin² rise) and has unused helpers (`energy_kick_graham2020`, `BondiHoyleLyttleton_luminosity`, `duration_bhl_emission`).

## Equations

| Eq. | Paper | Check | Code |
|---|---|---|---|
| 1 | R_bound/R_H = 0.34 (q/10⁻⁶)^{2/3} (a/10³ r_g)⁻¹ (v_k/200)⁻², from R_bound = G M_BBH / v_k² | exact form gives 0.324 | `radius_bounding_gas` ✓ |
| 2 | E_b = ½ M_b v_k² = 3×10⁴⁵ erg (ρ/10⁻¹⁰)(M_BBH/100)³(v_k/200)⁻⁴ | M_b = ρ 4/3 π R_bound³ gives 3.1×10⁴⁵ | `energy_kick_graham2020` ✓ (printed only) |
| — | E_b = 3/2 N k_B T_b ⇒ T_b = m_H v_k²/(3 k_B) | 1.6×10⁶ K at 200 km/s | not used |
| 3 | t_ram = R_bound/v_k = G M_BBH / v_k³ ≈ 20 d (M_BBH/100)(v_k/200)⁻³ | exact 19.2 d | hard-coded 20 d |
| — | rise ∝ sin²(π t / 2 t_ram) for t < t_ram | — | used, on magnitudes |
| 4–5 | L_BHL = η Ṁ_BHL c², Ṁ_BHL = 4πG²M²ρ / v_rel³, v_rel = v_k + c_s; 2.5×10⁴⁵ erg/s (η/0.1)(M/100)²(v_k/200)⁻³(ρ/10⁻¹⁰) | **2.5×10⁴⁵ needs v_rel = v_k**; with c_s = 50 km/s as stated, 1.3×10⁴⁵ (factor 1.95) | `BondiHoyleLyttleton_luminosity` broken (`pho` undefined), unused |
| 6 | t_dec = M_BBH / Ṁ_BHL ≈ 224 yr (v_k/200)³(ρ/10⁻¹⁰)⁻¹(M/100)⁻¹ | exact 228 yr (v_rel = v_k) | — |
| 7 | t_end = H/(v_k sin θ) ≈ 67 d (v_k/200)⁻¹(a/700)(M_SMBH/10⁸)(H/a/0.01) / sin(θ/60°) | typo: the last factor should be sin 60° / sin θ; exact 69 d | `duration_bhl_emission` uses `h` = Planck's constant as H/a; unused |
| 8 | t_diff = 8 d (τ/100)(H/a/0.01)(a/700)(M_SMBH/10⁸) | normalisation equals **2τH/c** | — |
| — | observed light curve = intrinsic light curve convolved with a Maxwell–Boltzmann distribution of mean t_diff | — | — |
| — | constant temperature ("constant-temperature shock", no colour evolution); value not given | — | — |

Fit to ZTF19abanrhr (observer frame): t_diff = 38 d, t_delay = 23 d, t_end = 80 d, E ≈ 10⁵¹ erg, L_BHL ≈ 10⁴⁵ erg/s.

## Decisions (confirmed 2026-12-04)

| Choice | Decision |
|---|---|
| Temperature | free constant `temperature` parameter (default, as the paper fits it); `temperature="shock"` gives T_b = m_H v_k²/(3 k_B). Changed from T_b on 2026-12-04 after finding 3 below. |
| Luminosity | eq. 4 with v_rel = v_k + c_s (not eq. 5's normalisation) |
| End of the Bondi phase | min(H/(v_k sin θ), t_dec) |
| Diffusion | exact convolution with a Maxwell–Boltzmann distribution of mean t_diff = 2τH/c |
| Disk | SG03 table (H, ρ, c_s, τ), or `disk="free"` with H/a, ρ and τ as separate parameters (c_s = H Ω_K) |
| AGN baseline | Shakura–Sunyaev disk, 6–10⁴ r_g (not in the paper) |
| Visibility | flare > 25 % of the AGN band flux (the paper's search criterion) |

## Findings when evaluating the paper's best-fit values

(M_SMBH = 10⁸ M☉, M_BBH = 100 M☉, a = 700 r_g, v_k = 200 km/s, θ = 60°, H/a = 0.01, ρ = 10⁻¹⁰ g cm⁻³, τ = 325 so that t_diff = 38 d observed, z = 0.438, ṁ = 0.1.)

1. **Time-scales are reproduced:** t_ram = 19.2 d, t_end = 69 d, t_diff = 26 d rest = 37 d observed.
2. **Quiescent AGN:** g = 19.2 mag, against 19.1 mag observed for J1249+3449.
3. **Temperature:** with T_b = 1.6×10⁶ K the flare is ~32 mag in g (deep Rayleigh–Jeans tail), far below the observed +0.3 mag. With the same luminosity, T ≈ 5×10³ K gives Δg ≈ 0.3 mag; 1–2×10⁴ K gives 0.6–0.9 mag.
4. **Peak time:** the Bondi phase (19–69 d rest) smeared by t_diff = 26 d peaks at ≈ 105 d observed; the observed flare peaks at ≈ 50 d. The paper's own t_delay, t_diff and t_end are therefore not mutually consistent with eqs. 3, 7 and 8 as a single model.
5. **Bondi luminosity:** with c_s = H Ω_K = 113 km/s at these values, L_BHL = 6.5×10⁴⁴ erg/s (paper: ~10⁴⁵, eq. 5 ignores c_s).
