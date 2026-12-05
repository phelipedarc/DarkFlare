# Audit: Graham et al. (2023), ApJ 942, 99 — `graham23`

No original code exists for this paper (the repository's `models/` has no Graham scripts), so there is no `legacy` mode. The model is in §2.2–2.4 and Appendix C; the rest of the paper is the ZTF search.

## Model in the paper

| Item | Graham 2023 | Graham 2020 (`graham20`) |
|---|---|---|
| Bound-gas (ram) phase | t_bound = R_bound/v_k = G M_BBH / v_k³ ≈ 20 d (eq. 1); O(10⁴²) erg/s, **"we do not consider it any further"** | sin² flare of energy E_b over t_ram |
| Bondi accretion | L_BHL = η Ṁ c², Ṁ = 4πG²M_BBH²ρ / v_rel³, v_rel = v_k + c_s (eq. 2) | same |
| Eq. 3 normalisation | 2.5×10⁴⁵ erg/s (η/0.1)(M/100)²(**v_rel**/200)⁻³(ρ/10⁻¹⁰) — now consistent with eq. 2 | eq. 5 wrote v_k, so dropped c_s |
| Turn-on | zero before t_ram, **linear rise from t_ram to 2 t_ram**, then constant L_BHL | step at t_ram |
| End of the flare | exit time to the τ = 1 surface of a Gaussian atmosphere ρ = ρ₀ exp(−z²/2H²): **t_exit = H √(2 ln τ_mp) / v_k** (eq. 4, App. C); "peak ≈ t_exit" | t_end = H/(v_k sin θ) or t_dec |
| Kick angle | relevant velocity v_k sin θ, but the paper **adopts θ = 90°** (fastest exit) | θ free (60° in the fit) |
| Scale height | H = c_s/Ω (gas-pressure disk) | H/a parameter |
| Photon diffusion | none; far-side kicks are undetectable (§2.4) | Maxwell–Boltzmann convolution, t_diff = 2τH/c |
| After t_exit | **not specified** | Bondi tail stops |
| Temperature | **not given** | constant, not given |
| Detection rule | flare amplitude ≥ 10 % of the baseline flux, in both g and r (§4.2) | 25 % |

## Checks

| Item | Check |
|---|---|
| eq. 1 | G M/v³ = 19.2 d for 100 M☉, 200 km/s ✓ |
| eq. 3 | 2.5×10⁴⁵ erg/s at v_rel = 200 km/s ✓ |
| eq. 4 | follows from τ ∝ ρ (App. C). The exact τ = 1 height for a Gaussian atmosphere, τ(z) = τ_mp erfc(z/√2H), is 8–15 % lower (4.65 H vs 5.02 H at τ_mp = 3×10⁵; 3.89 H vs 4.29 H at 10⁴) |
| eq. 5 (min v_k) | from eq. 4 with H = c_s a / v_orb. Table 3's 5 km/s for J1249+3449 is reproduced with a = 100 r_g, c_s = 10 km/s (§4.3), t_exit = 200 d, τ_mp ≈ 10⁴ (τ_mp is my inference) |
| eq. 6 (max v_k) | from L_BHL t_flare ≥ E_tot. As printed it lacks the 200 km/s prefactor and uses 2×10⁴⁵ instead of eq. 3's 2.5×10⁴⁵, and it bounds v_rel, not v_k. With η = 0.3, ρ = 10⁻⁹ (§4.3) and t_flare = t_g + t_e, Table 3's max v_k for J1249+3449 (990, 740, 1300 km/s) are reproduced to 2–5 % |

## Findings

1. **The midplane density is used up to the exit.** L_BHL uses ρ₀, while the remnant climbs through ρ₀ exp(−z²/2H²); at the τ = 1 surface the local density, and so L_BHL, is lower by τ_mp (10⁴–10⁵ in SG03 at 10²–10⁴ r_g).
2. **The light curve after t_exit is not defined**, although the paper says the flare peaks at ≈ t_exit. The selection uses a Gaussian-rise / exponential-decay template (eq. 13) with rest-frame t_g ≈ 8–20 d, t_e ≈ 18–123 d (Table 3).
3. **t_ram can exceed t_exit** (e.g. 10⁸ M☉, a = 100 r_g, v_k = 100 km/s: 154 d vs 134 d); then there is no Bondi phase before exit.
4. **On the SG03 disk, L_BHL is 10⁴³–4×10⁴⁷ erg/s** for M_SMBH = 10⁸–10^8.6 M☉, a = 10²–10⁴ r_g, v_k = 100–500 km/s, i.e. up to 10⁷ times the Eddington luminosity of the remnant; the paper flags this (η → 0.01 at high accretion rates, Jiang et al. 2019).
5. **t_exit vs Graham 2020's t_end:** t_exit/t_end = √(2 ln τ_mp) ≈ 4–5 at θ = 90°, so exits are 4–5 times later than in `graham20` at the same H and v_k.

## Decisions (confirmed 2026-12-04)

| Choice | Decision |
|---|---|
| Before t_exit | as written: zero before t_ram, linear rise to L_BHL at 2 t_ram, constant until t_exit, all visible |
| After t_exit | exponential decay from the value at t_exit, free source-frame `decay_time` t_e (the eq. 13 template) |
| Kick angle | fixed θ = 90°: t_exit = H √(2 ln τ_mp)/v_k (eq. 4 as printed, τ ∝ ρ) |
| Bound-gas phase | dropped, as in the paper |
| Luminosity | eq. 2 with v_rel = v_k + c_s and the midplane ρ; no deceleration cut (the paper assumes t_exit ≪ τ_dec) |
| η | free, loguniform [0.01, 0.3] (the paper treats it as free: 0.1 fiducial, 0.3 in §4.3, 0.01 from Jiang et al. 2019) |
| Temperature | free constant `temperature` (not given in the paper) |
| Disk | SG03 table (H, ρ, c_s, τ_mp = pagn κρH) or `disk="free"` (`aspect_ratio`, `density`, `optical_depth`; c_s = H Ω_K) |
| AGN baseline / visibility | Shakura–Sunyaev disk, 6–10⁴ r_g; flare > 10 % of the AGN band flux (§4.2) |

## Verification

- eqs. 1, 3, 4 reproduced exactly; eq. 5 gives Table 3's minimum kick for J1249+3449 (`tests/test_graham23.py`).
- Light-curve shape: half of L_BHL at 1.5 t_ram, plateau, L_BHL/e at t_exit + t_e; radiated energy L_BHL (t_exit − 1.5 t_ram + t_e) to 10⁻⁴.
- NumPy and JAX agree to 10⁻⁹; gradients finite. 300 points: ≈ 14 ms NumPy, ≈ 1.4 ms JAX.
