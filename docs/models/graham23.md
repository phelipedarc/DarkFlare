# `graham23` — Graham et al. (2023)

**Paper:** Graham, M. J., McKernan, B., Ford, K. E. S., et al. 2023, ApJ, 942, 99, "A Light in the Dark: Searching for Electromagnetic Counterparts to Black Hole–Black Hole Mergers in LIGO/Virgo O3 with the Zwicky Transient Facility" ([doi:10.3847/1538-4357/aca480](https://doi.org/10.3847/1538-4357/aca480)).
**Code:** `darkflare/models/graham23.py`. **Detailed audit:** `audits/graham23.md`.

## The idea in one paragraph

This is the model behind the ZTF search for counterparts in the third LIGO/Virgo observing run, O3 (§2). It keeps the accretion engine of Graham et al. (2020) and simplifies the rest. The kicked black hole accretes disk gas (Bondi–Hoyle–Lyttleton accretion), and the luminosity ramps up after a short delay (§2.3). The flare peaks when the black hole leaves the optically thick disk, i.e. reaches the height where the optical depth above it is 1 (§2.3, eq. 4, Appendix C). The early bound-gas shock is dropped because it is faint (§2.2). There is no diffusion smearing. A kick towards the far side of the disk is simply undetectable (§2.4).

## What the code computes

All times below are in the source frame.

1. **Nothing before t_ram** = G M_BBH / v_k³, about 20 d for 100 M☉ at 200 km/s (eq. 1, §2.2).
2. **Linear rise** from t_ram to 2 t_ram, up to L_BHL = η Ṁ c² with Ṁ = 4π G² M_BBH² ρ / (v_k + c_s)³ (eqs. 2–3, §2.3).
3. **Constant L_BHL** until the exit time t_exit = H √(2 ln τ_mp) / v_k. Here τ_mp is the optical depth from the merger point to the disk surface, and the disk atmosphere is Gaussian, ρ = ρ₀ exp(−z²/2H²) (eq. 4, Appendix C).
4. **Exponential decay** after t_exit, with a free e-folding time `decay_time`.
5. **Temperature:** a single constant, free.
6. **The AGN itself:** a Shakura–Sunyaev thin disk at the same Eddington ratio, from 6 to 10⁴ r_g, seen face-on.
7. **Detectability:** the flare counts as visible above 10 % of the AGN flux. This is the paper's amplitude cut (§4.2).

## Choices we made (the paper does not fix them)

- **After t_exit:** the paper never says what happens after the black hole leaves the disk. We use an exponential decay with a free time, the same shape (eq. 13) the paper used to find flares in ZTF data. Its measured decay times are 18–123 d (Table 3).
- **Kick angle:** the paper notes that only the vertical part of the kick, v_k sin θ, matters, but then assumes a vertical kick (θ = 90°). We do the same, so `kick_velocity` is the vertical kick.
- **Radiative efficiency η is free,** between 0.01 and 0.3. The paper uses 0.1, takes 0.3 in §4.3, and notes simulations suggest ~0.01 (§2.3).
- **Temperature:** not given anywhere in the paper, so it is free.
- **No bound-gas phase,** as in the paper (§2.2). That shock may be the only signal for very small kicks (< 50 km/s); use `graham20` if you need it.

## Caveats — read before fitting

1. **The midplane density is used all the way to the exit.**
   - L_BHL uses the midplane density ρ₀ (§2.3) even though the black hole is climbing into thinner gas.
   - At the exit height the gas is τ_mp times less dense (10⁴–10⁵ on a Sirko & Goodman disk), so the real accretion luminosity there would be much lower.
   - We follow the paper.
2. **The luminosity can be absurdly high.**
   - On a Sirko & Goodman disk, L_BHL ranges from ~10⁴³ to 4×10⁴⁷ erg/s, up to 10⁷ times the remnant's Eddington luminosity.
   - The paper itself says it is an open question whether such light can escape (§2.3).
   - Lower η or the density if the fits want it.
3. **Long plateaus.** Exits take 4–5 times longer than the end time in Graham 2020 for the same disk height and kick, because of the √(2 ln τ_mp) factor. On a Sirko & Goodman disk at 1000 r_g with 200 km/s, the plateau lasts ~900 days. Flares within the paper's 200-day search window need small radii or large kicks.
4. **No flare at all** if the black hole leaves the disk before t_ram, e.g. small kicks at small radii. The model then returns zero flux.
5. **Eq. 4 is approximate.** It assumes the optical depth scales like the local density (Appendix C). For a Gaussian atmosphere the exact τ = 1 height is 8–15 % lower. We use the paper's formula.
6. **Eq. 6, the maximum-kick limit, is misprinted.**
   - It lacks the 200 km/s prefactor, uses 2×10⁴⁵ instead of eq. 3's 2.5×10⁴⁵, and really limits v_k + c_s rather than v_k.
   - The corrected form reproduces Table 3. The model does not use this equation.
7. **Inherited from Graham 2020:** the Bondi luminosity uses v_rel = v_k + c_s, which eq. 3 now writes correctly. The constant temperature is not predicted by the paper.

## Differences from the original DarkFlare code

There is no script for this paper in the original repository, so there is no `legacy` mode.

## How it was checked

- **The equations:** eqs. 1, 3 and 4 are reproduced exactly.
- **Table 3's minimum kick:** with §4.3's assumptions (a = 100 r_g, c_s = 10 km/s, a 200-day window), eq. 5 gives 5 km/s for J1249+3449. This needs τ_mp ≈ 10⁴, which is our inference.
- **The light curve:** half of L_BHL at 1.5 t_ram, the plateau, L_BHL/e one decay time after the exit, and the total energy L_BHL (t_exit − 1.5 t_ram + t_e).
- **Backends:** NumPy and JAX agree, and JAX gradients are finite.

Tests: `tests/test_graham23.py`.
