# `graham20` — Graham et al. (2020)

**Paper:** Graham, M. J., Ford, K. E. S., McKernan, B., et al. 2020, PRL, 124, 251102, "Candidate Electromagnetic Counterpart to the Binary Black Hole Merger Gravitational-Wave Event S190521g" ([arXiv:2006.14122](https://arxiv.org/abs/2006.14122)).
**Code:** `darkflare/models/graham20.py`. **Detailed audit:** `audits/graham20.md`.

## The idea in one paragraph

After the merger, the kicked black hole (mass M_BBH, speed v_k) first ploughs through the gas that was bound to it. This shock gives a short flare (eqs. 1–3). Then it keeps moving through the disk and accretes gas from behind it (Bondi–Hoyle–Lyttleton accretion), which gives a much brighter, roughly constant luminosity (eqs. 4–6). The accretion stops when the black hole leaves the disk (eq. 7). The photons have to diffuse out of the disk, which smears the light curve in time (eq. 8). The paper uses this to explain the ZTF flare J1249+3449 as the counterpart of GW190521.

## What the code computes

All times below are in the source frame.

1. **Ram-pressure phase**, 0 ≤ t < t_ram (eqs. 1–3):
   - t_ram = G M_BBH / v_k³ (≈ 20 d for 100 M☉ at 200 km/s).
   - The bound gas, within R_bound = G M_BBH / v_k², carries energy E_b = ½ M_b v_k².
   - That energy is released with a sin²(π t / 2 t_ram) shape.
2. **Bondi phase**, from t_ram until the black hole leaves the disk or slows down (eqs. 4–7):
   - L_BHL = η Ṁ c², with Ṁ = 4π G² M_BBH² ρ / (v_k + c_s)³.
   - It lasts until t_end = H / (v_k sin θ), or until the deceleration time t_dec = M_BBH / Ṁ if that comes first.
3. **Diffusion** (eq. 8):
   - The curve is convolved with a Maxwell–Boltzmann distribution of photon delays, with mean t_diff = 2 τ H / c.
   - The convolution is done exactly, so no energy is lost.
4. **Temperature:** a single constant, free by default. `temperature="shock"` instead uses T_b = m_H v_k² / (3 k_B).
5. **The AGN itself:** a Shakura–Sunyaev thin disk at the same Eddington ratio, from 6 to 10⁴ r_g, seen face-on.
6. **Detectability:** the flare counts as visible above 25 % of the AGN flux. This is the paper's selection threshold.

## Choices we made (the paper does not fix them)

- **Temperature:** the paper says only "constant-temperature shock" and gives no value, so T is a free parameter by default.
- **Ram-phase normalisation:** the paper gives only the sin² shape. We scale it so that it emits exactly E_b.
- **End of the Bondi phase:** the Bondi luminosity stays constant (a top hat) until min(t_end, t_dec). The black hole is not slowed down gradually.
- **Optical depth:** with `disk="free"`, τ is its own parameter (`optical_depth`), because the paper fits τ separately from ρ and H. With the SG03 table, τ comes from the disk model.
- **The AGN baseline and detection threshold** are ours; the paper does not model the AGN disk.

## Caveats — read before fitting

1. **The shock temperature makes the flare invisible in the optical.**
   - T_b = m_H v_k²/(3 k_B) is 1.6×10⁶ K at 200 km/s.
   - At the paper's best-fit values that puts the flare at ~32 mag in g, while the observed flare is +0.3 mag.
   - Matching the observation needs T ≈ 5×10³ K at the same luminosity. This is why T is free by default.
2. **The paper's best fit is not self-consistent.**
   - Its quoted delay, end time and diffusion time (eqs. 3, 7, 8) put the model peak at ≈ 105 d observed.
   - The observed flare peaks at ≈ 50 d.
   - So you cannot reproduce the paper's figure with its own best-fit numbers.
3. **Eq. 5 ignores the gas sound speed.**
   - Its 2.5×10⁴⁵ erg/s normalisation assumes v_rel = v_k.
   - Eq. 4 says v_rel = v_k + c_s, and with c_s = 50 km/s the luminosity is about 2 times lower.
   - We use eq. 4 with c_s from the disk. At the paper's values L_BHL = 6.5×10⁴⁴ erg/s, not ~10⁴⁵.
4. **Typo in eq. 7:** it is printed with sin(θ/60°) but means sin 60° / sin θ.
5. **Eq. 8's normalisation equals 2τH/c;** we use that expression directly.
6. **Hyper-Eddington accretion:** L_BHL on a realistic disk can be orders of magnitude above the remnant's Eddington luminosity. The paper does not discuss whether that light can escape. Graham et al. (2023) does: η may drop to ~0.01.

## Differences from the original DarkFlare code

There is no `graham20` script in the original repository, so there is no `legacy` mode. The `mck19` script borrowed three ingredients of this paper: the bound-gas radius, the 20-day delay and the sin² rise (see `docs/models/mck19.md`). It also had unused, broken helpers for E_b, L_BHL and t_end; for example, t_end used Planck's constant `h` as the aspect ratio H/a.

## How it was checked

- **The equations:** eqs. 2, 3, 5, 6, 7 and 8 are reproduced: t_ram = 19.2 d, t_end = 69 d, t_diff = 8 d at τ = 100, L_BHL = 2.5×10⁴⁵ erg/s with v_rel = v_k, and t_dec ≈ 224 yr.
- **The quiescent AGN** comes out at g = 19.2 mag, against 19.1 mag observed for J1249+3449.
- **Energy:** the diffusion conserves energy, and as τ → 0 the model returns the curve before diffusion.
- **Backends:** NumPy and JAX agree, and JAX gradients are finite.

Tests: `tests/test_mck19_graham20.py`.
