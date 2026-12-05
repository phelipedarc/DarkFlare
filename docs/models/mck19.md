# `mck19` — McKernan et al. (2019)

**Paper:** McKernan, B., Ford, K. E. S., Bartos, I., et al. 2019, ApJL, 884, L50, "Ram-pressure Stripping of a Kicked Hill Sphere" ([doi:10.3847/2041-8213/ab4886](https://doi.org/10.3847/2041-8213/ab4886)).
**Code:** `darkflare/models/mck19.py`. **Detailed audit:** `audits/mck19.md`.

## The idea in one paragraph

Two black holes merge inside the gas disk of an AGN. The gas that was held by the binary's gravity sits inside its Hill sphere, radius R_H = a (q/3)^{1/3}. Here a is the distance to the supermassive black hole and q is the binary-to-SMBH mass ratio. The merger gives the new black hole a kick, v_kick, so it tries to drag this gas through the surrounding disk gas. The collision shocks and heats the gas (§2.1). If the Hill sphere sticks out of the disk (R_H ≥ H, where H is the disk height), we see a hot spot on the disk surface (§2.3, §2.5). If it is buried (R_H < H), the light has to diffuse out first and arrives later and cooler (§2.2, §2.4).

## What the code computes

1. **Temperature of the hot spot:** T₀ = 10⁵ K × (v_kick / 100 km s⁻¹)² (§2.1, §2.3).
2. **Size:** the hot spot is a blackbody disk of radius R_H (§2.5).
3. **Time profile:**
   - The flux rises as sin² over t_UV = R_H / (5 v_kick).
   - It then decays exponentially with e-folding time R_H / v_kick.
4. **Buried case (R_H < H):**
   - The light starts to come out at t(H − R_H) and keeps coming out until t(H), where t(d) = d² τ / (e H c) is the photon travel time from depth d (§2.2, §2.4).
   - It comes out at T_eff = ((3/8)τ + 1/(4τ))^{−1/4} T₀ (§2.2).
   - The total energy is the same as in the unburied case.
5. **The AGN itself:** a thin disk with T(r) = T_max r^{−3/4} and T_max = 6×10⁵ K (M_SMBH/10⁸ M☉)^{−1/4} ṁ^{1/4}, from 6 to 10⁴ r_g, seen face-on (§2.5).
6. **Detectability:** the flare counts as visible when it adds more than 5 % to the AGN flux in that band. This is the dashed line in Figs. 1–2.

## Choices we made (the paper does not fix them)

- **Light-curve shape.** The paper only says the flare emerges after t_UV and lasts about R_H/v_kick ≈ 5 t_UV (abstract). The sin² rise and exponential decay are our choice, applied to flux.
- **Prefactor of the temperature.** The paper only gives the order of magnitude, "O(10⁵) K". Depending on the physics you assume, the prefactor ranges from 1.4×10⁵ K (shock jump conditions) to 4×10⁵ K (all the kick energy turned into heat). We use 1×10⁵ K.
- **The buried case keeps the same total energy.** Our version emits the same total energy as the unburied case, just later and cooler. The paper (§2.5) only says the curves of Figs. 1–2 drop by "a factor O(T₀/T_eff)".
- **Disk properties** (H, ρ, τ) come from Sirko & Goodman (2003) tables made with pagn. `disk="free"` lets you set H/a and ρ yourself. These properties only matter in the buried case.

## Caveats — read before fitting

1. **The hot spot radiates far more energy than the kick provides.** This is the most important caveat.
   - The paper's text estimates the luminosity as kick energy ÷ duration. For example, ~10⁴¹ erg/s for a 10⁹ M☉ SMBH (§2.3; abstract).
   - Its Figs. 1–2 instead treat the whole Hill sphere as a blackbody at T₀.
   - We follow the figures, so we reproduce them. But at 10⁸–10⁹ M☉ the blackbody emits 10³–10⁸ times the kick energy E_kick = ½ M_Hill v_kick² (§2.1).
   - The paper calls its own estimates upper limits (§2.1, last sentences). Treat fitted fluxes as the paper's optimistic upper limit.
2. **The temperature grows as v_kick², not v_kick.** The paper writes the square in §2.1, §2.3 and §2.5 ("dependent only on v_kick²"). It also follows from the physics: if the kick energy ½ M v² becomes heat, (3/2) N k_B T = ½ M v², so T ∝ v². The original DarkFlare script used a linear law, which was a mistake.
3. **The paper's quoted time-scales are shorter than its own formula gives.**
   - The abstract says the flare emerges after t_UV ~ 2 days for a 10⁸ M☉ SMBH at a = 10³ r_g. The Hill radius the paper itself uses (§2.4: R_H ≈ 6 r_g) gives R_H/(5 v_kick) ≈ 20 days.
   - §2.3 quotes ~6 months for 10⁹ M☉; R_H/v_kick gives ~16 months.
   - We use the definition R_H/v_kick, not the quoted numbers.
4. **The T_max formula is garbled in the PDF** (§2.5). Only the M_SMBH^{−1/4} scaling reproduces Figs. 1–2, so that is what we use. The old code used +1/4.
5. **The T_eff formula can make the spot hotter.** For τ ≲ 1, ((3/8)τ + 1/(4τ))^{−1/4} is larger than 1, by at most 13 % at τ ≈ 0.8. We use it as written.
6. **Not modelled:**
   - the extra light from a jet or accretion burst, η Ṁ c² (§2, mentioned without a time profile);
   - the self-collision energies E₁–E₃ inside the Hill sphere (§2.1);
   - the broad-line asymmetry (§2.5.1), which is spectroscopic.
7. **The flare sits on a face-on disk,** so flare/AGN ratios do not depend on inclination.

## Differences from the original DarkFlare script (`legacy=True`)

`models/MCK19/grid_generator_MCK19.py` mixes this paper with Graham et al. (2020). `legacy=True` reproduces it to < 0.002 mag. The default paper version fixes the following:

- **Mixed papers:** the script takes the delay (20 d (M_BBH/100)(v/200)⁻³), the emitting radius (the "bound gas" radius) and the sin² rise from Graham 2020. Only the duration R_H/v_kick comes from McKernan 2019.
- **Temperature:** linear in v_kick instead of v_kick².
- **Flux too faint:** the blackbody flux is missing a factor π, so it comes out 1.24 mag too faint.
- **Wrong space for the shape:** the rise and decay are applied to magnitudes instead of fluxes.
- **The AGN baseline:**
  - it is a single sphere at 270–1600 K, not a disk, so it is almost invisible;
  - the Eddington ratio is fixed at 0.05;
  - T_max scales as M^{+1/4} instead of M^{−1/4}.

## How it was checked

- Reproduces the g-band hot-spot/AGN ratios of Figs. 1–2 to about 0.1–0.3 dex.
- The buried and unburied cases radiate the same energy, to 0.2 %.
- NumPy and JAX agree, and JAX gradients are finite.

Tests: `tests/test_mck19_graham20.py`.
