# `jrr25` — Rodríguez-Ramírez, Nemmen & Bom (2025)

**Paper:** Rodríguez-Ramírez, J. C., Nemmen, R., & Bom, C. R. 2025, "Optical and UV Flares from Binary Black Hole Mergers in Active Galactic Nuclei", [arXiv:2407.09945v2](https://arxiv.org/abs/2407.09945) (version 2, March 2025; version 1 is a different model).
**Code:** `darkflare/models/jrr25.py`. **Detailed audit:** `audits/jrr25.md`.

## The idea in one paragraph

Before merging, the binary carves a hole (cavity) in the disk about the size of its Hill sphere (eq. 1). At merger the remnant is kicked at a small angle θ_k to the disk plane. It crosses the cavity, ploughs into the untouched disk, swallows gas at a huge rate and blows a strong wind (§II, Fig. 1). The wind throws disk gas out above ("upper eruption") and below ("lower eruption") the disk. Each eruption expands and cools like a small supernova; its light is the flare (§II B).

## What the code computes

All times below are in the source frame; the observed delay is (1+z) times longer.

1. **Disk at the merger radius:**
   - Sirko & Goodman (2003), as in the paper (pagn table): half-thickness h_d, mid-plane density ρ_c, sound speed c_s.
   - The density falls off vertically as a Gaussian (eq. 3).
   - Mergers beyond the paper's outer edge a_max = 10⁴ (M_S/10⁸ M☉)^{−1/2} R_g give no flare (eq. A1).
2. **Path through the disk** (eqs. 5–7):
   - the remnant enters the disk at height s_m = tan θ_k r_cav;
   - its wind switches on after one Bondi–Hoyle radius R_HL = 2GM•/v_k², at s_m,w;
   - the wind stops at s = h_d.
   - No flare is produced unless R_HL < h_d and s_m,w < h_d.
3. **Energy** (eqs. 13–14): wind power η_w × (inflow rate) × c², integrated along the path, half to each eruption.
4. **Mass and volume** (eqs. 16–20): the gas inside a wedge of half-angle θ_w swept along the path. It extends from the entry point to the quenching point and up (or down) to 2h_d. These integrals are done exactly.
5. **Timeline** (eqs. 25–26):
   - the cavity-crossing time;
   - plus the wind ignition time;
   - plus the time the wind bubble takes to reach ±2h_d (Weaver et al. 1977).
   - This sum is t₀, when the eruption starts to expand.
6. **Expanding sphere** (eqs. 23, 27–28): radius R₀ with the eruption's volume, speed u₀ = (E₀/M₀)^{1/2}, and half of E₀ in radiation.
7. **Light curve** (Arnett 1980):
   - L = (E₀/2t_d,0) exp(−s²/(2t_d,0 t_h,0) − s/t_d,0), with s the time since t₀;
   - R = R₀ + u₀ s, and T_eff from L = 4πR²σT⁴.
8. **The AGN itself:** the Ho (2008) average quasar spectrum scaled by eq. 40 (as `jrr24`).
9. **Detectability:** the flare counts as visible above 25 % of the AGN flux, the paper's threshold (§III).

For the defaults at z = 0.04 the upper eruption's g-band flare peaks 13 d after the GW at 0.28 mag above the AGN. It stays above the 25 % threshold for only a few hours: flares around 10⁶ M☉ SMBHs are very short (Fig. 9).

## Free parameters

All of these can be fitted. The defaults are the paper's fiducial values (§II C, §III). The original grid script fixed η_w, η_in and ṁ; here they are free.

| Parameter | Symbol | Default | Prior | Enters through |
|---|---|---|---|---|
| `smbh_mass` | M_S | 10⁶ M☉ | loguniform [10⁶, 10⁸] M☉ | gravitational radius, cavity size (eq. 1), disk state, AGN brightness (eq. 40), disk edge (eq. A1) |
| `eddington_ratio` | ṁ_S | 0.025 | loguniform [0.01, 0.1] | disk thickness h_d, density ρ_c and sound speed c_s (eq. 3, App. A); AGN brightness (eq. 40) |
| `binary_mass` | M• | 20 M☉ | loguniform [10, 150] M☉ | cavity size (eq. 1), Bondi–Hoyle radius R_HL (eq. 4), inflow rate (eq. 9), energy E₀ (eq. 13) |
| `radius_rg` | a/R_g | 9000 | loguniform [500, 5×10⁴] | where the disk is sampled; cavity size (eq. 1); no flare beyond a_max (eq. A1) |
| `kick_velocity` | v_k | 300 km/s | loguniform [100, 400] km/s | R_HL (eq. 4), inflow rate (eq. 9), E₀ ∝ v_k⁻⁴ (eq. 13), all delays (eqs. 25–26) |
| `kick_angle` | θ_k | 10° | uniform [5°, 15°] | heights s_m, s_m,w (eq. 5), path length in E₀ (eq. 13), wedge size (eq. 20), cavity crossing (eq. 25) |
| `wind_opening_angle` | θ_w | 45° | uniform [15°, 75°] | wedge size, so ejecta volume and mass (eqs. 16–20) |
| `inflow_efficiency` | η_in | 0.1 | loguniform [0.05, 0.5] | inflow rate as a fraction of the BHL rate (eq. 9); E₀ (eq. 13); breakout time t_bo (eq. 26) |
| `wind_efficiency` | η_w | 0.05 | loguniform [0.01, 0.1] | wind power L_w = η_w Ṁ_in c² (eq. 8); E₀ (eq. 13); breakout time t_bo (eq. 26) |
| `redshift` | z | — | uniform [0, 1] | time dilation and D_L (eqs. 34–35) |

η_w and η_in appear only as the product η_w η_in, in eqs. 13 and 26, so the data can constrain only that product. Expect a perfect degeneracy between them in a fit. Fix one, or sample the product.

## Choices we made (the paper does not fix them)

- **Upper or lower eruption.** Which eruption faces us depends on the unknown kick direction. The original code picked one at random; here it is the option `eruption="upper"` (default, as in Figs. 4–5) or `"lower"`.
- **Before the peak.** Like `jrr24`, the paper switches the flare on at full brightness after the photon-escape time t_ph (eq. 31, Fig. 3). We use the smooth Arnett decline from t₀, the same choice you made for `jrr24`. `onset="t_max"` gives the paper's version.
- **End of the flare.** The code stops after 2.5 t_g; we let the formula continue.
- **Sound speed.** It is kept in eq. 13, as written; the code dropped it.
- **Wind opening angle.** θ_w is a free parameter with prior 15°–75°. The paper only ever uses 45°.

## Caveats — read before fitting

1. **Typo in the heights.** After eq. 20 the paper writes s_m,w = tan θ_**w** r_cav + …. Eq. 5 (and the code) use tan θ_**k**; so do we.
2. **Eq. 31's time variable.** As printed, the decay is in the time since the merger, which would make the flare start many e-folds below its peak. It must be the time since the flare starts; the code does that.
3. **The onset choice matters.** The paper's "appear at t_ph" ignores the cooling before t_ph. In Fig. 6's case its g-band peak is about 0.2 mag brighter than our default.
4. **No flare at all** when the kick is too slow or the remnant too heavy (R_HL ≥ h_d), or when the path is too steep (s_m,w ≥ h_d), eqs. 4 and 7. Fits see a cliff there.
5. **Short flares around light SMBHs.** For M_S ~ 10⁶ M☉ the optical flare lasts hours to a day (Fig. 9). Sparse photometry can miss it entirely.
6. **Opacity.** The paper says "Thomson cross section" for κ_T and gives no hydrogen fraction. We use X = 0.85 (κ = 0.37 cm²/g), as the code does.
7. **Accretion-rate range.** The paper goes down to ṁ = 0.005, but the shipped disk table starts at 0.01.
8. **Geometry is idealised** (§VI): spherical ejections, no continued injection while the wind blows, and the efficiencies η_in and η_w stand for poorly known hyper-Eddington physics.

## Differences from the original DarkFlare script (`legacy=True`)

`models/JRR25/JRR_II_model_functions_darc.py` (the authors' code) follows v2. `legacy=True` reproduces it to < 0.001 mag; it needs `pagn`, otherwise it falls back to the disk table.

- **Random side:** the upper/lower eruption was chosen at random.
- **Approximate integrals:** E₀, M₀ and V₀ come from 100-step sums, about 1 % low, and c_s is ignored.
- **Hard-coded inputs in `teglon_lc_JRR_II`:** η_w = 0.05, η_in = 0.1, ṁ = 0.05 and D_L = 526 Mpc are fixed, so its redshift argument does nothing.
- **AGN spectrum:** the log is multiplied instead of shifted, and the spectrum is a step function between template points.
- **Light-curve sampling:**
  - the flare is sampled at 15 points up to 2.5 t_g, then cut;
  - magnitudes are AGN + flare, padded with NaN;
  - a curve is dropped if it starts after 450 days.
- **Filters and constants:** SDSS filters, rounded constants, and m_p instead of m_u in κ.

## How it was checked

- **Legacy:** reproduces the original code's recorded light curves (< 0.0007 mag), flare samples and photosphere (10⁻¹⁵), including the window and validity cuts.
- **Figs. 4–5:** all eight delays printed in the figures are reproduced to < 1 %.
- **Fig. 10:** the cavity-crossing time dominates the delay.
- **Fig. 6:** the g-band peak and its timing match the figure.
- **Equations:**
  - the closed-form integrals equal numerical quadrature (10⁻⁹);
  - the light curve never radiates more than the thermal energy;
  - lower eruptions are later and more massive than upper ones.
- **Backends:** NumPy and JAX agree, and JAX gradients are finite.

Tests: `tests/test_jrr25.py`.
