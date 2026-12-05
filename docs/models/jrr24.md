# `jrr24` — Rodríguez-Ramírez et al. (2024)

**Paper:** Rodríguez-Ramírez, J. C., Bom, C. R., Fraga, B., & Nemmen, R. 2024, "Optical emission model for Binary Black Hole merger remnants travelling through discs of Active Galactic Nuclei", MNRAS 527, 6076 ([doi:10.1093/mnras/stad3575](https://doi.org/10.1093/mnras/stad3575)).
**Code:** `darkflare/models/jrr24.py`. **Detailed audit:** `audits/jrr24.md`.

## The idea in one paragraph

Two black holes merge *above* the AGN disk (a second-generation merger knocked off the disk plane by earlier kicks). The kick sends the remnant into the disk (§2, Fig. 1). Inside, it accretes gas and launches jets almost parallel to the disk; each jet inflates a cocoon of hot shocked gas. When one cocoon reaches the disk surface on our side it bursts out and expands like a small supernova envelope. Its trapped photons leak out by diffusion, and that is the optical flare (§2.2).

## What the code computes

All times below are in the source frame; the observed delay is (1+z) times longer.

1. **Disk at the merger radius:**
   - It needs the half-thickness h_d, the density ρ and the sound speed c_s.
   - The default is the Sirko & Goodman (2003) table (pagn), as in the other models.
   - `disk="fkr"` is the disk of the paper's code (gas pressure + Kramers opacity, α = 0.3).
2. **Getting into the disk** (eqs. 1–3):
   - the remnant falls from z₀ to the disk surface in t_ent = (z₀ − h_d)/(v_k cos θ_k);
   - its jets take t_j = 2 R_HL/v_k to form, where R_HL = 2GM•/v_k² is the Bondi–Hoyle radius.
   - No cocoon forms unless h_d > 2 R_HL (eq. 4).
3. **Jet power** (eqs. 7–8): L_j = Ṁ c², with Ṁ one tenth of the Bondi–Hoyle–Lyttleton rate.
4. **Cocoon growth** (eqs. 9–14, Bromberg et al. 2011):
   - the cocoon is a cylinder of height z_H and radius r_c that grow with time;
   - the code finds the time t_c at which it reaches the far disk surface (eq. 10), its swept-up mass M₀ = ρπr_c²z_H, and its energy E₀ = L_j × (time the jet was on, eq. 6).
5. **Expanding sphere** (eqs. 16–22):
   - the cocoon becomes a sphere of the same volume (radius R₀);
   - half of E₀ goes to expansion at speed u₀, half to radiation at temperature T₀.
6. **Light curve** (eqs. 23–24, Arnett 1980), with t_e the time since the cocoon emerged:
   - L = (E_th/t_d,0) exp(−t_e²/(2 t_d,0 t_h,0) − t_e/t_d,0), where t_d,0 = κM₀/(bcR₀) is the initial diffusion time and t_h,0 = R₀/u₀ the expansion time;
   - R = R₀ + u₀ t_e and T_eff from L = 4πR²σT⁴.
   - The bolometric peak is at emergence. The optical peak comes a few days later, as T_eff falls into the optical.
7. **The AGN itself:** the average quasar spectrum of Ho (2008), scaled to the SMBH mass and accretion rate by eq. 28.
8. **Detectability:** the flare counts as visible above 50 % of the AGN flux, the paper's criterion (§4).

For the defaults at z = 0.3 the cocoon emerges 11 d after the merger (rest frame). The g-band flare peaks 19 d after the GW (observed), at about the AGN brightness (22.2 mag), and stays visible for 6 d.

## Choices we made (the paper does not fix them)

- **Before t_max.** The paper does not model the rise. It switches the flare on at full brightness at t_max, when the diffusion and expansion times are equal, and shifts the decay by t_max (§3.3, eq. 23). We use the unshifted Arnett solution, which starts at emergence and declines smoothly. `onset="t_max"` gives the paper's version.
- **End of the flare.** The original code stops at t_max + 2.3 t_g. We let the formula continue.
- **Disk.** Sirko & Goodman by default, for consistency with the other models. The paper's numbers need `disk="fkr"` (caveat 2).
- **AGN template.** The code always uses Ho's template for L/L_Edd = 0.1–1; so do we.
- **Free parameters.** M_s, ṁ, M•, a, v_k, z₀/h_d, θ_k and θ₀, with the paper's values as defaults where it gives them (θ_k = 8°, θ₀ = 15°, z₀ = 5 h_d). The defaults M_s = 5×10⁶ M☉, M• = 100 M☉, v_k = 800 km/s and a = 5000 R_g are the case the paper calls most promising (§4.2). f_β = 2, f_acc = 0.1, A = 0.7 and the 50/50 energy split stay fixed, as in the paper.

## Caveats — read before fitting

1. **The paper's fluxes are about twice too bright.**
   - The paper's "luminosity distance" (1734 Mpc at z = 0.438, §3) is actually the comoving distance; the true value is 2494 Mpc.
   - So every flux and magnitude in Figs. 5 and 8 is (1+z)² too bright: 0.79 mag at z = 0.438 and 1.8 mag at z = 1.3. The detection horizons of §4.2 (ZTF to z ~ 0.25, LSST to z ~ 1.3) are too optimistic.
   - Flare/AGN ratios (Fig. 6) and all delays (Figs. 2, 3, 7) are not affected. `jrr24` uses the true distance.
2. **The disk is not specified.** The paper says "Shakura–Sunyaev" and gives no α. The authors' code uses the gas-pressure/Kramers zone at all radii with α = 0.3, which reproduces the paper's delays to 4 %. With the default Sirko & Goodman disk, the delays and amplitudes differ (for example, larger M• are allowed before eq. 4 fails).
3. **The onset choice matters.** The paper's "appear at t_max" ignores the cooling between emergence and t_max. It is about 0.6 mag brighter in g than our default at the default parameters.
4. **No cocoon, no flare** (eq. 4). For slow kicks, heavy remnants or thin disks (h_d < 2 R_HL) the model gives nothing at all. The likelihood then has a cliff in parameter space.
5. **The jet must stay collimated** (§2.1: L̃ < 1). The code returns L̃ at breakout (`model.cocoon(p)["L_tilde_c"]`); it is ~10⁻³–10⁻² for typical parameters.
6. **Geometry is idealised** (§5): a uniform disk without vertical stratification, a cylindrical cocoon, no bending of the jet by the remnant's motion, and a spherical outflow.
7. **The AGN is an average quasar spectrum**, not a disk spectrum, with a bolometric correction f_c = 3 chosen to match the disk emission (§3). Beyond the template's range (rest-frame λ < 750 Å) νL_ν is held constant.

## Differences from the original DarkFlare script (`legacy=True`)

`models/JRR24/S231206cc_JUAN_onecocoon_model.py` follows the paper (it is the authors' code). `legacy=True` reproduces it to < 0.001 mag.

- **Distance:** comoving distance used as D_L (caveat 1).
- **AGN spectrum:**
  - it is read at the observed frequency (no redshift);
  - it is rescaled by *multiplying* the logarithm instead of shifting it;
  - between template points it is a step function.
- **Light-curve sampling:**
  - the flare is sampled at 20 points from t_max to t_max + 2.3 t_g, then cut;
  - magnitudes are AGN + flare, padded with 30.01;
  - a curve is dropped if it starts after 400 days.
- **Fixed inputs and constants:**
  - z₀ = 5 h_d, and c_s is ignored in the accretion rate;
  - rounded constants (M☉ = 2×10³³ g), and m_p instead of m_u in the opacity.
- **Root finding:** eq. 10 is solved on a fixed grid, which crashes if no root is found.

## How it was checked

- **Legacy:** reproduces the original script's recorded light curves (to < 0.0007 mag), detection masks and photosphere (to 10⁻¹⁵).
- **Fig. 4:** the delays to the first SED come out at 16.7, 78.1, 20.9 and 104.9 d. The paper gives 16.9, 75.9, 20.7 and 100.7 d, and the authors' code gives the same as ours.
- **Fig. 2:** the delay components at 1000 km/s match.
- **Fig. 6:** the g-band excess at 750 km/s and 100 M☉ matches the figure.
- **Equations:**
  - the cocoon height formula equals the numerical integral of eq. 11;
  - eq. 10 holds at the solution;
  - the light curve never radiates more than the thermal energy.
- **Backends:** NumPy and JAX agree, and JAX gradients are finite.

Tests: `tests/test_jrr24.py`.
