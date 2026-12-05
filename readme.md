# DarkFlare

Light-curve models for electromagnetic counterparts of binary black hole (BBH) mergers in AGN disks. Each model returns the temperature evolution of the emission, its full spectrum over time (radio to hard X-rays), and light curves in optical/UV filters (LSST *ugrizy* by default, any speclite filter, e.g. GALEX) and X-ray bands (Swift-XRT, Einstein Probe, eROSITA, ...). The output is ready to compare with difference-imaging, forced photometry or X-ray light curves. DarkFlare only provides the models; sampling and inference are done by the calling package.

> **Status.** All seven papers in the plan are implemented (six optical models, one X-ray model), each with an audit of the paper (`audits/`) and a model page (`docs/models/`). More models can be added on the same shared physics.

## Quick start

```powershell
pip install -e .[test]          # add [jax] for the JAX models, [disk] to rebuild disk tables
```

```python
import numpy as np
import astropy.units as u
from darkflare import get_model

model = get_model("mck19")
lc = model.evaluate(time=[5, 20, 60] * u.day, band=["g", "r", "i"], redshift=0.28, smbh_mass=1e8 * u.Msun)
lc.flare_flux, lc.magnitude()                                       # µJy, AB magnitudes
xr = model.evaluate(time=[5, 20] * u.day, band="swift-xrt", redshift=0.1)
xr.flare_flux                                                       # erg s^-1 cm^-2, band energy flux
sp = model.spectrum(time=[5, 20] * u.day, spectral_axis=np.geomspace(1e-3, 10, 200) * u.keV, redshift=0.1)
sp.nu_fnu("total")                                                  # shape (N_time, N_freq)
```

## Models overview

Models come in two families (`Model.family`, `available_models(family=...)`):

- **Optical family** (`darkflare.models`): thermal photospheres. Their optical, UV and X-ray fluxes all come from the same blackbody spectrum. So every model also gives X-ray band fluxes and spectra (usually only the Wien tail; see [Spectra and X-rays](#spectra-and-x-rays)).
- **X-ray family** (`darkflare.models.xray`): papers whose X-ray emission is a component of its own (shock breakout of a jet head or outflow, non-thermal emission). Same interface, own audits and pages.

### Optical family

| Key | Reference | Status |
|---|---|---|
| `mck19` | McKernan et al. (2019), kicked Hill-sphere hotspot | **done** (NumPy + JAX, legacy) — [model page](docs/models/mck19.md) |
| `graham20` | Graham et al. (2020), ram pressure + Bondi tail | **done** (NumPy + JAX) — [model page](docs/models/graham20.md) |
| `graham23` | Graham et al. (2023), Bondi accretion to the disk exit | **done** (NumPy + JAX) — [model page](docs/models/graham23.md) |
| `tgw24` | Tagawa et al. (2024), shock cooling + breakout | **done** (NumPy + JAX, legacy) — [model page](docs/models/tgw24.md) |
| `jrr24` | Rodríguez-Ramírez et al. (2024), emerging jet cocoon | **done** (NumPy + JAX, legacy) — [model page](docs/models/jrr24.md) |
| `jrr25` | Rodríguez-Ramírez et al. (2025), wind-driven disk eruptions | **done** (NumPy + JAX, legacy) — [model page](docs/models/jrr25.md) |
| `ma24` | Ma, Wang, Wu & Wang (2024), outflow + jet head + jet/disk cocoons (components add up) | **done** (NumPy + JAX) — [model page](docs/models/ma24.md) |

### X-ray family

| Key | Reference | Status |
|---|---|---|
| `chen24` | Chen & Dai (2024), jet breakout, disk cocoon, jet cocoon | **done** (NumPy + JAX) — [model page](docs/models/chen24.md) |

The original research code is kept unchanged in `models/` as a reference. Each model has a plain-English page, `docs/models/<model>.md`: what it computes, the choices we made where the paper is silent, and the caveats to know before fitting, with section and equation references to the paper. `audits/<model>.md` lists, equation by equation, where the paper (and the original code, when there is one) has problems.

### Common conventions

- Times are observer-frame since the GW trigger (rest-frame time = t / (1+z)).
- The flare is a blackbody photosphere of radius R and temperature T. The observed flux is f_ν = (1+z) π R² B_ν(T, ν(1+z)) / D_L², equal to a face-on patch of area πR² on the disk. Multi-component models (`ma24`, `chen24`) add the components' fluxes.
- The quiescent AGN is a face-on multicolour disk (or the paper's template), so flare/AGN ratios do not depend on inclination.
- Disk-dependent models accept `disk="sg03"` (Sirko & Goodman 2003 via pagn, default) or `disk="free"` (`aspect_ratio` H/a and `density` become parameters); some also accept `"ss"` and `"fkr"` (see each model).
- Generate any parameter table with `darkflare.docs.parameter_table(model)`.

## Optical models

### `mck19` — McKernan et al. (2019), ApJL 884, L50

A GW kick strips the gas in the merged binary's Hill sphere by ram pressure. The shocked hotspot of radius R_H = a (q/3)^{1/3} (q = M_b/M_SMBH) has

- temperature T₀ = 10⁵ K (v_kick/100 km s⁻¹)²;
- light curve L = 4π R_H² σ T₀⁴ · s(t), with s a sin² rise over t_UV = R_H/(5 v_kick) followed by an exponential decay of e-folding time R_H/v_kick (the paper gives only t_UV and the duration ≈ 5 t_UV);
- **R_H < H (buried):** photons emerge between t(H − R_H) and t(H), with t(d) = d² τ/(e H c), at T_eff = ((3/8)τ + 1/(4τ))^{−1/4} T₀, conserving the radiated energy;
- AGN baseline: T(r) = T_max r^{−3/4}, T_max = 6×10⁵ K (M/10⁸ M☉)^{−1/4} ṁ^{1/4}, from 6 to 10⁴ r_g; visible above 5 % of the AGN band flux (paper Figs. 1–2).

Check: reproduces the paper's g-band hotspot/AGN ratios (Figs. 1–2) to ≈ 0.1–0.3 dex. Like those figures, the hotspot radiates as a blackbody at T₀ over the Hill sphere, which exceeds E_kick = ½ M_Hill v_kick² by 10³–10⁸ (`audits/mck19.md`); treat it as the paper's upper limit. `legacy=True` reproduces the original script to < 0.002 mag.

| Parameter | Unit | Default | Prior | Description |
|---|---|---|---|---|
| `smbh_mass` | M☉ | 10⁸ M☉ | loguniform [10⁶, 10¹⁰] M☉ | Supermassive black hole mass |
| `binary_mass` | M☉ | 65 M☉ | uniform [10, 200] M☉ | Binary mass M_b (sets the Hill radius) |
| `radius_rg` | — | 1000 | loguniform [10², 10⁵] | Merger radius in units of G M_SMBH / c² |
| `kick_velocity` | km s⁻¹ | 100 | loguniform [50, 2000] | GW recoil kick velocity |
| `eddington_ratio` | — | 0.1 | loguniform [0.01, 1] | SMBH accretion rate (AGN disk and SG03 disk) |
| `aspect_ratio`, `density` | —, g cm⁻³ | 0.01, 10⁻¹⁰ | loguniform [10⁻³, 0.1], [10⁻¹³, 10⁻⁸] | only with `disk="free"` |
| `redshift` | — | required | uniform [0, 1] | host redshift (sets D_L unless `luminosity_distance` is given) |

Options: `disk`, `r_in`, `r_disk`, `visibility_ratio`, `opacity` (for `disk="free"`).

### `graham20` — Graham et al. (2020), PRL 124, 251102

The kicked remnant first crosses its bound gas (ram-pressure phase), then accretes from the disk in a Bondi–Hoyle–Lyttleton tail until it leaves the disk:

- t_ram = G M_BBH / v_k³; E_b = ½ ρ (4π/3) R_bound³ v_k², R_bound = G M_BBH / v_k², radiated as (2E_b/t_ram) sin²(πt/2t_ram);
- L_BHL = η · 4π G² M_BBH² ρ / (v_k + c_s)³ · c² from t_ram until min(H/(v_k sin θ), t_dec);
- the observed curve is this convolved with a Maxwell–Boltzmann distribution of mean t_diff = 2τH/c (exact, energy-conserving);
- constant temperature (the paper's "constant-temperature shock", value not given): a free `temperature` parameter by default; `temperature="shock"` ties it to T_b = m_H v_k² / (3 k_B) (1.6×10⁶ K at 200 km s⁻¹, which makes the optical flare ~10⁴ times too faint for the paper's event);
- AGN baseline: Shakura–Sunyaev disk (6–10⁴ r_g) at the same Eddington ratio; visible above 25 % of the AGN band flux (the paper's selection threshold).

Check: reproduces eqs. 2, 3, 5, 6, 7 and 8 (t_ram = 19 d, t_end = 69 d, t_diff = 8 d for τ = 100, L_BHL = 2.5×10⁴⁵ erg s⁻¹). There is no original code, so no `legacy` mode. The paper's best-fit time-scales peak at ≈ 105 d observed, not at the observed ≈ 50 d (`audits/graham20.md`).

| Parameter | Unit | Default | Prior | Description |
|---|---|---|---|---|
| `smbh_mass` | M☉ | 10⁸ M☉ | loguniform [10⁶, 10¹⁰] M☉ | Supermassive black hole mass |
| `binary_mass` | M☉ | 100 M☉ | uniform [10, 200] M☉ | Mass of the merged BBH remnant M_BBH |
| `radius_rg` | — | 700 | loguniform [10², 10⁵] | Merger radius in units of G M_SMBH / c² |
| `kick_velocity` | km s⁻¹ | 200 | loguniform [50, 2000] | GW recoil kick velocity |
| `kick_angle` | deg | 60° | uniform [0°, 90°] | Kick angle to the disk mid-plane (90° = vertical) |
| `eddington_ratio` | — | 0.1 | loguniform [0.01, 1] | SMBH accretion rate (AGN disk and SG03 disk) |
| `radiative_efficiency` | — | 0.1 | fixed | η of the Bondi tail |
| `temperature` | K | 2×10⁴ K | loguniform [3×10³, 10⁶] K | Constant flare temperature (not with `temperature="shock"`) |
| `aspect_ratio`, `density` | —, g cm⁻³ | 0.01, 10⁻¹⁰ | loguniform [10⁻³, 0.1], [10⁻¹³, 10⁻⁸] | only with `disk="free"` |
| `optical_depth` | — | 100 | loguniform [1, 10⁵] | τ to the mid-plane; only with `disk="free"` (the paper fits τ independently of ρ and H) |
| `redshift` | — | required | uniform [0, 1] | host redshift |

Options: `disk`, `r_in`, `r_disk`, `visibility_ratio`, `opacity`, `temperature` (`"free"` or `"shock"`).

### `graham23` — Graham et al. (2023), ApJ 942, 99

The same Bondi–Hoyle–Lyttleton engine as `graham20`, but the bound-gas shock is dropped, there is no diffusion, and the flare lasts until the remnant crosses the τ = 1 surface of a Gaussian atmosphere:

- L = 0 before t_ram = G M_BBH / v_k³; linear rise to L_BHL = η · 4π G² M_BBH² ρ / (v_k + c_s)³ · c² at 2 t_ram; constant until t_exit = H √(2 ln τ_mp) / v_k (vertical kick, as in the paper);
- after t_exit (not specified in the paper): exponential decay with a free source-frame `decay_time`, the template the paper used to select flares;
- constant free `temperature`; Shakura–Sunyaev AGN baseline; visible above 10 % of the AGN band flux (the paper's amplitude cut).

Check: reproduces eqs. 1, 3 and 4, and Table 3's minimum kick (eq. 5) for J1249+3449. There is no original code, so no `legacy` mode. Findings (midplane ρ used up to the exit, hyper-Eddington L_BHL on SG03, t_ram > t_exit cases) are in `audits/graham23.md`.

| Parameter | Unit | Default | Prior | Description |
|---|---|---|---|---|
| `smbh_mass` | M☉ | 10⁸ M☉ | loguniform [10⁶, 10¹⁰] M☉ | Supermassive black hole mass |
| `binary_mass` | M☉ | 100 M☉ | uniform [10, 200] M☉ | Mass of the merged BBH remnant M_BBH |
| `radius_rg` | — | 1000 | loguniform [10², 10⁵] | Merger radius in units of G M_SMBH / c² |
| `kick_velocity` | km s⁻¹ | 200 | loguniform [10, 2000] | Vertical GW recoil kick velocity |
| `eddington_ratio` | — | 0.1 | loguniform [0.01, 1] | SMBH accretion rate (AGN disk and SG03 disk) |
| `radiative_efficiency` | — | 0.1 | loguniform [0.01, 0.3] | η of the Bondi accretion |
| `decay_time` | day | 50 d | loguniform [1, 1000] d | Source-frame e-folding time after the exit |
| `temperature` | K | 2×10⁴ K | loguniform [3×10³, 10⁶] K | Constant flare temperature |
| `aspect_ratio`, `density`, `optical_depth` | —, g cm⁻³, — | 0.01, 10⁻¹⁰, 100 | as `graham20` | only with `disk="free"` (τ_mp = `optical_depth`) |
| `redshift` | — | required | uniform [0, 1] | host redshift |

Options: `disk`, `r_in`, `r_disk`, `visibility_ratio`, `opacity`.

### `tgw24` — Tagawa et al. (2024), arXiv:2310.18392

At merger the remnant's jet is reoriented and drills through the disk; the shocked cocoon breaks out and then cools as it expands. The paper solves its equations backwards (from an observed flare to the disk); `tgw24` runs them forwards, from the disk at the merger radius:

- jet power L_j = f_jet/BHL ṁ c² from the capture rate of eq. 1; jet-head and cocoon velocities (eqs. 3–4, β_c = β_h θ₀); breakout time t_break;
- cocoon mass, energy, diffusion time t_diff, shock-cooling luminosity L_SC and temperature T_BB (eqs. 5–16);
- light curve from t_break (eqs. 23–24): breakout plateau, planar and spherical phases, then L = L_SC exp(−(t′²/t_diff² − 1)/2), T = T_BB (t′/t_diff)^{−1/2}; the power-law indices n, n_T make L and T continuous at t_diff;
- Shakura–Sunyaev AGN baseline; visible above 10 % of the AGN band flux.

Check: reproduces Table 2 (pair 1) from its own inputs and the shape of Fig. 3; `legacy=True` reproduces the original script to < 0.0013 mag. See `docs/models/tgw24.md` for the caveats (a singular temperature formula, a missing π in eq. 17 and Fig. 3c, the validity limit τ_ej > 1).

| Parameter | Unit | Default | Prior | Description |
|---|---|---|---|---|
| `smbh_mass` | M☉ | 10⁸ M☉ | loguniform [10⁶, 10¹⁰] M☉ | Supermassive black hole mass |
| `binary_mass` | M☉ | 100 M☉ | uniform [10, 200] M☉ | Merger remnant mass m_BH |
| `radius_rg` | — | 5000 | loguniform [10², 10⁵] | Merger radius in units of G M_SMBH / c² |
| `eddington_ratio` | — | 0.1 | loguniform [0.01, 1] | SMBH accretion rate (AGN disk and disk model) |
| `jet_bhl_factor` | — | 30 | loguniform [1, 300] | f_jet/BHL = f_c f_acc η_j |
| `delay_correction` | — | 3 | uniform [1, 5] | f_corr, path-length factor for jet inclination (1 to 1/θ₀) |
| `jet_opening_angle` | rad | 0.2 | loguniform [0.05, 0.5] | θ₀ of the injected jet |
| `aspect_ratio`, `density` | —, g cm⁻³ | 0.01, 10⁻¹⁰ | loguniform [10⁻³, 0.1], [10⁻¹³, 10⁻⁸] | only with `disk="free"` |
| `redshift` | — | required | uniform [0, 1] | host redshift |

Options: `disk` (`"sg03"`, `"ss"` = three-zone Shakura–Sunyaev with `alpha`, `"free"`), `alpha` (0.1), `r_in`, `r_disk`, `visibility_ratio`, `capture` (`"general"` or `"normalised"`).

### `jrr24` — Rodríguez-Ramírez et al. (2024), MNRAS 527, 6076

A BBH merges above the disk; the kicked remnant falls in, accretes and launches jets roughly parallel to the disk, and one jet cocoon emerges on the observer's side and cools like a supernova envelope:

- entry delay t_ent = (z₀ − h_d)/(v_k cos θ_k), jet formation t_j = 2R_HL/v_k; a cocoon forms only if h_d > 2R_HL (eqs. 1–4);
- jet power L_j = Ṁc², Ṁ = 0.1 × Bondi–Hoyle–Lyttleton (eqs. 7–8); cocoon height and radius from Bromberg et al. (2011), breakout time t_c from eq. 10; mass M₀ = ρπr_c²z_H, energy E₀ = L_j t_bh (eqs. 5–14);
- expanding sphere of radius R₀ = (3V₀/4π)^{1/3}, half of E₀ kinetic, half thermal (eqs. 16–20); Arnett (1980) diffusion light curve L = (E_th/t_d,0) exp(−t_e²/(2t_d,0 t_h,0) − t_e/t_d,0) from the moment the cocoon emerges, R = R₀ + u₀t_e, T_eff from L = 4πR²σT⁴ (eqs. 21–24);
- AGN baseline: the Ho (2008) quasar template scaled by eq. 28 (f_c = 3); visible above 50 % of the AGN band flux (the paper's §4 criterion).

Check: reproduces the Fig. 4 delays (≤ 4 %), the Fig. 2 delay components and the Fig. 6 excess with the paper code's disk (`disk="fkr"`); `legacy=True` reproduces the original script to < 0.0007 mag. The paper's D_L is the comoving distance, so its fluxes (Figs. 5, 8) are (1+z)² too bright; see `docs/models/jrr24.md` for this and the other caveats (onset at t_max, the eq. 4 cliff, the unspecified disk).

| Parameter | Unit | Default | Prior | Description |
|---|---|---|---|---|
| `smbh_mass` | M☉ | 5×10⁶ M☉ | loguniform [10⁶, 10⁸] M☉ | Supermassive black hole mass M_s (paper: 5×10⁶–5×10⁷) |
| `eddington_ratio` | — | 0.05 | loguniform [0.01, 0.1] | ṁ = Ṁ_s / (1.39×10¹⁸ (M_s/M☉) g s⁻¹) |
| `binary_mass` | M☉ | 100 M☉ | loguniform [10, 1000] M☉ | Merger remnant mass M• |
| `radius_rg` | — | 5000 | loguniform [10³, 10⁴] | Merger radius a in units of G M_s / c² |
| `kick_velocity` | km s⁻¹ | 800 | loguniform [100, 2000] | GW recoil kick velocity v_k |
| `merger_height` | — | 5 | loguniform [1, 100] | z₀/h_d, height of the merger above the mid-plane |
| `kick_angle` | deg | 8° | uniform [0°, 30°] | θ_k, kick angle to the disk normal |
| `jet_opening_angle` | deg | 15° | uniform [5°, 30°] | θ₀, jet opening angle at the base |
| `aspect_ratio`, `density` | —, g cm⁻³ | 0.01, 10⁻¹⁰ | loguniform [10⁻³, 0.1], [10⁻¹³, 10⁻⁸] | only with `disk="free"` |
| `redshift` | — | required | uniform [0, 1] | host redshift |

Options: `disk` (`"sg03"`, `"fkr"` = gas-pressure/Kramers Shakura–Sunyaev zone of the paper's code, `"ss"`, `"free"`), `alpha` (0.3, for `"fkr"` and `"ss"`), `onset` (`"emergence"` or `"t_max"`, the paper's eq. 23 as printed), `visibility_ratio` (0.5).

### `jrr25` — Rodríguez-Ramírez, Nemmen & Bom (2025), arXiv:2407.09945v2

The BBH merges inside its pre-merger cavity at the disk mid-plane; the kicked remnant enters the disk, accretes and drives a wind that ejects disk gas above ("upper") and below ("lower") its path; each ejection cools like a small supernova:

- Gaussian vertical disk; wind from s_m,w = tan θ_k r_cav + sin θ_k R_HL to h_d; valid if R_HL < h_d and s_m,w < h_d (eqs. 3–7, 37);
- energy E₀ = η_w η_in 2π (GM•c)² Σ_E / (sin θ_k v_k (c_s²+v_k²)^{3/2}) per ejection; mass and volume of the wedge of half-angle θ_w (eqs. 13–20, in closed form);
- expansion starts at t₀ = t_cav + t_HL + t_bo (Weaver wind-bubble breakout, eqs. 25–26); Arnett (1980) diffusion light curve from t₀ (eqs. 27–33);
- Sirko & Goodman disk cut at a_max = 10⁴ (M_S/10⁸ M☉)^{−1/2} R_g (eq. A1); Ho (2008) AGN template (eqs. 39–40); visible above 25 % of the AGN band flux (r_th).

Check: reproduces all eight delays printed in Figs. 4–5 to < 1 %, the Fig. 10 delay budget and the Fig. 6 g-band peak; `legacy=True` (needs pagn) reproduces the original script to < 0.0007 mag. The code implements v2 of the paper (v1 is a different model). See `docs/models/jrr25.md` for the caveats (two typos, the onset, the validity cliff, very short flares around 10⁶ M☉).

| Parameter | Unit | Default | Prior | Description |
|---|---|---|---|---|
| `smbh_mass` | M☉ | 10⁶ M☉ | loguniform [10⁶, 10⁸] M☉ | M_S, SMBH mass: R_g, cavity (eq. 1), disk, AGN level (eq. 40), disk edge (eq. A1) |
| `eddington_ratio` | — | 0.025 | loguniform [0.01, 0.1] | ṁ_S, SMBH accretion rate: SG03 disk h_d, ρ_c, c_s (eq. 3, App. A) and AGN level (eq. 40); paper 0.005–0.1, table starts at 0.01 |
| `binary_mass` | M☉ | 20 M☉ | loguniform [10, 150] M☉ | M•, remnant mass: cavity (eq. 1), R_HL (eq. 4), inflow (eq. 9), energy E₀ (eq. 13) |
| `radius_rg` | — | 9000 | loguniform [500, 5×10⁴] | a/R_g, merger radius: disk state, cavity (eq. 1); no flare beyond a_max (eq. A1) |
| `kick_velocity` | km s⁻¹ | 300 | loguniform [100, 400] | v_k: R_HL (eq. 4), inflow (eq. 9), E₀ (eq. 13), delays t_cav, t_HL, t_bo (eqs. 25–26) |
| `kick_angle` | deg | 10° | uniform [5°, 15°] | θ_k, kick angle to the disk **plane**: heights s_m, s_m,w (eq. 5), E₀ (eq. 13), wedge (eq. 20), t_cav (eq. 25) |
| `wind_opening_angle` | deg | 45° | uniform [15°, 75°] | θ_w, wind half-opening angle: ejecta volume and mass (eqs. 16–20); paper uses 45° only |
| `inflow_efficiency` | — | 0.1 | loguniform [0.05, 0.5] | η_in, inflow in units of the BHL rate (eq. 9): scales E₀ (eq. 13) and t_bo (eq. 26) |
| `wind_efficiency` | — | 0.05 | loguniform [0.01, 0.1] | η_w, wind power L_w = η_w Ṁ_in c² (eq. 8): scales E₀ (eq. 13) and t_bo (eq. 26) |
| `aspect_ratio`, `density` | —, g cm⁻³ | 0.01, 10⁻¹⁰ | loguniform [10⁻³, 0.1], [10⁻¹³, 10⁻⁸] | only with `disk="free"` |
| `redshift` | — | required | uniform [0, 1] | host redshift |

Options: `eruption` (`"upper"` or `"lower"`), `disk` (`"sg03"`, `"ss"`, `"fkr"`, `"free"`), `alpha` (0.01), `outer_edge` (True), `onset` (`"emergence"` or `"t_max"`), `visibility_ratio` (0.25).

### `ma24` — Ma, Wang, Wu & Wang (2024), arXiv:2409.18567

The kicked remnant accretes disk gas at the BHL rate (eq. 2). After t_BHL = G M_bh / v_k³ (eq. 21) it powers an isotropic outflow and/or a jet. Up to four components break out of the Gaussian disk (eq. 1); the selected ones add up:

- **`outflow`**: L_w = η_w Ṁ v_w² (eq. 3) drives a thin-shell forward/reverse shock (eqs. 4–9) until the optical depth above the shock is c/v_s; thermal energy E_th = ∫ L_th dt (eqs. 10–11); release time t_d,bo from the breakout radius to the photosphere (eqs. 16–18);
- **`jet_head`**: L_j = η_j Ṁ c² (eq. 12); head propagation as in Chen & Dai (2024), β_h from Bromberg et al. (2011); breakout where the disk has τ = 1/β_h; E_th = L_h t_d,bo (eq. 14);
- **`disk_cocoon`, `jet_cocoon`**: cocoon energy ∫ L_j (1 − β_h) dt (eq. 15), half per cocoon, then Chen & Dai (2024) eqs. 21–30; released from jet breakout over the cocoon diffusion time;
- each component radiates E_th with the breakout + cooling shape of eq. 19 (rise over t_d,bo, then exponential decay); T_eff from eq. 20;
- AGN baseline: Shakura–Sunyaev disk (6–10⁴ R_g) plus the X-ray corona; visible above 10 % of the AGN band flux.

Check: reproduces the normalisations of eqs. 2, 3, 12 and 14 and t_BHL = 8.5 d for Table 1 (paper ≈ 9 d). Eq. 19 radiates exactly E_th. The thin-shell solution agrees with the full stiff equation to 0.1–0.3 %. **Fig. 2 is not reproduced**: the paper's Cantiello et al. (2021) disk is not specified, and on SG03 the outflow is ~7× fainter in g (use `disk="free"` to enter the paper's disk state). Typos in eqs. 5, 10 and 13 are listed in `audits/ma24.md`. No original code, so no `legacy` mode.

| Parameter | Unit | Default | Prior | Description |
|---|---|---|---|---|
| `smbh_mass` | M☉ | 10⁸ M☉ | loguniform [10⁶, 10⁹] M☉ | M_SMBH: disk state and AGN baseline (Table 1) |
| `eddington_ratio` | — | 0.1 | loguniform [0.01, 1] | SMBH accretion rate: disk state and AGN baseline |
| `binary_mass` | M☉ | 150 M☉ | loguniform [10, 300] M☉ | M_bh, remnant mass: BHL rate (eq. 2), t_BHL (eq. 21), gravity on the shell (eq. 9) |
| `radius_rg` | — | 752 | loguniform [10², 10⁵] | r/R_g, merger radius (= 2 f_r; Table 1: f_r = 376) |
| `kick_velocity` | km s⁻¹ | 300 | loguniform [30, 1000] | v_k: BHL rate (eq. 2), t_BHL (eq. 21) |
| `wind_velocity` | km s⁻¹ | 10⁵ | loguniform [3×10³, 10⁵] | v_w, outflow velocity (eqs. 3, 5–6); only with `outflow` |
| `wind_efficiency` | — | 0.63 | loguniform [0.1, 10] | η_w, outflow power (eq. 3); only with `outflow` |
| `jet_efficiency` | — | 16 | loguniform [0.1, 100] | η_j, jet power (eq. 12); only with jet components |
| `jet_opening_angle` | rad | 0.2 | loguniform [0.05, 0.5] | θ₀ (eq. 13; not given in the paper); only with jet components |
| `jet_cocoon_fraction` | — | 0.1 | loguniform [0.01, 0.5] | f_Γβ, cocoon energy in jet-cocoon material; only with `jet_cocoon` |
| `aspect_ratio`, `density` | —, g cm⁻³ | 0.01, 10⁻¹⁰ | loguniform [10⁻³, 0.1], [10⁻¹³, 10⁻⁸] | only with `disk="free"` |
| `redshift` | — | required | uniform [0, 1] | host redshift |

Options: `components` (any of `"outflow"`, `"jet_head"`, `"jet_cocoon"`, `"disk_cocoon"`; default `("outflow",)`), `disk` (`"sg03"`, `"ss"`, `"fkr"`, `"free"`), `alpha` (0.1), `n_steps` (700, RK4 steps of the thin shell), `r_in`, `r_disk`, `visibility_ratio` (0.10).

## X-ray models

### `chen24` — Chen & Dai (2024), ApJ 961, 206

The kicked remnant accretes disk gas (BHL with c_s, eq. 4). After t_BHL (§3.1) it launches a jet of power L_j = f Ṁ c² (eq. 5) perpendicular to the disk. The jet head crosses the disk and breaks out (eqs. 6–11). Three thermal components follow (§4) and add up:

- **`jet_breakout`**: L = Σ_j ρ β_h³ c³ for t_h = 1/(κ ρ β_h² c), at the shock temperature with Comptonization, capped at 100 keV (eqs. 14–20);
- **`disk_cocoon`**: half the cocoon energy E_c = L_j t_bre (1 − β_h) in disk gas, released after adiabatic expansion (eqs. 21–25);
- **`jet_cocoon`**: a fraction f_Γβ of E_c in shocked jet material with β_cj ≤ 0.7 (eqs. 26–30);
- the paper gives each component's peak L, duration, T and delay (eq. 31) but no time profile. Here each is released with the shape of Ma et al. (2024) eq. 19 from t_BHL + t_bre, rise time = its duration, energy = L × duration, at constant T;
- AGN baseline: Shakura–Sunyaev disk plus the X-ray corona; visible when the flare outshines the AGN in the band (`visibility_ratio` = 1).

Check: the three §5.1 examples give delays of 4.8, 144 and 5.0 d (paper 5, 154, 5 d). Durations agree within factors of 2–5, the residual from the disk model. Temperatures fall in the paper's bands: ~100 keV (cap) for the breakout, 5–10×10⁴ K for the disk cocoon, 10⁶–10⁷ K for the jet cocoon. Findings (eq. 1 prefactor vs Peters 1964, eq. 4 normalisation, the unspecified time profile) are in `audits/chen24.md`. The notebook in `models/Chen24/` belongs to another paper, so there is no `legacy` mode.

| Parameter | Unit | Default | Prior | Description |
|---|---|---|---|---|
| `smbh_mass` | M☉ | 10⁸ M☉ | loguniform [10⁶, 10⁹] M☉ | M, SMBH mass (disk, AGN; §2) |
| `eddington_ratio` | — | 0.1 | loguniform [0.01, 1] | Ṁ/Ṁ_Edd of the SMBH (disk, AGN; §2) |
| `binary_mass` | M☉ | 100 M☉ | loguniform [10, 300] M☉ | m_bin, remnant mass: accretion rate (eq. 4), t_BHL (§3.1) |
| `radius_rg` | — | 700 | loguniform [10², 10⁵] | R/R_g, merger radius (§5.1: 700 R_g migration trap) |
| `kick_velocity` | km s⁻¹ | 316 (10^2.5) | loguniform [100, 1000] | v_k, recoil kick in the disk plane: accretion rate (eq. 4), t_BHL |
| `jet_efficiency` | — | 0.1 | loguniform [0.01, 1] | f, jet power over Ṁ_BHL c² (eq. 5) |
| `jet_opening_angle` | rad | 0.17 | loguniform [0.05, 0.5] | θ₀, initial jet opening angle (eqs. 9–10) |
| `jet_cocoon_fraction` | — | 0.1 | loguniform [0.01, 0.5] | f_Γβ, cocoon energy in the emitting jet-cocoon material (eqs. 26–30); only with `jet_cocoon` |
| `aspect_ratio`, `density` | —, g cm⁻³ | 0.01, 10⁻¹⁰ | loguniform [10⁻³, 0.1], [10⁻¹³, 10⁻⁸] | only with `disk="free"` |
| `redshift` | — | required | uniform [0, 1] | host redshift |

Options: `components` (any of `"jet_breakout"`, `"disk_cocoon"`, `"jet_cocoon"`; all by default), `disk` (`"sg03"`, `"ss"`, `"fkr"`, `"free"`), `alpha` (0.1, the paper's), `cavity` (False; True adds the cavity-crossing time of eq. 3), `r_in`, `r_disk`, `visibility_ratio` (1.0).

## Core physics (`darkflare.physics`)

Models are built from shared physics functions. Each takes plain cgs floats (or arrays) and an array backend `xp` (NumPy or JAX), so it works inside any model kernel and can be differentiated. Each docstring names the papers and equations it implements. `ma24` and `chen24` are written entirely on these functions; `jrr24` and `jrr25` have been refactored onto them.

| Module | Content | Papers / equations |
|---|---|---|
| `accretion` | Bondi–Hoyle–Lyttleton rate and radius, t_BHL, outflow and jet powers, Eddington luminosity | Edgar (2004); Ma et al. (2024) eqs. 2, 3, 12; Chen & Dai (2024) eqs. 4–5; Rodríguez-Ramírez et al. (2024) eq. 8, (2025) eq. 9 |
| `kicks` | mass-ratio recoil kick, GW inspiral time, Hill radius, cavity radius and crossing time | Campanelli et al. (2007); Peters (1964); Chen & Dai (2024) eqs. 1–3; Rodríguez-Ramírez et al. (2025) eq. 1 |
| `vertical` | Gaussian vertical disk: density, column, optical depth, photosphere and breakout heights, enclosed mass, diffusion time (closed forms) | Kato et al. (1998, 2008); Ginzburg & Balberg (2012); Ma et al. (2024) eqs. 1, 16–18; Rodríguez-Ramírez et al. (2025) eqs. 3, 14, 18–19 |
| `shells` | Weaver wind bubble; thin-shell forward/reverse-shock outflow integrated to breakout | Weaver et al. (1977); Faucher-Giguère & Quataert (2012); Ma et al. (2024) eqs. 4–11; Rodríguez-Ramírez et al. (2025) eq. 26 |
| `jets` | collimation parameter, head velocity and height, cocoon radius, pressure and velocity, jet cross-section, kink stability, breakout, cocoon energy | Bromberg et al. (2011); Chen & Dai (2024) eqs. 6–15, 32; Ma et al. (2024) eqs. 13–15 |
| `radiation` | shock temperature, thermal coupling, Comptonization, observed temperature with a 100 keV cap | Nakar & Sari (2010); Chen & Dai (2024) eqs. 16–20, 23–25 |
| `cocoons` | disk-cocoon and jet-cocoon cooling emission after jet breakout | Chen & Dai (2024) eqs. 21–30 |
| `lightcurves` | Arnett diffusion curve; breakout + cooling shape; T_eff from L and R (log form, finite JAX gradients) | Arnett (1980); Chatzopoulos et al. (2012); Ma et al. (2024) eqs. 19–20; Rodríguez-Ramírez et al. (2024) eqs. 23–24, (2025) eqs. 31, 33 |

## Usage

### Units

All inputs and outputs are `astropy.units.Quantity`. A bare number for a dimensional parameter raises `darkflare.UnitError`.

```python
import astropy.units as u
from darkflare import get_model

model = get_model("mck19")
lc = model.evaluate(
    time=[5, 20, 60] * u.day,            # observer frame, since the GW trigger
    band=["g", "r", "i"],                # one label per point
    redshift=0.28,
    smbh_mass=1e8 * u.Msun,              # ... model parameters
)
lc.temperature      # K
lc.flare_flux       # µJy, flare alone (excess over the AGN)
lc.agn_flux         # µJy, quiescent AGN
lc.visible          # flare detectable against the AGN
lc.observed_flux    # µJy, flare_flux where visible, else 0
lc.magnitude()      # AB magnitudes

get_model("ma24", components=("outflow", "jet_head"))   # model options go to get_model
```

### Legacy mode

`legacy=True` reproduces the original DarkFlare research scripts (kept in `models/`) instead of the paper. It exists for `mck19`, `tgw24`, `jrr24` and `jrr25`, which had original code; the tests check the match to < 0.002 mag. Models without original code (`graham20`, `graham23`, `ma24`, `chen24`) raise an error. Legacy mode covers the optical code only, so X-ray bands and `spectrum` always use the paper versions.

### For an inference package

```python
f = model.compile(time, band)        # units checked once
f.parameter_names, f.parameter_units
f.output_unit                        # µJy for optical/UV bands, erg s^-1 cm^-2 for X-ray bands
flux = f(theta)                      # theta: plain floats in f.parameter_units

fj = model.compile(time, band, backend="jax")   # jitted, float64; fj.jitted for jax.grad / vmap
```

Timing for 300 points (one CPU core): ≈ 15 ms with NumPy and ≈ 1.5 ms with JAX for `mck19`, `graham20`, `graham23`, `tgw24`, `jrr24` and `jrr25`; ≈ 4–6 ms with JAX and ≈ 0.2 s with NumPy for `ma24` (the thin-shell ODE); ≈ 1 ms with JAX for `chen24`.

Each `Parameter` carries its unit, default, prior range (`Prior`: uniform / loguniform / fixed), description and reference, as plain data.

## Spectra and X-rays

```python
sp = model.spectrum(time=[5, 20] * u.day, spectral_axis=np.geomspace(1e-3, 10, 200) * u.keV,
                    redshift=0.1)                # also frequencies or wavelengths
sp.flare_fnu, sp.agn_fnu        # f_nu, shape (N_time, N_freq) and (N_freq,)
sp.nu_fnu("total"), sp.nu_lnu("flare"), sp.energy, sp.wavelength

lc = model.evaluate(time, band="swift-xrt", redshift=0.1,
                    nh_galactic=3e20 * u.cm**-2, nh_host=1e21 * u.cm**-2)
lc.flare_flux                   # erg s^-1 cm^-2, band energy flux
```

- **X-ray bands** (`darkflare.xray.XRAY_BANDS`, nominal energy ranges, no instrument response): `swift-xrt` 0.3–10, `ep-wxt` 0.5–4, `ep-fxt` 0.3–10, `erosita` 0.2–2.3, `chandra` 0.5–7, `xmm` 0.2–12, `nicer` 0.2–12, `nustar` 3–79, `maxi-gsc` 2–30, `rosat` 0.1–2.4 keV, or any `"xray:E1-E2"` (keV). The flux is the band energy flux ∫ f_ν dν (erg s⁻¹ cm⁻²). Optical/UV and X-ray bands return different quantities, so evaluate or compile them separately (`f.output_unit` says which).
- **UV**: any speclite filter, e.g. `galex-fuv`, `galex-nuv`. Swift-UVOT, ULTRASAT and UVEX curves are not in speclite yet; their emission is available through `spectrum`.
- **Absorption** (optional): Morrison & McCammon (1983) photoelectric cross-sections; Galactic N_H at the observed energy, host N_H at the rest energy. Optical bands are not extincted.
- **Quiescent AGN in X-rays**: a corona added to every model's AGN: L_ν(2 keV) from L_ν(2500 Å) with Lusso & Risaliti (2016), photon index 1.9, exponential cutoff at 300 keV, above 0.1 keV rest (`Model.agn_corona`, `xray_photon_index`, `xray_cutoff_kev`, `xray_min_kev`). The resulting α_ox agrees with Just et al. (2007) to 0.04. It adds nothing in optical/UV bands.
- `legacy=True` reproduces the original optical code only, so X-ray bands and `spectrum` use the paper versions.
- NumPy and JAX agree in X-ray bands too, with absorption, and gradients are finite.

## Disk properties

Models take the local disk state (scale height, density, sound speed) from analytic Shakura–Sunyaev forms (`darkflare.disk.shakura_sunyaev`) or from interpolated Sirko & Goodman (2003) solutions computed with [pagn](https://gitlab.com/aatrani/pagn) (Gangardt et al.; `darkflare.disk.DiskTable`). With `disk="free"`, the aspect ratio and density are model parameters instead. `audits/disk.md` documents the disk choices.

## Tests

```powershell
python -m pytest                 # add -m "not slow" to skip tests that call pagn
python tests/legacy/make_reference.py   # re-record the original code's outputs
```

## References

### Models

- McKernan, B., Ford, K. E. S., Bartos, I., et al. 2019, ApJL, 884, L50 — doi:10.3847/2041-8213/ab4886 (`mck19`)
- Graham, M. J., Ford, K. E. S., McKernan, B., et al. 2020, PRL, 124, 251102 — arXiv:2006.14122 (`graham20`)
- Graham, M. J., McKernan, B., Ford, K. E. S., et al. 2023, ApJ, 942, 99 — doi:10.3847/1538-4357/aca480 (`graham23`)
- Tagawa, H., Kimura, S. S., Haiman, Z., Perna, R., & Bartos, I. 2024, "Shock Cooling and Breakout Emission for Optical Flares Associated with Gravitational Wave Events" — arXiv:2310.18392 (`tgw24`)
- Rodríguez-Ramírez, J. C., Bom, C. R., Fraga, B., & Nemmen, R. 2024, MNRAS, 527, 6076 — doi:10.1093/mnras/stad3575 (`jrr24`)
- Rodríguez-Ramírez, J. C., Nemmen, R., & Bom, C. R. 2025, "Optical and UV Flares from Binary Black Hole Mergers in Active Galactic Nuclei" — arXiv:2407.09945v2 (`jrr25`)
- Ma, Wang, Wu & Wang 2024, "Electromagnetic Flares Associated with Gravitational Waves from Binary Black Hole Mergers in AGN Accretion Disks" — arXiv:2409.18567 (`ma24`)
- Chen, K., & Dai, Z.-G. 2024, ApJ, 961, 206, "Electromagnetic Counterparts Powered by Kicked Remnants of Black Hole Binary Mergers in AGN Disks" (`chen24`)

### Physics

- Arnett, W. D. 1980, ApJ, 237, 541 (diffusion light curve of an expanding sphere)
- Bromberg, O., Nakar, E., Piran, T., & Sari, R. 2011, ApJ, 740, 100 (jet head and cocoon)
- Campanelli, M., Lousto, C., Zlochower, Y., & Merritt, D. 2007, ApJL, 659, L5 (recoil kicks)
- Chatzopoulos, E., Wheeler, J. C., & Vinko, J. 2012, ApJ, 746, 121 (generalized diffusion light curves)
- Edgar, R. 2004, New Astron. Rev., 48, 843 (Bondi–Hoyle–Lyttleton accretion)
- Faucher-Giguère, C.-A., & Quataert, E. 2012, MNRAS, 425, 605 (thin-shell outflow)
- Ginzburg, S., & Balberg, S. 2012, ApJ, 757, 178 (photon diffusion time after breakout)
- Nakar, E., & Sari, R. 2010, ApJ, 725, 904 (shock breakout temperature and Comptonization)
- Peters, P. C. 1964, Phys. Rev., 136, B1224 (GW inspiral time)
- Weaver, R., McCray, R., Castor, J., Shapiro, P., & Moore, R. 1977, ApJ, 218, 377 (wind bubble)

### Disks, AGN and X-rays

- Sirko, E., & Goodman, J. 2003, MNRAS, 341, 501 (SG03 disk)
- Gangardt, D., Trani, A. A., Bonnerot, C., & Gerosa, D. 2024, MNRAS, 530, 3689 (pagn)
- Frank, J., King, A., & Raine, D. 2002, Accretion Power in Astrophysics, 3rd ed. (gas-pressure/Kramers disk, eq. 5.49)
- Kato, S., Fukue, J., & Mineshige, S. 2008, Black-Hole Accretion Disks (three-zone Shakura–Sunyaev disk)
- Ho, L. C. 2008, ARA&A, 46, 475 (AGN template SED)
- Morrison, R., & McCammon, D. 1983, ApJ, 270, 119 (X-ray photoelectric absorption)
- Lusso, E., & Risaliti, G. 2016, ApJ, 819, 154 (AGN L_2keV–L_2500 relation)
- Just, D. W., Brandt, W. N., Shemmer, O., et al. 2007, ApJ, 665, 1004 (α_ox, used as a check)
