# `chen24` — Chen & Dai (2024)

**Paper:** Chen, K., & Dai, Z.-G. 2024, "Electromagnetic Counterparts Powered by Kicked Remnants of Black Hole Binary Mergers in AGN Disks", ApJ 961, 206.
**Code:** `darkflare/models/xray/chen24.py` (X-ray family). **Detailed audit:** `audits/chen24.md`. There is no original code for this paper (the `models/Chen24` notebook is a stub of a different paper), so there is no `legacy=True` mode.

## The idea in one paragraph

The binary merges inside the AGN disk and the remnant is kicked in the disk plane. It accretes disk gas at the Bondi–Hoyle–Lyttleton rate (eq. 4) and, after t_BHL (§3.1), launches a jet perpendicular to the disk (eq. 5). The jet head drills through the disk and inflates a cocoon of hot gas around itself (eqs. 6–13). When the head reaches the surface it breaks out with a short, very hot flash. Then the two parts of the cocoon (disk gas and jet material) expand and cool, and give longer and softer flares (§4). This is mainly an X-ray model.

## What the code computes

All times below are in the source frame; the observed delay is (1+z) times longer. All the physics lives in `darkflare.physics`; the model file only wires it together.

1. **Disk at the merger radius:**
   - Sirko & Goodman (2003) table by default: half-thickness H, density ρ, sound speed c_s.
   - The jet sees a uniform layer of thickness H (no vertical profile).
   - `disk="ss"`, `"fkr"` or `"free"` are also available (caveat 5).
2. **Accretion and jet** (eqs. 4–5):
   - Ṁ = 4πG²m²ρ/(v_k² + c_s²)^{3/2}, with c_s (`accretion.bhl_rate`);
   - L_j = f Ṁ c² (`accretion.jet_power`);
   - the jet starts after t_BHL = G m/((v_k² + c_s²) v_k) (§3.1).
   - `cavity=True` adds the cavity-crossing time r_cav/v_k, with r_cav = min(r_BHL, r_Hill) (eq. 3; `kicks.cavity_radius`, `kicks.cavity_crossing_time`). It is off by default, as in the paper's results.
3. **Jet head to breakout** (eqs. 6–13; `jets.jet_breakout`):
   - head speed β_h = 1/(1 + L̃^{−1/2}) (eq. 6; `jets.head_velocity`, `jets.collimation_parameter`);
   - cocoon pressure and jet cross-section (eqs. 8–9; `jets.cocoon_pressure`, `jets.jet_cross_section`);
   - breakout at t_bre, when the head is d_bre = 1/(κρβ_h) below the surface (eq. 11);
   - cocoon energy E_c = L_j t_bre (1 − β_h) and volume V_c at breakout (eqs. 12–13).
4. **Three components** (§4):
   - **`jet_breakout`:** L = Σ_j ρ β_h³ c³ for t_h = 1/(κρβ_h²c) (eqs. 14–15). Its temperature is the shock temperature with photon starvation and Comptonization, capped at 100 keV (eqs. 16–20; `radiation.shock_temperature`, `radiation.thermal_coupling`, `radiation.comptonization_factor`, `radiation.radiation_temperature`).
   - **`disk_cocoon`:** half of E_c in disk gas, released after adiabatic expansion (eqs. 21–25; `cocoons.disk_cocoon`).
   - **`jet_cocoon`:** a fraction f_Γβ of E_c in shocked jet material moving at β_cj ≤ 0.7 (eqs. 26–30; `cocoons.jet_cocoon`).
5. **Light curve** (caveat 1): each component is released with the shape of Ma et al. (2024) eq. 19 (`lightcurves.log_breakout_cooling`):
   - it starts at t_BHL + t_bre;
   - it rises over the component's duration, then decays exponentially;
   - total energy = L × duration;
   - the temperature is constant, and the radius follows from L = 4πR²σT⁴.
   - It peaks one duration after the start, which is the paper's delay (eq. 31).
6. **Several components:** their light curves simply add up. All three are on by default.
7. **The AGN itself:** a face-on Shakura–Sunyaev disk (6–10⁴ R_g) plus an X-ray corona.
8. **Detectability:** the flare counts as visible when it outshines the AGN in the band (`visibility_ratio` = 1).

## Choices we made (the paper does not fix them)

- **Light-curve shape.** The paper gives each component's peak luminosity, duration, temperature and delay, but no time profile. We use Ma et al. (2024) eq. 19 with energy = L × duration (caveat 1).
- **Disk.** Sirko & Goodman by default, for consistency with the other models (caveat 5).
- **Comptonized temperature.** Eq. 20 is implicit (ξ depends on T); we solve it by fixed-point iteration in ln T.
- **Transparent regimes** (§4.2–4.3): set by hand in the paper (L = L_j/2, duration t_bre + t_h, T = T_bre); we do the same.
- **Cavity crossing.** Optional (`cavity=True`), off by default.
- **Opacity.** κ = 0.34 cm²/g (§3.2, Appendix).

## Caveats — read before fitting

1. **The peak is lower than the paper's luminosity.** With eq. 19 and energy = L × duration, the peak is (1 − 1/e) ≈ 0.63 of the paper's L. The paper's jet cocoon decays as t^{−4/(n+2)} with n unspecified; we do not follow that tail.
2. **Use an X-ray band.** The breakout is at ~100 keV (the cap), the disk cocoon at 5–10×10⁴ K (EUV) and the jet cocoon at 10⁶–10⁷ K (soft X-ray). In optical bands you see almost nothing. Use `band="swift-xrt"`, `"ep-wxt"`, `"erosita"`, `"xmm"`, `"nustar"`, etc.
3. **Visibility is not the paper's test.** The paper compares the flare with the bolometric AGN luminosity (Shang et al. 2011 mean quasar SED, Fig. 6). Here it is band by band against a thin disk + X-ray corona.
4. **Very short components.** The breakout lasts seconds to minutes and the jet cocoon minutes to hours (see the table below). Only the disk cocoon lasts days. Sparse data will miss the short ones.
5. **The disk is not exactly the paper's.** The paper uses SG with α = 0.1 (via Pan & Yang 2021) and a Yang et al. (2019) opacity. The shipped table is SG03 with α = 0.01; `disk="ss"` has α = 0.1. Neither reproduces the paper's disk exactly, so durations differ by factors of 2–5.
6. **Eq. 1 prefactor.** The printed 5/128 should be 5/64 for equal masses (Peters 1964): t_GW is a factor 2 off. It does not enter the light curves; `kicks.inspiral_time` uses Peters.
7. **Eq. 4 normalisation.** "1.6×10⁷ Ṁ_Edd" holds for Ṁ_Edd = L_Edd/c². With the stated Ṁ_Edd = L_Edd/(ηc²), η = 0.1, it is 1.6×10⁶. Only the text is affected.
8. **Eqs. 17 and 24** use ṅ_ph,ff = 3.5×10³⁶ ρ² T^{−1/2} with ρ in g cm⁻³ and T in K (implied, not stated). We use it as written.

## Free parameters

All of these can be fitted. Defaults are the paper's §5.1 example where it gives one.

| Parameter | Symbol | Default | Prior | Enters through |
|---|---|---|---|---|
| `smbh_mass` | M | 10⁸ M☉ | loguniform [10⁶, 10⁹] M☉ | disk state (§2), AGN brightness |
| `eddington_ratio` | Ṁ/Ṁ_Edd | 0.1 | loguniform [0.01, 1] | disk state (§2), AGN brightness |
| `binary_mass` | m_bin | 100 M☉ | loguniform [10, 300] M☉ | accretion rate (eq. 4), t_BHL (§3.1) |
| `radius_rg` | R/R_g | 700 | loguniform [10², 10⁵] | where the disk is sampled (§5.1: 700 R_g migration trap) |
| `kick_velocity` | v_k | 316 km/s | loguniform [100, 1000] km/s | accretion rate (eq. 4), t_BHL (§3.1), cavity crossing (eq. 3) |
| `jet_efficiency` | f | 0.1 | loguniform [0.01, 1] | jet power L_j = f Ṁ c² (eq. 5) |
| `jet_opening_angle` | θ₀ | 0.17 rad | loguniform [0.05, 0.5] rad | L̃, β_h and jet cross-section (eqs. 6, 9–10) |
| `jet_cocoon_fraction` | f_Γβ | 0.1 | loguniform [0.01, 0.5] | jet-cocoon energy (eqs. 26–30); only with `jet_cocoon` |
| `redshift` | z | — | uniform [0, 1] | time dilation and D_L |

## How it was checked

- **§5.1 delays** (100 M☉ remnant), paper vs here (SG03):
  - 700 R_g, 10⁸ M☉, 316 km/s: 5 d vs 4.8 d;
  - 10⁴ R_g, 10⁸ M☉, 100 km/s: 154 d vs 144 d;
  - 10⁴ R_g, 10⁷ M☉, 316 km/s: 5 d vs 5.0 d.
  - The delays are dominated by t_BHL.
- **Durations** (breakout / disk cocoon / jet cocoon) agree within factors of 2–5. For example, at 700 R_g: paper 0.21 s / 3.0×10⁴ s / 574 s; here 0.17 s / 1.4×10⁵ s / 1.3×10³ s (SG03) and 0.12 s / 4.6×10⁴ s / 736 s (`disk="ss"`). The rest of the gap is the disk.
- **Temperatures** fall in the paper's bands: ~100 keV, EUV, soft X-ray.
- **Equations:** at breakout the head is d_bre below the surface (eq. 11); L_h follows eq. 14; the Comptonized temperature solves eq. 20 and respects the 100 keV cap.
- **Light curve:** the eq. 19 shape radiates exactly its energy and peaks at (1 − 1/e) E/t_d, one t_d after the start.
- **Components:** the sum of the three equals the three run one by one in `swift-xrt`; `cavity=True` delays the flare.
- **Backends:** NumPy and JAX agree, and JAX gradients are finite.

Tests: `tests/test_ma24_chen24.py`, `tests/test_physics.py`.
