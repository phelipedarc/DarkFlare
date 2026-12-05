# Audit: Chen & Dai (2024), "Electromagnetic Counterparts Powered by Kicked Remnants of Black Hole Binary Mergers in AGN Disks", ApJ 961, 206 — `chen24` (X-ray family)

The `models/Chen24/Thermal_chen_LC.ipynb` notebook is a stub of a different paper ("Observational Properties of Thermal Emission from Relativistic Jets Embedded in AGN Disks") with syntax errors; nothing in it is used, and there is no legacy mode.

## Equations and where they live (`darkflare.physics`)

| Paper | Content | Core function |
|---|---|---|
| eq. 1 | GW inspiral time | `kicks.inspiral_time` |
| eq. 2 | mass-ratio kick (Campanelli et al. 2007) | `kicks.mass_ratio_kick` |
| eq. 3, §2.2 | cavity radius min(r_BHL, r_Hill), crossing time | `kicks.cavity_radius`, `kicks.cavity_crossing_time` |
| eq. 4 | BHL rate with c_s | `accretion.bhl_rate` |
| eq. 5 | jet power f Ṁ c² | `accretion.jet_power` |
| eqs. 6–11 | head velocity, collimation, cocoon pressure, jet cross-section, breakout | `jets.head_velocity`, `jets.collimation_parameter`, `jets.cocoon_pressure`, `jets.jet_cross_section`, `jets.jet_breakout` |
| eqs. 12–13 | cocoon energy and volume at breakout | `jets.jet_breakout` (`E_c`, `V_c`) |
| eqs. 14–15 | breakout luminosity and duration | `jets.jet_breakout` (`L_h`, `t_h`) |
| eqs. 16–20 | shock temperature, thermal coupling, Comptonization, 100 keV cap | `radiation.shock_temperature`, `radiation.thermal_coupling`, `radiation.comptonization_factor`, `radiation.radiation_temperature` |
| eqs. 21–25 | disk-cocoon cooling | `cocoons.disk_cocoon` |
| eqs. 26–30 | jet-cocoon cooling | `cocoons.jet_cocoon` |
| eq. 31 | delay | `ChenDai2024.jet` (`start`, per-component `delay`) |
| eq. 32 | kink stability Λ | `jets.kink_stability` (returned as `Lambda`) |

## Findings

| # | Where | Finding | Effect |
|---|---|---|---|
| 1 | eq. 1 | prefactor 5/128; Peters (1964) gives (5/256) c⁵a⁴/(G³ m₁m₂M), i.e. 5/64 for equal masses | factor 2 in t_GW (not used in light curves); `inspiral_time` uses Peters with the mass ratio |
| 2 | eq. 4 | "1.6×10⁷ Ṁ_Edd" holds for Ṁ_Edd = L_Edd/c²; with the stated Ṁ_Edd = L_Edd/(η c²), η = 0.1, it is 1.6×10⁶ | normalisation in the text only |
| 3 | §4 | no time profile; peak L, duration, T and delay per component; the jet cocoon decays as t^{−4/(n+2)} with n unspecified | Ma et al. (2024) eq. 19 shape used, energy = L × duration (decision) |
| 4 | eqs. 17, 24 | ṅ_ph,ff = 3.5×10³⁶ s⁻¹ cm⁻³ ρ² T^{−1/2} is used with ρ in g cm⁻³ and T in K (implied) | as written |
| 5 | eq. 20 | T_Comp is implicit (ξ depends on T) | fixed-point iteration in ln T (`radiation_temperature`) |
| 6 | §2, App. | disk: SG with α = 0.1 (via Pan & Yang 2021 equations) and a Yang et al. (2019) opacity; the shipped table is SG03 with α = 0.01 | `disk="ss"` has α = 0.1; neither reproduces the paper's disk exactly |
| 7 | §4.2–4.3 | transparent regimes set by hand (L = L_j/2, duration t_bre + t_h,bre, T = T_bre) | as written |
| 8 | Fig. 6 | the AGN background is the Shang et al. (2011) mean quasar SED; the paper's visibility test is bolometric (L > L_bol,AGN) | here: thin disk + X-ray corona, band-by-band (`visibility_ratio` = 1) |

## Checks (§5.1 examples; 100 M☉ remnant)

| Example | Delay (paper) | Delay (here, SG03) | Breakout / disk cocoon / jet cocoon duration, paper | here (SG03) | here (`disk="ss"`, α = 0.1) |
|---|---|---|---|---|---|
| 700 R_g, 10⁸ M☉, 316 km/s | 5 d | 4.8 d | 0.21 s / 3.0×10⁴ s / 574 s | 0.17 s / 1.4×10⁵ s / 1.3×10³ s | 0.12 s / 4.6×10⁴ s / 736 s |
| 10⁴ R_g, 10⁸ M☉, 100 km/s | 154 d | 144 d | 395 s / 3.0×10⁵ s / 7561 s | 741 s / 1.5×10⁶ s / 2.6×10³ s | 27 s / 4.0×10⁵ s / 2.5×10³ s |
| 10⁴ R_g, 10⁷ M☉, 316 km/s | 5 d | 5.0 d | 0.69 s / 2.2×10⁴ s / 374 s | 1.8 s / 1.1×10⁵ s / 701 s | 4.0 s / 3.8×10⁴ s / 319 s |

Delays agree (they are t_BHL); durations agree within factors of 2–5, the residual from the disk model. Temperatures fall in the paper's bands: ~100 keV (cap) for the breakout, 5–10×10⁴ K (EUV) for the disk cocoon, 10⁶–10⁷ K (soft X-ray) for the jet cocoon.
