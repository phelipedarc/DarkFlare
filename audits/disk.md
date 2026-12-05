# Audit: AGN disk prescriptions

Status: code read; textbook/paper check pending.

## Three-zone Shakura–Sunyaev (`Hagn_SS`, `rhoagn_SS`; Tagawa24 and McKernan19 code)

Implemented in `darkflare/disk/shakura_sunyaev.py::three_zone_cgs`. `legacy=True` reproduces the code.

| # | Item | Code | Expected | Effect | Status |
|---|---|---|---|---|---|
| D1 | Inner-zone density, mass exponent | ρ ∝ m⁺¹ | ρ = Σ/(2H), Σ independent of m, H ∝ m ⇒ ρ ∝ m⁻¹ | ρ off by m² (10¹⁶ for 10⁸ M☉) wherever R lies in the inner zone | paper default uses m⁻¹; needs confirming |
| D2 | Boundary factor f in middle/outer zones | set to 1 | f = 1 − (3 r_s/R)^½ kept in all zones | ≤ 2 % in H, ≤ 5 % in ρ at R = 250 r_s; → 0 far out | paper default keeps f |
| D3 | Inner-zone H coefficient | 5.5×10⁴ m ṁ f cm | 3κ_es Ṁ/(8πc) = 2.2×10⁵ m ṁ f cm for Ṁ_crit = L_Edd/c² | factor 4 in H, 16 in ρ (inner zone) | **open: check against Kato, Fukue & Mineshige (2008)** |
| D4 | Zone boundaries | R_im = 18(αm)^{2/21} ṁ^{16/21} r_s, R_mo = 2.5×10³ ṁ^{2/3} r_s | as code | — | matches the usual form |
| D3b | Relevance | — | — | Tagawa et al. (2024)'s radii (10³–6×10⁴ r_g) and those of the original code's grid lie in the middle/outer zones, so D1 and D3 do not affect `tgw24` | — |
| D5 | Ṁ normalisation | Ṁ_Edd = 1.39×10¹⁸ (M/M☉) g s⁻¹ (η = 0.1), Ṁ_crit = 2.22×10⁻⁹ (M/M☉) M☉ yr⁻¹ | L_Edd/(ηc²) = 1.40×10¹⁸ for κ_es = 0.34 | < 1 % | keep |

## FKR gas-pressure / Kramers zone (`H_SS`, `rho_SS`; JRR24 and JRR25 code)

Implemented as `fkr_outer_cgs`; available to models as `LocalDisk("fkr")` (R_in = 6 G M/c², c_s = H Ω). Matches Frank, King & Raine (2002) eq. 5.49, including f^{3/5} in H and f^{11/5} in ρ with f = [1 − (R_in/R)^½]^¼. Only valid where gas pressure and free–free opacity dominate; the code applies it at all radii. With α = 0.3 it reproduces the delays of Rodríguez-Ramírez et al. (2024), Fig. 4, to ≤ 4 % (`jrr24.md`).

## Sirko & Goodman (2003) via pagn (JRR25 code)

`darkflare/disk/build_tables.py`, same settings as the JRR25 code (α = 0.01, X = 0.7, b = 0, combined opacity, ε = 0.1).

- The solution at a radius is independent of the outer edge (checked to 10⁻⁶ dex), so the JRR25 rule R_max = 10⁴ (10⁸ M☉/M)^½ R_g becomes a mask applied by the model.
- Table: log M = 5.5–10.5, log λ_Edd = −2–0 (0.125 dex), log R/R_g = 1–6.
- pagn fails part-way for 7 of 697 low-mass, low-λ disks, all beyond 3.6×10⁶ R_g (outside the table).
- pagn opens a blocking `plt.show()` window when its root finder fails; the builder forces the Agg backend.
- Interpolation accuracy against direct solves at three off-grid points (30–10⁵ R_g):

  | Quantity | median \|Δlog₁₀\| | 95th percentile | max |
  |---|---|---|---|
  | H, c_s | ≤ 0.0004 | ≤ 0.0044 | 0.14 |
  | ρ | ≤ 0.0012 | ≤ 0.013 | 0.41 |
  | T_mid | ≤ 0.0001 | ≤ 0.0013 | 0.34 |

  The maxima sit in narrow radial bands around sharp regime changes (here the Q = 1 boundary of a 2.5×10⁶ M☉, λ = 0.013 disk). For fixed M and λ_Edd, solve directly with `solve_sirko_goodman`.
