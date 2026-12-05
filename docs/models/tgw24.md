# `tgw24` — Tagawa et al. (2024)

**Paper:** Tagawa, H., Kimura, S. S., Haiman, Z., Perna, R., & Bartos, I. 2024, "Shock Cooling and Breakout Emission for Optical Flares Associated with Gravitational Wave Events" ([arXiv:2310.18392](https://arxiv.org/abs/2310.18392)).
**Code:** `darkflare/models/tgw24.py`. **Detailed audit:** `audits/tgw24.md`.

## The idea in one paragraph

A black hole embedded in an AGN disk accretes gas and launches a jet. When the binary merges, the jet direction changes and the jet drills through fresh disk gas (§2.1). The jet's head and the hot shocked gas around it (the cocoon) push out of the disk.

- **Breakout:** first there is a very short, very hot flash (§2.3). It is X-rays, not optical.
- **Shock cooling:** the cocoon then expands like a small supernova envelope. Its photons leak out once the gas is thin enough, after a diffusion time t_diff (§2.2). This is the optical flare.

The paper uses this to explain the seven ZTF flares of Graham et al. (2023).

## What the code computes

The paper works backwards: it starts from each observed flare and infers the disk. `tgw24` runs the same equations forwards, from the disk at the merger radius to the light curve. All times below are in the source frame.

1. **Disk at the merger radius:**
   - It needs the height H and the density ρ.
   - The default is the Sirko & Goodman (2003) table (pagn), as in the other models.
   - `disk="ss"` uses the three-zone Shakura–Sunyaev disk with α = 0.1, which is what the paper uses.
   - `disk="free"` makes H/a and ρ free parameters.
2. **Jet power:**
   - Gas capture rate ṁ (eq. 1).
   - Jet power L_j = f_jet/BHL × (ṁ/f_c) c² (eq. 2). Here f_jet/BHL lumps together the capture normalisation, any accretion boost and the jet efficiency.
3. **Velocities:**
   - Jet-head speed β_h and breakout delay t_break (eqs. 3–4), solved together in closed form.
   - Cocoon speed β_c = β_h θ₀, where θ₀ is the jet opening angle.
4. **The cocoon** (eqs. 5–16):
   - its mass and energy at breakout;
   - the diffusion time t_diff;
   - the shock-cooling luminosity L_SC and temperature T_BB at t_diff.
5. **Light curve**, with t′ = t − t_break (eqs. 23–24):
   - a short plateau at the breakout temperature T_BB,0 (eq. 25);
   - a planar decline, then a spherical phase;
   - from t_diff on, L = L_SC exp(−(t′²/t_diff² − 1)/2) and T = T_BB (t′/t_diff)^{−1/2}.
6. **Photosphere radius** from L = 4πR²σT⁴. The flux is that of a blackbody.
7. **The AGN itself:** a Shakura–Sunyaev thin disk, face-on.
8. **Detectability:** the flare counts as visible above 10 % of the AGN flux.

## Choices we made (the paper does not fix them)

- **Forward direction.** The paper fixes θ₀ = 0.2, f_corr = 3 and α = 0.1, then tunes f_jet/BHL until the disk height matches a Shakura–Sunyaev disk (§2.2.2, §2.5). We make f_jet/BHL, f_corr and θ₀ free parameters with the paper's values as defaults, except f_jet/BHL, whose default is 30 (the paper's fitted values range from 2 to 3000).
- **Temperature after t_diff.** The printed formula is broken (caveat 1). We use T = T_BB (t′/t_diff)^{−1/2}, which joins smoothly and matches the paper's Fig. 3b.
- **Power-law indices n and n_T.** The paper sets them so that L and T join smoothly at t_diff (§2.4); we solve for them the same way. For pair 1 this gives n = −0.039, the value the original code had hard-coded.
- **Capture rate.** We use the general form of eq. 1, with capture height min(r_Hill, H). Its normalised second line assumes r_Hill < H (caveat 3); `capture="normalised"` uses it.
- **After the gas becomes transparent** (τ_ej < 1, at t′ ≈ t_diff/√β_c ≈ 2.2 t_diff), the formulas simply continue. The paper stops there (Fig. 3), but cutting would create a jump.
- **Detection threshold:** 10 %, the cut Graham et al. (2023) used to find these flares. Tagawa et al. give none.

## Caveats — read before fitting

1. **The temperature formula after t_diff (eq. 24, last row) is a typo.**
   - As printed, T = T_BB (t′²/t_diff² − 1)^{−1/2} is infinite at t′ = t_diff.
   - The text (§2.4) says T joins smoothly there, and Fig. 3b shows it falling smoothly as roughly t′^{−0.4…−0.5}.
   - Our replacement follows the figure but is not derived in the paper.
2. **Eq. 17 and Fig. 3c are missing a factor π.**
   - The integral of 2hν³/c²/(e^{hν/kT} − 1) over all frequencies is σT⁴/π, not σT⁴.
   - The paper's inferred parameters (Table 2) and its Fig. 3c magnitudes are therefore based on optical luminosities π times (1.24 mag) too low.
   - Our pair-1 g-band peak is 16.6 mag at 3 Gpc; the figure shows ≈ 17.9 mag.
3. **Eq. 1's normalised form assumes r_Hill < H.** At the paper's own radii r_Hill/H ≈ 0.8–1.5, so the general form differs by up to ~30 % here, and more elsewhere.
4. **The model is only valid while the ejecta are optically thick** (§2.4, Fig. 3). After t_diff/√β_c treat the light curve as an extrapolation.
5. **Many parameters are degenerate** (§3.1, §4.1). f_jet/BHL and f_corr act almost the same way, because both mainly set the breakout velocity. Expect strong correlations in fits; the paper itself fixes most of them.
6. **The jet-head "breakout emission" scenario (§2.3, §3.2) is not implemented.** There the optical flare is non-thermal synchrotron light whose spectrum is given in Paper I (Tagawa et al. 2023b), not in this paper. Only the thermal shock-cooling scenario is modelled.
7. **Very fast jet heads:** if the head becomes relativistic (β_h ≳ 0.8) the non-relativistic formulas no longer apply (§2, §4.2). The model does not stop you; pair 6 of the paper is such a case.
8. **Colours:** the paper's Fig. 3d gives g − r ≈ −0.5 near t_diff for pair 1, bluer than a blackbody at its own T_BB ≈ 1.4×10⁴ K (about −0.2, which is what `tgw24` returns). The paper does not say how it computed the colours.
9. **The early phases are X-ray.** The breakout plateau and the planar phase are extremely hot (10⁵–10⁶ K) and last seconds to days; they barely matter in the optical.

## Differences from the original DarkFlare script (`legacy=True`)

`models/tagawa24/TGW24_Model.py` follows the paper's equations, with these departures. `legacy=True` reproduces them to < 0.0013 mag.

- **Wrong band:** the "i" band is actually LSST u.
- **Fixed colour:** the colour comes from a fixed radius R_diff with T = (L/4πσR_diff²)^{1/4}, not from the paper's temperature.
- **Fixed indices:** n = −0.038 and n_T = −0.338 are hard-coded, so L jumps at t_diff for most parameters.
- **Jet power:** f_jet/BHL is fixed at 2.45, although a comment says 30.
- **No breakout delay:** only t′ > t_sph is output, and t_break is not added.
- **Redshift ignored:**
  - there is no (1+z) time dilation;
  - z = 0.2825 and D_L = 1467 Mpc are hard-coded, so every redshift in the grid gives the same light curve.
- **Flux too faint:** the blackbody flux is missing a factor π (1.24 mag).
- **AGN and detectability:**
  - the AGN is a single small sphere, not a disk;
  - a point counts as detected when the flare beats it in g, and that g-band decision is applied to every band.
- **The disk:**
  - three-zone Shakura–Sunyaev with two small departures, the f factor and the inner-zone density (`audits/disk.md`);
  - neither matters at these radii.

## How it was checked

- **Legacy:** `legacy=True` reproduces the original script's recorded light curves and detection masks.
- **Table 2:** from the paper's own inputs for pair 1, the forward chain returns β_c = 0.17 (paper 0.2), L_jet = 1.0×10⁴⁸ erg/s (1×10⁴⁸), T_BB = 1.38×10⁴ K (1.4×10⁴) and t_break = 0.85 d (0.9).
- **Fig. 3:** the pair-1 plateau, phase times and peak time match. The magnitudes differ by the factor π of caveat 2.
- **Smoothness:** L and T are continuous at every phase boundary.
- **Backends:** NumPy and JAX agree, and JAX gradients are finite.

Tests: `tests/test_tgw24.py`.
