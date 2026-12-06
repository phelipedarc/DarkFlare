# `DarkFlare`

Whether binary black hole (BBH) mergers produce observable electromagnetic (EM) counterparts is an open question, and no emission mechanism has been established. The proposed mechanisms give a wide variety of delays, time-scales and flare shapes, which makes such transients hard to confirm.

`DarkFlare` computes light curves and spectra of EM counterparts of BBH mergers in the accretion disks of active galactic nuclei (AGN). With `DarkFlare` you can explore the parameter space of each scenario: delay times, peak absolute magnitudes and light-curve evolution. The Sirko & Goodman (2003) disk tables are computed with pagn (Gangardt et al. 2024). Eight published models are implemented (table below). Each returns the photosphere temperature and radius, the spectrum from radio to hard X-rays, fluxes in optical and UV filters (LSST *ugrizy* by default, any speclite filter) and band fluxes for X-ray instruments, together with the quiescent AGN emission.

Documentation: https://darkflare.readthedocs.io/en/latest/

## Install

```bash
pip install -e .                 # core: numpy, scipy, astropy, speclite
pip install -e ".[jax]"          # jitted, differentiable likelihoods
pip install -e ".[disk]"         # pagn, to rebuild the Sirko & Goodman disk tables
```

## Example

```python
import numpy as np
import astropy.units as u
import darkflare

model = darkflare.get_model("tgw24")
t = np.geomspace(1, 300, 200) * u.day                      # observer frame, since the GW trigger
lc = model.evaluate(t, "g", redshift=0.1, smbh_mass=1e8 * u.Msun)
lc.flare_flux, lc.agn_flux, lc.magnitude()                 # µJy, µJy, AB mag

xr = model.evaluate(t, "swift-xrt", redshift=0.1)          # erg s^-1 cm^-2, 0.3-10 keV
sp = model.spectrum([1, 10] * u.day, np.geomspace(1e-4, 10, 300) * u.keV, redshift=0.1)

f = model.compile(t, "g", backend="jax")                   # f(theta) for samplers
```

## Models

| Key | Reference |
|---|---|
| `mck19` | McKernan et al. 2019, ApJL 884, L50 |
| `graham20` | Graham et al. 2020, PRL 124, 251102 |
| `graham23` | Graham et al. 2023, ApJ 942, 99 |
| `tgw24` | Tagawa et al. 2024, arXiv:2310.18392 |
| `jrr24` | Rodríguez-Ramírez et al. 2024, MNRAS 527, 6076 |
| `jrr25` | Rodríguez-Ramírez, Nemmen & Bom 2025, arXiv:2407.09945 |
| `ma24` | Ma, Wang, Wu & Wang 2024, arXiv:2409.18567 |
| `chen24` | Chen & Dai 2024, ApJ 961, 206 (X-ray) |

Each model has a page in the documentation (`models/<key>`) with its equations, parameters, light curves and caveats.

## Credits and citation

`DarkFlare` was conceived, written and developed by Phelipe Darc at the Computing and Artificial Intelligence Laboratory (LAB-IA) of the Brazilian Center for Research in Physics (CBPF). It is based on the legacy models of the paper "Long-Term Optical Follow Up of S231206cc: Multi-Model Constraints on BBH Merger Emission in AGN Disks" (Darc et al. 2025).

If you use `DarkFlare` for science, follow-up planning or a publication, please cite Darc et al. (2025) and the papers of the scenarios you use.

It uses pagn (Gangardt et al. 2024, MNRAS 530, 3689) for the Sirko & Goodman (2003) disk tables, and astropy, speclite, numpy, scipy, jax and matplotlib. See the credits page of the documentation for all references.

## Origin of the term

The term "dark flare" was first used by Darc et al. (2025) for an EM counterpart of a BBH merger in an AGN disk. It distinguishes these events from ordinary AGN flares and emphasises their origin. Among physicists "dark" means invisible or unknown: BBH mergers are expected to be dark, and the term reflects both their connection to BBH mergers and the still-unconfirmed, yet theoretically motivated, possibility of an EM counterpart powered by novel physical processes.

Dark flares are INCREDIBLY hard to catch. Current models (Rodríguez-Ramírez et al. 2025; Chen & Dai 2024; Tagawa et al. 2024) predict delays from about 1 day to about > 450 days after the merger, so continuous monitoring is essential. In order for the kicked remnant to trigger a jet, It probably needs a strongly magnetised disk, and the magnetisation of AGN disks is poorly constrained: a low ionisation fraction in the outer disk could decouple the gas from the magnetic field, suppress the magnetorotational instability and prevent the jet (Chen & Dai 2024). Detectable dark flares therefore need favourable conditions, and the rate of dark flares may be much smaller than the BBH merger rate in AGN disks.

Counterparts may also appear in gamma rays (Zhang et al. 2026), X-rays (Kimura et al. 2021; Chen & Dai 2024) and radio (Yi & Cheng 2019); the radio emission may resemble fast radio bursts, on longer time-scales. Infrared and hard X-ray emission should stay relatively unobscured even inside a geometrically thick AGN disk (Zhang et al. 2026), so coordinated multiwavelength observations are a promising way to find these counterparts.
