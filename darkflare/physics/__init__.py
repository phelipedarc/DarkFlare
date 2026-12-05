"""Core physics shared by the models.

Every function takes plain cgs floats (or arrays) and an array backend ``xp``
(NumPy or JAX), so it can be used inside any model kernel and differentiated.
Each docstring names the papers and equations it implements.

* :mod:`.accretion`   Bondi-Hoyle-Lyttleton rates, wind and jet powers
* :mod:`.kicks`       recoil kicks, inspiral and cavity-crossing times
* :mod:`.vertical`    Gaussian vertical disk: column, optical depth, photosphere,
                      breakout height, diffusion time, enclosed mass
* :mod:`.shells`      wind bubbles: Weaver et al. (1977) and the thin-shell
                      forward/reverse-shock model (Ma et al. 2024, eqs. 4-11)
* :mod:`.jets`        jet head and cocoon (Bromberg et al. 2011; Chen & Dai 2024)
* :mod:`.radiation`   shock temperatures, thermal coupling and Comptonization
                      (Nakar & Sari 2010 as used by Chen & Dai 2024)
* :mod:`.cocoons`     disk- and jet-cocoon cooling emission (Chen & Dai 2024)
* :mod:`.lightcurves` diffusion light curves: Arnett (1980) and the
                      breakout-cooling shape of Ma et al. (2024, eq. 19)
"""

from . import accretion, kicks, vertical, shells, jets, radiation, cocoons, lightcurves  # noqa: F401
