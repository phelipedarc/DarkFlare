import astropy.units as u
from astropy.cosmology import WMAP9, z_at_value



from constants import *  ## cgs units
###python packages
import numpy as np



## Observation bands 
nm = 1e-7
Ams  = 1e-8
nu_uvw2 = c / (1928*Ams)
nu_g   = c /  (464 *nm)
nu_r   = c /  (658 *nm)


## Magnitudes limite 
lmg_Vera   = 24.5
lmg_ZTF    = 21.1
lmg_DDOTI   = 20.5
lmg_SPLUS  = 21.3
lmg_DECam  = 23.74



lmi_Vera   = 23.41
lmi_ZTF    = 20.2
lmi_DECam  = 22.84
##===== AGN parameters =============
##==================================
#fixed



#Dm  = 350  * u.Mpc
#Dmd = 1000 * u.Mpc
#DM  = 2840 * u.Mpc

#zm  = z_at_value(WMAP9.luminosity_distance, Dm).value
#zmd = z_at_value(WMAP9.luminosity_distance, Dmd).value
#zM  = z_at_value(WMAP9.luminosity_distance, DM).value

#cpm  = [zm, Dm.value * Mpc]
#cpmd = [zmd, Dmd.value * Mpc]
#cpM  = [zM, DM.value * Mpc]


mJy    = 1e-3*Jy
#rho0   = 1e-10
alpha  = 0.01
cs     = 50  * Km # 50 Km s^-1

##===== remnant outflow parameters =============


gam_g    = 4/3
#f_beta   = 2.    ## from sim
alphaK   = 0.5 ### fraction of the blob kinetic energy



### curve family generation

#vkLCs = {}
labs     = []
nubs     = [ nu_uvw2  , nu_g   , nu_r  ]
colnubs  = [ "purple", "green", "red" ]
labnubs  = [ "UV (193 nm)","g (464 nm)","r (658 nm)"]

nu_uvw2 = c / (1928*Ams)
nu_g    = c / (464 *nm)
nu_r    = c / (658 *nm)
nu_i    = c / (806*nm)
nu_z    = c / (900*nm)


print("FREQUENCIES IN optical g-band, UV:")
print("g-band:%1.3e   UV:%1.3e"%(nu_g, nu_uvw2))
lm = 3500 * Ams
lM = 10500 * Ams

XX   = 0.85
muue = 2/(1+XX)
kk   = sigmaT / muue / mp #mau
bb   = 13.8
xAt_max = 3.9  ##following the light curve this factor after At_max

rnu_th = 0.25



l_int = np.arange( lm, lM, (lM-lm)/1000 )
nu_int = c/ l_int
nuLnu_agn_int = np.zeros(len(nu_int))

lsvks    = [ '-', '-'   ,'--'   ,   ':'  ]

##===================================
colours   = ["black", "orange","red", "cyan", "green", "blue","purple", "darkcyan"]
nu_agn = nu_g

