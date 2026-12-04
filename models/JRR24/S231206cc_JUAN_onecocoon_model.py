import pickle
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
import astropy.units as u
import astropy.cosmology.units as cu
import extinction
from extinction import ccm89, apply
from astropy.cosmology import WMAP9, z_at_value
import speclite.filters
import numpy as np
import os
from astropy.cosmology import Planck18
from constants import * 
import time
import shutil
import time
ref_sed_01 = 'Ho_log-1-0.csv'
ref_sed_13 = 'Ho_log-3-1.csv'
from astropy.table import Table
from astropy.visualization import quantity_support
from astropy.io import ascii
from tqdm import tqdm

def L_Edd(M):    ### Deffintion of Eddigton luminosity
    
    return 1.26e38*(M/Msun)
    
    
def nulnu(M_smbh, dotm, fcor_base=3, nubase = c/(4400*Ams)):
    """ Get nuLnu for an AGN based on Ho (2008)
    Arguments:
        - M_smbh: mass of the supermassive black hole, in units of 1e8 solar masses
     JC - dotm: accretion rate onto the SMBH in units of Edd accretion.
        - luminosity: ratio of \dot{M_smbh} * c^2 to eddington luminosity
        - fcor_base: fraction of the total luminosity in the frequency nubase
    Returns:                                                                                                                                                                                 
        - np.array with log10(nu) and log10(nuLnu)
    """
    
    eta_eff = 0.1  ### efficiency of accretion luminosity
    M_Edd = L_Edd( M_smbh*1e8*Msun ) / ( eta_eff * c**2 ) ### Deffinition of Eddington accretion rate.
    dotM = dotm * M_Edd
    luminosity = dotM * c**2 / L_Edd( M_smbh*1e8*Msun )
    
    Lbol_Ledd = 0.1
    if Lbol_Ledd >= 1e-3 and Lbol_Ledd < 1e-1:
        ref_sed = np.genfromtxt(ref_sed_13, delimiter=',')
    elif Lbol_Ledd >= 1e-1 and Lbol_Ledd <= 1:
        ref_sed = np.genfromtxt(ref_sed_01, delimiter=',')
    else:
        raise ValueError('Luminosity beyond the accepted range [1e-3,1]')
    
    
    lum_ref = ref_sed[np.abs(ref_sed[:,0] - np.log10(nubase)).argmin()]
    #lum_base = np.log10(10**44 * M_smbh * 0.1*mdot*c**2 * (fcor_base/10) ** (-1))
    #lum_base = np.log10(10**44 * M_smbh * (mdot/eta_eff) * (fcor_base/10) ** (-1))
    lum_base = np.log10(10**44 * M_smbh * luminosity * (fcor_base/10) ** (-1))
    factor = lum_base/lum_ref[1]
    nulnu_final = ref_sed[:,1]*factor
    return np.vstack([ref_sed[:,0], nulnu_final]).T





def nuLnu_AGN_emp(nu, MS, dotmS):
    
    
    M8 = MS  / (1e8*Msun)
    sed = nulnu(M8, dotmS)

    for i in range(len(sed-1)):
        if( ( 10**(sed[i,0])<nu ) and ( nu<=10**(sed[i+1,0]) ) ):
            eval = np.sqrt( 10**(sed[i,1])*10**(sed[i+1,1]) ) 
            break
    
    return eval






def plotLC(curves,imname):

    font = {'family' : 'serif', 'weight' : 'normal', 'size' : 18 }
    plt.rc('font', **font)

    fig, (ax1, ax2) = plt.subplots(2,1, figsize=(18,14))#, sharex = True)

    ls_vk = ['-', '--', ':','-.','-', '--']
    lw_vk = [2.5  , 2.5   , 2.5  , 2.5  ,4., 4. ]



    ### dotm1 curves
    ax1.tick_params( axis='both', labelsize=28)
    ax1.tick_params( which='major', direction = 'in', length=16, width=1.2, colors='k', left=1, right=1, top =1)
    ax1.tick_params( which='minor', direction = 'in', length=10, width=1.2, colors='k',  left=1, labelbottom=False)#, right=1)

## for Ms = 5e8
#    xmin = 8
#    xmax = 80
#    ymin = 44
#    ymax = 45
    

# for Ms = 5e8
    xmin = 20
    xmax = 200
    ymin = 44.4
    ymax = 45.4



    ax1.set_xlim(xmin,xmax)
    ax1.set_ylim(ymin, ymax)
    #ax1.set_xlabel(r"$\Delta t_\mathrm{pGW}$ [day]", fontsize=28)
    ax1.set_ylabel(r"log$_{10}$  $\nu L_\nu$ [erg $^{-1}$ s$^{-1}$]", fontsize=28)
    #ax1.set_yscale("log")
    ax1.tick_params( which='major', direction = 'in', left=1, right=1, top =1)
    

    for j in range(len(vks)):
        x_g = curves[0][j]["green"][:,0]  
        y_g = np.log10(  curves[0][j]["green"][:,1]  )
        x_z = curves[0][j]["z"][:,0]  
        y_z = np.log10(  curves[0][j]["z"][:,1]  )
        
        
        ax1.plot(x_g, y_g, color = 'green', ls=ls_vk[j], lw = lw_vk[j])
        #ax1.plot(curves[0][j]["red"][:,0], curves[i]["red"][:,1], color = 'red',ls=ls_vk[j], lw = lw_vk[j])
        ax1.plot(x_z, y_z, color = 'grey', ls=ls_vk[j], lw = lw_vk[j])
        ax1.plot(x_g, small*y_g, color = 'black', ls=ls_vk[j], lw = lw_vk[j], label = "%d"%(vks[j]/Km))

    
    ax1.text(xmin + 0.025*(xmax-xmin), ymin + 0.85*(ymax-ymin),"$\dot{M}_\mathrm{agn}$ / $\dot{M}_\mathrm{Edd}$ = %.2f "%(dotms[0]), fontsize = 32, bbox={'facecolor': 'white', 'alpha': 0.5, 'pad': 10})

    ax1.legend(loc = "upper right", fontsize=26., title = r'$v_\mathrm{k}$ [Km s$^{-1}$]', title_fontsize =28, ncol = 3)
    
    

    ### dotm2 curves
    ax2.tick_params( axis='both', labelsize=28)
    ax2.tick_params( which='major', direction = 'in', length=16, width=1.2, colors='k', left=1, right=1, top =1)
    ax2.tick_params( which='minor', direction = 'in', length=10, width=1.2, colors='k',  left=1, labelbottom=False)#, right=1)

##for Ms = 5e8
    #xmin = 8
    #xmax = 80
    #ymin = 44.7
    #ymax = 45.7

#for Ms = 1e9
    xmin = 20
    xmax = 200
    ymin = 45
    ymax = 46
 
 
    ax2.set_xlim(xmin,xmax)
    ax2.set_ylim(ymin, ymax)
    ax2.set_xlabel(r"$\Delta t_\mathrm{pGW}$ [day]", fontsize=28)
    ax2.set_ylabel(r"log$_{10}$  $\nu L_\nu$ [erg $^{-1}$ s$^{-1}$]", fontsize=28)
    #ax1.set_yscale("log")
    ax2.tick_params( which='major', direction = 'in', left=1, right=1, top =1)
    

    for j in range(len(vks)):
        x_g = curves[1][j]["green"][:,0]  
        y_g = np.log10(  curves[1][j]["green"][:,1]  )
        x_z = curves[1][j]["z"][:,0]  
        y_z = np.log10(  curves[1][j]["z"][:,1]  )
        
        
        ax2.plot(x_g, y_g, color = 'green', ls=ls_vk[j], lw = lw_vk[j])
        #ax1.plot(curves[0][j]["red"][:,0], curves[i]["red"][:,1], color = 'red',ls=ls_vk[j], lw = lw_vk[j])
        ax2.plot(x_z, y_z, color = 'grey', ls=ls_vk[j], lw = lw_vk[j])
        ax2.plot(x_g, small*y_g, color = 'black', ls=ls_vk[j], lw = lw_vk[j], label = "%d"%(vks[j]/Km))

    
    ax2.text(xmin + 0.025*(xmax-xmin), ymin + 0.85*(ymax-ymin),"$\dot{M}_\mathrm{agn}$ / $\dot{M}_\mathrm{Edd}$ = %.2f "%(dotms[1]), fontsize = 32, bbox={'facecolor': 'white', 'alpha': 0.5, 'pad': 10})

    #ax2.legend(loc = "upper right", fontsize=24., title = r'$v_\mathrm{k}$ [Km s$^{-1}$]', title_fontsize =24, ncol = 3)
    
    
    
    qq = M_SMBH/Msun
    pp = int(np.log10(qq))
    bb = qq/10**pp
    plt.suptitle("$M_\mathrm{smbh}$ / $M_\odot = %d \mathrm{x} 10^{%d}$"%(bb,pp), fontsize = 34)
    plt.tight_layout()
    plt.savefig(imname)
    plt.close(fig)
    print("Plot figure saved in: ",imname)







def plotFnuLC(curves,imname):

    font = {'family' : 'serif', 'weight' : 'normal', 'size' : 18 }
    plt.rc('font', **font)

    fig, (ax1, ax2) = plt.subplots(2,1, figsize=(18,14))#, sharex = True)

    ls_vk = ['-', '--', ':','-.','-', '--']
    lw_vk = [2.5  , 2.5   , 2.5  , 2.5  ,4., 4. ]



    ### dotm1 curves
    ax1.tick_params( axis='both', labelsize=28)
    ax1.tick_params( which='major', direction = 'in', length=16, width=1.2, colors='k', left=1, right=1, top =1)
    ax1.tick_params( which='minor', direction = 'in', length=10, width=1.2, colors='k',  left=1, labelbottom=False)#, right=1)

# for Ms = 5e8
    xmin = 8
    xmax = 80
    ymin = -1.8
    ymax = -1.
    

# for Ms = 1e9
#    xmin = 20
#    xmax = 200
#    ymin = -1.5
#    ymax = -0.7



    ax1.set_xlim(xmin,xmax)
    ax1.set_ylim(ymin, ymax)
    #ax1.set_xlabel(r"$\Delta t_\mathrm{pGW}$ [day]", fontsize=28)
    ax1.set_ylabel(r"log$_{10}$  $F_\nu$ [mJy]", fontsize=28)
    #ax1.set_yscale("log")
    ax1.tick_params( which='major', direction = 'in', left=1, right=1, top =1)
    

    for j in range(len(vks)):
        x_g = curves[0][j]["green"][:,0]  
        y_g = np.log10(  curves[0][j]["green"][:,2]  )
        x_z = curves[0][j]["z"][:,0]  
        y_z = np.log10(  curves[0][j]["z"][:,2]  )
        
        
        ax1.plot(x_g, y_g, color = 'green', ls=ls_vk[j], lw = lw_vk[j])
        #ax1.plot(curves[0][j]["red"][:,0], curves[i]["red"][:,1], color = 'red',ls=ls_vk[j], lw = lw_vk[j])
        ax1.plot(x_z, y_z, color = 'grey', ls=ls_vk[j], lw = lw_vk[j])
        ax1.plot(x_g, small*y_g, color = 'black', ls=ls_vk[j], lw = lw_vk[j], label = "%d"%(vks[j]/Km))

    
    ax1.text(xmin + 0.025*(xmax-xmin), ymin + 0.85*(ymax-ymin),"$\dot{M}_\mathrm{agn}$ / $\dot{M}_\mathrm{Edd}$ = %.2f "%(dotms[0]), fontsize = 32, bbox={'facecolor': 'white', 'alpha': 0.5, 'pad': 10})

    ax1.legend(loc = "upper right", fontsize=26., title = r'$v_\mathrm{k}$ [Km s$^{-1}$]', title_fontsize =28, ncol = 3)
    
    

    ### dotm2 curves
    ax2.tick_params( axis='both', labelsize=28)
    ax2.tick_params( which='major', direction = 'in', length=16, width=1.2, colors='k', left=1, right=1, top =1)
    ax2.tick_params( which='minor', direction = 'in', length=10, width=1.2, colors='k',  left=1, labelbottom=False)#, right=1)

#for Ms = 5e8
    xmin = 8
    xmax = 80
    ymin = -1.
    ymax = -.2

##for Ms = 1e9
#    xmin = 20
#    xmax = 200
#    ymin = -0.8
#    ymax = 0
 
 
    ax2.set_xlim(xmin,xmax)
    ax2.set_ylim(ymin, ymax)
    ax2.set_xlabel(r"$\Delta t_\mathrm{pGW}$ [day]", fontsize=28)
    ax2.set_ylabel(r"log$_{10}$  $F_\nu$ [mJy]", fontsize=28)
    #ax1.set_yscale("log")
    ax2.tick_params( which='major', direction = 'in', left=1, right=1, top =1)
    

    for j in range(len(vks)):
        x_g = curves[1][j]["green"][:,0]  
        y_g = np.log10(  curves[1][j]["green"][:,2]  )
        x_z = curves[1][j]["z"][:,0]  
        y_z = np.log10(  curves[1][j]["z"][:,2]  )
        
        
        ax2.plot(x_g, y_g, color = 'green', ls=ls_vk[j], lw = lw_vk[j])
        #ax1.plot(curves[0][j]["red"][:,0], curves[i]["red"][:,1], color = 'red',ls=ls_vk[j], lw = lw_vk[j])
        ax2.plot(x_z, y_z, color = 'grey', ls=ls_vk[j], lw = lw_vk[j])
        ax2.plot(x_g, small*y_g, color = 'black', ls=ls_vk[j], lw = lw_vk[j], label = "%d"%(vks[j]/Km))

    
    ax2.text(xmin + 0.025*(xmax-xmin), ymin + 0.85*(ymax-ymin),"$\dot{M}_\mathrm{agn}$ / $\dot{M}_\mathrm{Edd}$ = %.2f "%(dotms[1]), fontsize = 32, bbox={'facecolor': 'white', 'alpha': 0.5, 'pad': 10})

    #ax2.legend(loc = "upper right", fontsize=24., title = r'$v_\mathrm{k}$ [Km s$^{-1}$]', title_fontsize =24, ncol = 3)
    
    
    
    qq = M_SMBH/Msun
    pp = int(np.log10(qq))
    bb = qq/10**pp
    plt.suptitle("$M_\mathrm{smbh}$ / $M_\odot = %d \mathrm{x} 10^{%d}$"%(bb,pp), fontsize = 34)
    plt.tight_layout()
    plt.savefig(imname)
    plt.close(fig)
    print("Plot figure saved in: ",imname)








def plotLCsFlux(curves,imname):
    nm = 1e-7
    
    gb = c / (464*nm)
    rb = c / (658*nm)
    ib = c / (806*nm)
    zb = c / (900*nm)


    font = {'family' : 'serif', 'weight' : 'normal', 'size' : 18 }
    plt.rc('font', **font)

    fig, (ax2) = plt.subplots(2,1, figsize=(18,10))



    ax2.tick_params( axis='both', labelsize=24)
    ax2.tick_params( which='major', direction = 'in', length=16, width=1.2, colors='k', left=1, right=1, top =1)
    ax2.tick_params( which='minor', direction = 'in', length=10, width=1.2, colors='k',  left=1, labelbottom=False)#, right=1)

    
    ax2.set_xlim(0, 500)
    ax2.set_ylim(1e-3, 12e-3)
    ax2.set_xlabel(r"$t_\mathrm{obs}$ [d]", fontsize=28)
    ax2.set_ylabel(r"$S_\nu$ [mJy]", fontsize=28)
    #ax2.set_yscale("log")
    #ax1.set_xscale("log")
    #ax.set_title(imname)
    
    
    ax2.tick_params( which='major', direction = 'in', left=1, right=1, top =1)
    
    for i,vk in enumerate(vks):
        for j in range(len(nubs)):
            ax2.plot(curves["%d"%vk][j][0], curves["%d"%vk][j][1]/(4*np.pi*DL**2)/nubs[j]/mJy, color = colnubs[j], ls = lsvks[0], lw = 2.0, label = labnubs[j])

#    vk = vks[-1]
#    for j in range(len(nubs)):
#        ax1.plot(curves["%d"%vk][j][0], 1e-4*curves["%d"%vk][j][1]/mJy, color = colnubs[j], ls = lsvks[0], lw = 2.0, label = labnubs[j])

    ax2.axvline(x=0,ls = '--', color = "k")
    ax2.legend(loc = "upper left", fontsize=22)


    
    plt.suptitle("$v_\mathrm{k} =$ %d, %d, %d  [Km s$^{-1}$]"%(vks[0]/Km, vks[1]/Km, vks[2]/Km))
    plt.tight_layout()
    plt.savefig(imname)
    plt.close(fig)
    print("Plot figure saved in: ",imname)









def Grise(t,t0, tau0):
    
    return np.exp( -0.5 * (t-t0)**2 / tau0**2 )


def sin2rise(t,t0):
    
    return np.sin(np.pi/2*t/t0)**2 

def Edec(t,t0, taue):
    
    return np.exp( - (t-t0)/ taue )




def tram(MBBH, kv):
    
    return G * MBBH / vk**3



def tdec(fa, H_a, M_SMBH, vk, th_deg):

    return fa * H_a * G*M_SMBH / c**2 /vk / np.sin(th_deg*np.pi/180)



def LBHL(cs,vk,MBBH,rho):
    
    eta = 0.1  # radiation efficiency
    return eta * 4*np.pi*rho* (G*MBBH)**2 / (vk**2+cs**2)**(3/2) * c**2



def dotM_HL(M,cs,vk,rho0):
    
    return 4 * np.pi * rho0 * (G*M)**2 / (cs**2 + vk**2)**(3/2)


def L_Edd(M):

    return 1.25e38 * (M/Msun)


def fwatari(x):
    
    D = 2.18    
    return 0.5 * ( (D*x)**2 + 2 - D*x*( (D*x)**2 + 4 )**(1/2) )


def Teff(r,m,dotm):
    '''
    Transition formula derived by Watari (2006), ApJ 648,523
    r = R/Rg, Rg = 2GM/c^2
    m = M / Msun
    dotm  = dotM / ( L_Edd/c**2 )
    '''

    x = r/dotm
    
    return 2.52e7 * (m/10)**(-1/4) * r**(-1/2) * fwatari(x)**(1/8)



def Bbb(nu, T):

#    if(nu< ( 200*kB*T/h ) ):
#        return 2*h*nu**3/c**2 * ( np.exp(h*nu/kB/T) - 1 )**(-1)
#    else:
#        return small
    return 2*h*nu**3/c**2 * ( np.exp(h*nu/kB/T) - 1 )**(-1)


def Lnu_watari(nu,m,dotm,rin,rout):
    
    M = m*Msun
    Rg = 2*G*M / c**2
    
    
    lr = np.arange(np.log10(rin), np.log10(rout),0.001)
    r  = 10**lr
    R = Rg * r  
    dR = np.diff(R)
    
    val = 0
    for i in range( len(dR) ):
        T = Teff(R[i]/Rg,m,dotm)
        val = val + dR[i]*2*np.pi*R[i] * Bbb(nu, T) 
    
    return 2 * val



def nuLnu_SBB(nu,zr,T,R):
    '''
    the 1/2 factor (enf of retorn expersion) estimated radiation produced 
    by the surface subtended by a 45 deg, opening angle.
    '''
    
    nup = (1+zr) * nu
    return     4*np.pi * R**2 * np.pi * nup * Bbb(nup, T) * (0.25)



def t_weaver(R,rho0,Lw):

    return ( (R/0.88)**5 * rho0 / Lw )**(1/3)

def v_weaver(t,rho0,Lw):

    return 0.88 * (3/5) * (Lw / rho0)**(1/5) * t**(-2/5)


def taue(z,H,rho0,kappa_Th):

    return kappa_Th * rho0 * np.sqrt(np.pi/2) * H * ( 1 - special.erf( z/(np.sqrt(2)*H) ) )


def rhod(z,rho0,H):

    return rho0 * np.exp( -(1/2)*(z/H)**2 )
    
    
def taueInt(z,H,rho0,kappa_Th):

    zp  = np.arange(z,10*H,0.001*H)
    dzp = np.diff(zp)
    
    val = 0.
    for i in range(len(dzp)):
        val =   val + dzp[i]*np.exp( -0.5*(zp[i]/H)**2 ) 

    return kappa_Th * rho0 * val

def root_tau(tau_val,H,rho0,kappa_Th):
    """
    This function returns the value of z that gives tau_val
    """
    z = np.arange(0.0,20.0*H,0.005*H)
    for i in range(len(z-1)):
        f   = taue(z[i],H,rho0,kappa_Th) - tau_val
        fup = taue(z[i+1],H,rho0,kappa_Th) - tau_val
        if(f*fup<0.):
            root = 0.5*(z[i]+z[i+1]) 
            #root = z[i] 
            break
        
    return root
        
      
def nuLnu_FS(nu, taue_Th, H,rho0,kappa_Th,thout):
    '''
    Input
    nu      : arrange of radiation frequencies (vector)
    taue_Th : optical depth due to Thompson electron scattering
    H       : vertical scale of a gaussian  stratified disc
    rho0    : mid plane disc density.
    kappa_Th: opacity for electro scattering  = 0.2*(1+X) g^-1 cm^2 
    thout   : outflow opening angle

    Output
    nuLnu  : Differential luminosity erg s^-1 Hz^-1 (vector)
    zt     : height above the mid-plane 
    rhot   : disc gas density 
    Tpst  : post-shock gas temperature
    Rt     : spherical radius of the expansive outflow
    tt     : outflow evolution time 
    '''
    
    zt    = root_tau(taue_Th,H,rho0,kappa_Th)
    tt    = zt / vw
    rhot  = rhod(zt,rho0,H)
    Tpst  = ( 9*rhot*vw**2/(4*arad) )**(1/4)
    tt_ob = tt * (1+zr) 

    
    #nuLnu = np.zeros(len(nu))
    #for i in range( len(nu) ):
    #    nuLnu[i] = nuLnu_SBB(nu[i],zr,Tpst,zt) 
    nuLnu = np.exp( -taue_Th ) * nuLnu_SBB(nu,zr,Tpst,zt) + small
    
    
    return nuLnu, rhot, Tpst, zt, tt_ob


def find_sidx(nu0, nu):
    '''
    nu: array of nus values
    nu0: and specific nu value (scalar) within the array nu
    
    returns the index i for the immediate nu[i] smaller value
    '''
    
    idx = 0
    for i in range(len(nu)-1):
        if( (nu[i]<nu0) and (nu[i+1]>=nu0) ):
            idx = i
            break
    return idx



def H_SS(M,dotM,alpha,R,Rin):

    dotM16 = dotM / 1e16
    m1     = M/Msun
    R10    = R/1e10
    f      = ( 1 - (Rin/R)**(1/2) )**(1/4)
    return  1.7e8 * alpha**(-1/10) * dotM16**(3/20) * m1**(-3/8) * R10**(9/8) * f**(3/5)


def rho_SS(M,dotM,alpha,R, Rin):
    dotM16 = dotM / 1e16
    m1     = M/Msun
    R10    = R/1e10
    f      = ( 1 - (Rin/R)**(1/2) )**(1/4)
 
    return 3.1e-8 * alpha**(-7/10) * dotM16**(11/20) * m1**(5/8) * R10**(-15/8) * f**(11/5)


def TsSS(R, Rin, M, dotM):
    
    f = 1-(Rin/R)**(1/2)
    return  ( 3*G*M*dotM /(8*np.pi*R**3*sigmaSB) * f )**(1/4)


def nuLnu_bbdisc(nu, M, dotM, Rin, Rout):
    
    Rg   = G*M/c**2
    rin  = Rin / Rg
    rout = Rout/Rg
    lr   = np.arange(np.log10(rin), np.log10(rout),0.01)
    r    = 10**lr
    R    = r * Rg
    dR   = np.diff(R)
    
    ss   = 0.
    for i in range(len(dR)):
        ss = ss + dR[i] * 2*np.pi*R[i] * Bbb(nu, TsSS(R[i], Rin, M, dotM) )

    return nu * 2 * np.pi * ss


def zHfunc(Lj, rho0, th_0, t):
    A = 0.7
    B = A * (Lj / (rho0*th_0**4*c**5) )**(2/5) 
    z_c = (5/3)*B**(1/2)*t**(3/5) - 5*B*t**(1/5) + 5*B**(5/4)*np.arctan(t**(1/5)/B**(1/4))
    
    return z_c * c



def rcfunc(Lj, rho0, th_0, t):
    A = 0.7
    B = A * (Lj / (rho0*th_0**4*c**5) )**(2/5) 
    r = c*th_0/2*B**(1/2)* (5/3) * t**(3/5)
    
    return r




    
def Pcfunc(Lj, rho0, th_0, t):
    A = 0.7
    B = A * (Lj / (rho0*th_0**4*c**5) )**(2/5) 

    P = rho0 *c**2 * th_0**2 / 4 * B * t**(-4/5) 
    
    return P


def tau_mean(R,rho,T, tbf):
    X   = 0.85
    Z   = 0.02
    Ka = 3.7e22 *(1+X) * (1 + Z*(1180/tbf -1) )
    kappa_a = Ka * rho * T**(-7/2)
    
    mue = 2/(1+X)
    kappa_T  = sigmaT / mau/ mue
    

    return np.sqrt(kappa_a * kappa_T) *rho * R







#def SphCloudSpec(R_0, v_0, rho_0, T_0, t):
    
    #R   = R_0 + v_0*t
    #xi  = R/R_0
    #rho = rho_0 * xi**(-3)
    #T   = T_0   * xi**(-1)
    ##tau = tau_0 * xi**(-7/4)
    #n   = rho/mp
            
    #### frequency range at observer frame
    #nu_pk = kB*T / h /(1+zr)
    #lnu = np.arange(np.log10(1e-3*nu_pk), np.log10(1e2*nu_pk),0.05)
    #nu  = 10**lnu
            
    #nup = nu*(1+zr) ### evaluate at source frame
    #eps_nup = 6.8e-38 * n**2 * T**(-1/2) *np.exp(-h*nup/kB/T)
    #V = 4/3*np.pi*R**3 
    #nuLnu = V * nup * eps_nup 
            
    #return nu, nuLnu 


#def SphCloudSpec(R_0, v_0, rho_0, T_0, t ):
def SphCloudSpec(n,T,R,nup):

    eps_nup = 6.8e-38 * n**2 * T**(-1/2) *np.exp(-h*nup/kB/T)
    V = 4/3*np.pi*R**3 
    nuLnu = V * nup * eps_nup 
            
    return nuLnu 






def calcCloud0(M_BBH, rho0, RHL, vk, th_0, th_k_deg, H):
    
    th_k   = th_k_deg * np.pi / 180 ### jet op. angle radians.
    
    M      = M_BBH
    rho_d  = rho0
        
    ####Derived parameters
    #RHL      = 2*G*M/vk**2
    dotM_HL  = 4*np.pi*rho_d * (G*M)**2 / vk**3
    tHL      = RHL / vk
    dotM_acc = 0.1 * dotM_HL      ### factor 0.1 from simulation
    Lj       = dotM_acc * c**2    ### jet power with 100 % efficiency.
        #H        = f_beta * RHL         ### disc height
        
    #print("th_0 = %.3f"%th_0, " tHL[d] = %.3f"%(tHL/day), " Lj = %1.3e"%Lj)
    ## Calc horizontal-jet dimensions following the jet model in Bromberg 2011, til L << 1 case.
        
    A = 0.7  ### corresponding to uniform background density
    B = A * ( Lj / (rho_d * th_0**4 * c**5) )**(2/5)
        
    At_jin0 = ( 2*H / ( c*th_0 * B**(1/2) ) )**(5/3) ## Zero order solution assuning c*beta_c >> vk
    At = np.arange( 0., 1.2, 0.0005 )
    At = At * At_jin0
    
    z0 = zz0*H
    At_ent = (z0 - H) / ( vk * np.cos(th_k) )
    
    
    
    #FAt = H - vk*At - c*th_0/2*B**(1/2)* (5/3) * At**(3/5) ### FAt = 0 determines At_jin
    #FAt = H - z0 - f_beta*RHL - vk*At - rcfunc(Lj, rho_d, th_0, At) ### FAt = 0 determines At_jin
    h1 = rcfunc(Lj, rho_d, th_0, At) / np.cos(th_k)
    h2 = np.sin(th_k) * ( zHfunc(Lj, rho_d, th_0, At) - np.tan(th_k)*rcfunc(Lj, rho_d, th_0, At) )
    h3 = np.cos(th_k) * vk * At
    h4 = np.cos(th_k) * f_beta * RHL 
    h_sum_func = h1 + h2 + h3 + h4
    ####FAt = H - z0 - f_beta*RHL - vk*At - rcfunc(Lj, rho_d, th_0, At) ### FAt = 0 determines At_jin
    ####FAt = H - z0 - h_sum_func ### FAt = 0 determines At_jin
    FAt = 2*H - h_sum_func ### FAt = 0 determines At_jin


    
    for i in range(len(FAt)-1):
        if( (FAt[i]*FAt[i+1]) < 0. ):
            At_jin = 0.5* ( At[i] + At[i+1] )
            break
                        
    zH    = zHfunc(Lj, rho_d, th_0, At_jin)
    rc    = rcfunc(Lj, rho_d, th_0, At_jin) 
    Pc    = Pcfunc(Lj, rho_d, th_0, At_jin)
    rj    = th_0 / (2*np.pi) * np.sqrt(Lj /c/ Pc)
    Vc    =  np.pi  * rc**2 * zH
    Vj    =  np.pi  * rj**2 * zH
    Vsh   = Vc - Vj
        
    #f_A   = 1 + 0.5*( 1/np.cos(th_k)**2 + np.tan(th_k)*( zH/rc - np.tan(th_k) ) - 1 )    
    f_A   = 1.
    M_shj =  rho_d * Vc 
    M_0   =  M_shj * f_A
    At_bh = 2*H/(vk*np.cos(th_k)) - f_beta* RHL/vk
    E_ej  =  Lj * At_bh
    V_0   =  Vc * f_A
    R_0   = ( 3/4/np.pi * V_0 )**(1/3)
    
    At_0  = At_ent + f_beta*tHL + At_jin 

    return At_0, E_ej, M_0, R_0


def Ld_A96(t,R_0,M_0,T_0,v_0):
    
    XX   = 0.85
    muue = 2/(1+XX)
    kk = sigmaT / muue / mp#mau

    bb = 13.8
    L_0one = 4* np.pi * bb * arad* c /3 * T_0**4 * R_0**4 / (kk * M_0)

    tmax = (M_0*kk / (bb*c*v_0) )**(0.5)
    t_h = R_0 / v_0
    t_0 = kk * M_0 / (bb * c * R_0)
    t_d = np.sqrt(2.*t_0*t_h)
    
    
    DecFac = np.exp( -( (t-tmax)**2 / t_d**2 + (2*R_0 /v_0)*(t-tmax) / t_d**2 ) ) 

    L_one = L_0one * DecFac
    
    return L_one




def SphCloudDiff(Teff,R,nup,DL):
    
    bb =  Bbb(nup,Teff)
    nuFnu = nup * np.pi * (R/DL)**2 * bb
    nuLnu = 4*np.pi * DL**2 * nuFnu 
            
    return nuLnu 






def plotMagLC(imname):

    font = {'family' : 'serif', 'weight' : 'normal', 'size' : 18 }
    plt.rc('font', **font)

    fig, (ax1) = plt.subplots(1,1, figsize=(24,16))#, sharex = True)

    #ls_vk = ['-', '--', ':','-.','-', '--']
    #lw_vk = [2.5  , 2.5   , 2.5  , 2.5  ,4., 4. ]


    ### dotm1 curves
    ax1.tick_params( axis='both', labelsize=44)
    ax1.tick_params( which='major', direction = 'in', length=16, width=1.2, colors='k', left=1, right=1, top =1)
    ax1.tick_params( which='minor', direction = 'in', length=10, width=1.2, colors='k',  left=1, labelbottom=False)#, right=1)

    ls_vk = ['-','--','-.', ':']

    ymin = 22.5
    ymax = 17.00

    xmin = 0
    xmax = 100



    ax1.set_xlim(xmin,xmax)
    ax1.set_ylim(ymin, ymax)
    ax1.set_xlabel(r"$\Delta t_\mathrm{pGW}$ [day]", fontsize=42)
    #ax1.set_ylabel(r"$m_\mathrm{AB}$ SDSS2010  g,i,V", fontsize=28)
    ax1.set_ylabel(r"$m_\mathrm{AB}$ SDSS  g,i,V", fontsize=42)
    #ax1.set_yscale("log")
    ax1.tick_params( which='major', direction = 'in', left=1, right=1, top =1)
    
    
    #z0
    ax1.plot(tss_z0_fa0_v0, mag_z0_fa0_v0_V, color='k', ls = ls_vk[0], lw=3.5)
    ax1.plot(tss_z0_fa0_v1, mag_z0_fa0_v1_V, color='k', ls = ls_vk[1], lw=3.5)
    ax1.plot(tss_z0_fa0_v2, mag_z0_fa0_v2_V, color='k', ls = ls_vk[2], lw=3.5)
    ax1.plot(tss_z0_fa0_v3, mag_z0_fa0_v3_V, color='k', ls = ls_vk[3], lw=3.5)
                                                    
    ax1.plot(tss_z0_fa1_v0, mag_z0_fa1_v0_V, color='k', ls = ls_vk[0], lw=3.5)
    ax1.plot(tss_z0_fa1_v1, mag_z0_fa1_v1_V, color='k', ls = ls_vk[1], lw=3.5)
    ax1.plot(tss_z0_fa1_v2, mag_z0_fa1_v2_V, color='k', ls = ls_vk[2], lw=3.5)
    ax1.plot(tss_z0_fa1_v3, mag_z0_fa1_v3_V, color='k', ls = ls_vk[3], lw=3.5)

    
    for i in range(len(vks)):
        ax1.plot(tss_z0_fa0_v3, small*tss_z0_fa0_v3, color = 'black', lw = 3.5,ls=ls_vk[i], label = "%d"%(vks[i]/Km))

    #z1
    ax1.plot(tss_z1_fa0_v0, mag_z1_fa0_v0_V, color='k', ls = ls_vk[0], lw=3.5)
    ax1.plot(tss_z1_fa0_v1, mag_z1_fa0_v1_V, color='k', ls = ls_vk[1], lw=3.5)
    ax1.plot(tss_z1_fa0_v2, mag_z1_fa0_v2_V, color='k', ls = ls_vk[2], lw=3.5)
    ax1.plot(tss_z1_fa0_v3, mag_z1_fa0_v3_V, color='k', ls = ls_vk[3], lw=3.5)
    
    ax1.plot(tss_z1_fa1_v0, mag_z1_fa1_v0_V, color='k', ls = ls_vk[0], lw=3.5)
    ax1.plot(tss_z1_fa1_v1, mag_z1_fa1_v1_V, color='k', ls = ls_vk[1], lw=3.5)
    ax1.plot(tss_z1_fa1_v2, mag_z1_fa1_v2_V, color='k', ls = ls_vk[2], lw=3.5)
    ax1.plot(tss_z1_fa1_v3, mag_z1_fa1_v3_V, color='k', ls = ls_vk[3], lw=3.5)


    #z2
    ax1.plot(tss_z2_fa0_v0, mag_z2_fa0_v0_V, color='k', ls = ls_vk[0], lw=3.5)
    ax1.plot(tss_z2_fa0_v1, mag_z2_fa0_v1_V, color='k', ls = ls_vk[1], lw=3.5)
    ax1.plot(tss_z2_fa0_v2, mag_z2_fa0_v2_V, color='k', ls = ls_vk[2], lw=3.5)
    ax1.plot(tss_z2_fa0_v3, mag_z2_fa0_v3_V, color='k', ls = ls_vk[3], lw=3.5)
    
    ax1.plot(tss_z2_fa1_v0, mag_z2_fa1_v0_V, color='k', ls = ls_vk[0], lw=3.5)
    ax1.plot(tss_z2_fa1_v1, mag_z2_fa1_v1_V, color='k', ls = ls_vk[1], lw=3.5)
    ax1.plot(tss_z2_fa1_v2, mag_z2_fa1_v2_V, color='k', ls = ls_vk[2], lw=3.5)
    ax1.plot(tss_z2_fa1_v3, mag_z2_fa1_v3_V, color='k', ls = ls_vk[3], lw=3.5)


    
    qq = M_SMBH/Msun
    pp = int(np.log10(qq))
    bb = qq/10**pp
    
    qqq = M_BBH/Msun
    ppp = int(np.log10(qqq))
    bbb = qqq/10**ppp


    ax1.text(xmin + 0.02*(xmax-xmin), ymin + 0.9*(ymax-ymin),r'$M_\mathrm{BH}$ = %d M$_\odot$'%(qqq), fontsize = 50, bbox={'facecolor': 'white', 'alpha': 0.5, 'pad': 10})

    ax1.legend(loc = "upper right", fontsize=40., title = r'$v_\mathrm{k}$ [Km s$^{-1}$]', framealpha=1, title_fontsize =40, ncol = 1)

    
    plt.tight_layout()
    plt.savefig(imname)
    plt.close(fig)
    print("Plot figure saved in: ",imname)




def plotMagLCcomp(imname):

    font = {'family' : 'serif', 'weight' : 'normal', 'size' : 18 }
    plt.rc('font', **font)

    #fig, (ax1) = plt.subplots(1,1, figsize=(24,16))#, sharex = True)


    fig, axs = plt.subplots(len(M_BBHs),len(M_SMBHs), figsize=(40,25))

    ymin = 23.
    ymax = 18.0
    xmin = 0    
    xmax = 200    
    ls_vk = ['-','--','-.', ':','-']
    ls_colours = ['k', 'k', 'k',]
    ls_lws = [2.5,2.5,2.5,2.5,4.]

    
    
    for m in range(len(M_SMBHs)):
        if(m==0):
            ymin = 25.
            ymax = 20.
            xmin = 0    
            xmax = 34
                    
        else:
            ymin = 22.5
            ymax = 17.5
            xmin = 0    
            xmax = 410    

                    
        
        
        for l in range(len(M_BBHs)):
            
            if(l==(len(M_BBHs)-1)):
                axs[l,m].set_xlabel(r"$\Delta t_\mathrm{pGW}$ [day]", fontsize=42)

            if(m==0):
                axs[l,m].set_ylabel(r"$m_\mathrm{AB}\,\,g, i$ band  ", fontsize=42)
                axs[l,m].hlines(lmg_ZTF,28,40,color='cyan',lw=5,ls='-', label = 'ZTF')
                axs[l,m].hlines(lmg_DECam,28,40,color='red',lw=5,ls='-', label = 'DECam')
                axs[l,m].hlines(lmg_Vera,28,40,color='darkcyan',lw=5,ls='-', label = 'V. Rubin\n single exp.')
                axs[l,m].hlines(lmi_Vera,28,40,color='darkcyan',lw=5,ls='--')
                axs[l,m].hlines(lmi_ZTF,28,40,color='cyan',lw=5,ls='--')
                axs[l,m].hlines(lmi_DECam,28,40,color='red',lw=5,ls='--')


            else:
                axs[l,m].hlines(lmg_Vera,340,500,color='darkcyan',lw=5,ls='-')
                axs[l,m].hlines(lmg_ZTF,340,500,color='cyan',lw=5,ls='-')
                axs[l,m].hlines(lmg_DECam,340,500,color='red',lw=5,ls='-')
                axs[l,m].hlines(lmi_Vera,340,500,color='darkcyan',lw=5,ls='--')
                axs[l,m].hlines(lmi_ZTF,340,500,color='cyan',lw=5,ls='--')
                axs[l,m].hlines(lmi_DECam,340,500,color='red',lw=5,ls='--')
                
                

            ### dotm1 curves
            axs[l,m].tick_params( axis='both', labelsize=45)
            axs[l,m].tick_params( which='major', direction = 'in', length=16, width=1.2, colors='k', left=1, right=1, top =1)
            axs[l,m].tick_params( which='minor', direction = 'in', length=10, width=1.2, colors='k',  left=1, labelbottom=False)#, right=1)
        
            axs[l,m].set_xlim(xmin,xmax)
            axs[l,m].set_ylim(ymin, ymax)
            #axs[l,m].set_xlabel(r"$\Delta t_\mathrm{pGW}$ [day]", fontsize=42)
            #axs[l,m].set_ylabel(r"$m_\mathrm{AB}$ SDSS bessel-V", fontsize=42)
            axs[l,m].tick_params( which='major', direction = 'in', left=1, right=1, top =1)
        
        
            for i in range(len(zrs)):
                for j in range(len(fas)):
                    for k in range(len(vks)):
                        axs[l,m].plot(tss["%d %d %d %d %d"%(m,l,i,j,k)], mags_g["%d %d %d %d %d"%(m,l,i,j,k)], color='k', ls = ls_vk[k], lw=ls_lws[k])    
                        axs[l,m].plot(tss["%d %d %d %d %d"%(m,l,i,j,k)], mags_i["%d %d %d %d %d"%(m,l,i,j,k)], color='darkorange', ls = ls_vk[k], lw=ls_lws[k])    
                        
                        
        
    
    for k in range(len(vks)):
        axs[len(M_BBHs)-1,1].plot(tss["%d %d %d %d %d"%(0,0,0,0,k)], small*tss["%d %d %d %d %d"%(0,0,0,0,k)], color = 'black', lw = 4.,ls=ls_vk[k], label= "%d"%(vks[k]/Km))
    axs[len(M_BBHs)-1,1].legend(loc = "upper right", fontsize=34., title = r'$v_\mathrm{k}$ [Km/s]', title_fontsize =38, ncol = 2)


    axs[len(M_BBHs)-1,0].legend(loc = "upper left", fontsize=34., ncol = 1, title = r'lim. magnitude', title_fontsize = 38)
        


    
    ymin = 25.0
    ymax = 20.0
    xmin = 0    
    xmax = 35
    for l in range(len(M_BBHs)):
        qqq = M_BBHs[l]/Msun
        ppp = int(np.log10(qqq))
        bbb = qqq/10**ppp

        axs[l,0].text(xmin + 0.02*(xmax-xmin), ymin + 0.045*(ymax-ymin),r'$M_\mathrm{BH}$ = %d M$_\odot$'%(qqq), fontsize = 38, bbox={'facecolor': 'white', 'alpha': 0.5, 'pad': 10})

    axs[1,0].text(3.6, 21.7,r'$z=$ %.1f'%(zrs[0]), fontsize = 32)
    axs[1,0].text(6.2, 23,r'$z=$ %.1f'%(zrs[1]), fontsize = 32)
    axs[1,0].text(11.2, 24.2,r'$z=$ %.1f'%(zrs[2]), fontsize = 32)

    



    for mm in range(len(M_SMBHs)):

        q = M_SMBHs[mm]/Msun
        p = int(np.log10(q))
        b = q/10**p
    
        axs[0, mm].set_title(r'$M_\mathrm{SMBH} = %d\times 10^{%d}$ M$_\odot$'%(b,p),fontsize = 45)# %1.3f^{%d} M$_\odot$'%(b,p))




    
    plt.tight_layout()
    plt.savefig(imname)
    plt.close(fig)
    print("Plot figure saved in: ",imname)






## Observation bands 
nm = 1e-7
Ams  = 1e-8
nu_uvw2 = c / (1928*Ams)
nu_g   = c /  (464 *nm)
nu_r   = c /  (658 *nm)


## Magnitudes limite 
lmg_Vera   = 24.5
lmg_ZTF    = 21.1
#lmg_DECam  = 25.2
#lmg_DECam  = 23.75
lmg_DECam  = 23.74



lmi_Vera   = 23.41
lmi_ZTF    = 20.2
lmi_DECam  = 22.84



##===== AGN parameters ===============================================

Dm  = (1467-264) * u.Mpc
Dmd = 1467 * u.Mpc
DM  = (1467+264) * u.Mpc

zm  = z_at_value(WMAP9.luminosity_distance, Dm).value
zmd = z_at_value(WMAP9.luminosity_distance, Dmd).value
zM  = z_at_value(WMAP9.luminosity_distance, DM).value

cpm  = [zm, Dm.value * Mpc]
cpmd = [zmd, Dmd.value * Mpc]
cpM  = [zM, DM.value * Mpc]

print('Distance from the GW event', Dmd)
print('Redshift GW', zmd)

#free
mJy    = 1e-3*Jy
#rho0   = 1e-10
alpha  = 0.3
cs     = 50  * Km # 50 Km s^-1
zz0      = 5.  ## z0/H0 dimensionless initial height 

##===== remnant outflow parameters =============


gam_g    = 4/3
f_beta   = 2.    ## from sim
alphaK   = 0.5 ### fraction of the blob kinetic energy
tbf = 1   ### guillotine factor can take values among 100 and 1

#===== Outflow parameters ==========

eta = 0.1

### curve family generation

#vkLCs = {}
vkLCs = {}
labs     = []
nubs     = [ nu_uvw2  , nu_g   , nu_r  ]
colnubs  = [ "purple", "green", "red" ]
labnubs  = [ "UV (193 nm)","g (464 nm)","r (658 nm)"]

nu_uvw2 = c / (1928*Ams)
nu_g    = c / (464 *nm)
nu_r    = c / (658 *nm)
nu_i    = c / (806*nm)
nu_z    = c / (900*nm)

lm = 3500 * Ams
lM = 10500 * Ams

XX   = 0.85
muue = 2/(1+XX)
kk   = sigmaT / muue / mp#mau
bb   = 13.8
xAt_max = 3.9  ##following the light curve this factor after At_max



l_int = np.arange( lm, lM, (lM-lm)/1000 )
nu_int = c/ l_int
nuLnu_agn_int = np.zeros(len(nu_int))

#vks      = [ 300*Km, 250*Km, 200*Km ]
lsvks    = [ '-', '-'   ,'--'   ,   ':'  ]

ltausLC = np.arange( 1,-2.5, -0.05 ) 
tausLC  = 10**ltausLC



##=====tau SED calculation =============
##===================================
ltaus = [0.75, 0.5, 0.25, 0.,-0.25, -0.5, -0.75, -1.0, -1.25]
ltaus = np.array(ltaus)
taus = 10**ltaus
colours   = ["grey", "black", "brown", "red", "orange", "cyan", "green", "blue","purple", "darkcyan"]

leps = np.arange(-2,3,0.1)
eps  = 10**leps * eV
nu = eps/h
nuLnu = np.zeros(len(nu))

#leps_agn = np.arange(-3,2,0.01)
#eps_agn  = 10**leps_agn * eV
nu_agn = nu_g

def CalcFluxes_juanpublished(sense, nu_int, pas,dotm,th_0_deg,th_k_deg):
    
    M_SMBHs  = pas[0]
    M_BBHs  = pas[1]
    zrs    = pas[2]
    fs    = pas[3]
    vks   = pas[4]
    
    
    tcMSMBHs = []
    cMSMBHs  = []
    for M_SMBH in M_SMBHs:
        Rg     = G*M_SMBH/c**2
        Rin    = 6*Rg
        Medd = 1.39e18 * (M_SMBH/Msun)

        tcMBBHs = []
        cMBBHs = []
        for M_BBH in M_BBHs:
            #print("\n M_SMBH = %1.2e  M_BBH/Msun = %1.2e"%(M_SMBH/Msun,M_BBH/Msun))

            tczs = []
            czs = []
            for zr in zrs:


                #zr     = 0.1
                zu = zr * cu.redshift
                DLu = zu.to(u.Mpc, cu.redshift_distance(Planck18, kind="comoving"))
                DL     = DLu.value * Mpc 

                #print("z=%.3f DL=%1.3e Mpc "%(zr,DL/Mpc))

                labs_dotms = []
                cdotms     = []
                tcdotms     = []
                for fa in fs:

                    tcvks = []
                    cvks = []
                    for vk in vks:

                        allLCs      = {}
                        curvesLC_g  = []
                        curvesLC_r  = []
                        curvesLC_z  = []

                        #curvesLC_int  = []
                        ts = []
                        Fs = []

                        #print("\n dotm = %0.2f"%dotm)
                        dotMS = dotm * Medd

                        #nuLnu_agn_int = nuLnu_bbdisc(nu_int*(1+zr), M_SMBH, dotMS, Rin, Rout) 

                        for l in range(len(nu_int)):
                            nuLnu_agn_int[l] = nuLnu_AGN_emp(nu_int[l], M_SMBH, dotm ) 

                        Fnu_agn_int  =  nuLnu_agn_int /nu_int / (4*np.pi*DL**2)

                        RHL = 2*G*M_BBH/vk**2
                        tHL = RHL/vk

                        H    = H_SS(M_SMBH,dotMS,alpha,fa*Rg,Rin=Rin)
                        rho0 = rho_SS(M_SMBH,dotMS,alpha,fa*Rg,Rin)
                        #print("  rho0 = %1.3e"%(rho0), "H/RHL = %.3f"%(H/RHL))

                        curvesSED = []
                        labs_bands= []

                        th_0  = th_0_deg * np.pi / 180 ### jet op. angle radians.

                        ##Descomment the two following lines if want to show the stationary flux since t=0
                        ts.append(0.1)
                        Fs.append(c/l_int**2 * Fnu_agn_int)
                        #format(num, ".2e") 
                        print('H and fbeta*RHL', format(H,'.2e'),format(f_beta*RHL,'.2e') )
                        if( H > (f_beta*RHL) ):
                            # print('H > (f_beta*RHL) ')
                            # print('#'*30)

                            At_0, E_0, M_0, R_0 = calcCloud0(M_BBH, rho0, RHL, vk, th_0, th_k_deg, H)

                            V_0   = 4*np.pi/3 * R_0**3
                            rho_0 = M_0 / V_0
                            EK    = alphaK * E_0 
                            Eth   = (1-alphaK) * E_0 
                            print('Thermal energy:',Eth)
                            v_0   = np.sqrt( 2*EK / M_0 )
                            T_0   = ( Eth / V_0 / arad )**(1/4)
                            tau_0 = tau_mean(R_0,rho_0,T_0, tbf)**(4/7) 

                            #print("T0[K] = %1.3e"%T_0," R0/H = %.3f"%(R_0/H), " M0/Msun = %.3f"%(M_0/Msun) )
                            #print("rho_0/rho_d = %.3f"%(rho_0/rho0)," tau_0 = %.3f"%tau_0 )
                            #print("E0_51 = %.3f"%(E_0/1e51)," v0/c = %.5f"%(v_0/c) )

                            At_max = (M_0*kk / (bb*c*v_0) )**(0.5)

                            t_h = R_0 / v_0
                            t_0 = kk * M_0 / (bb * c * R_0)
                            t_d = np.sqrt(2.*t_0*t_h)


                            #tc = np.arange(1.,xAt_max,0.1)
                            #tc = tc * At_max

                            tf_i = At_max
                            tf_f = At_max + 2.3*t_d
                            Atf  = (tf_f - tf_i)
                            dtf  = (tf_f - tf_i)/20
                            tc    = np.arange(tf_i, tf_f, dtf)

                            ts.append(0.1)
                            Fs.append(c/l_int**2 * Fnu_agn_int)
                            ts.append( (At_0 + 0.5*At_max)*(1+zr)/day ) 
                            Fs.append( c/l_int**2 * Fnu_agn_int )
                            ts.append( (At_0 + 0.99*At_max)*(1+zr)/day ) 
                            Fs.append( c/l_int**2 * Fnu_agn_int )


                            for i in range(len(tc)):
                                tpGW   = At_0 + tc[i]
                                tpGWob = (1+zr)*tpGW                         

                                R   = R_0 + v_0*tc[i]                
                                Ld = Ld_A96(tc[i],R_0,M_0,T_0,v_0)   
                                Teff   = ( Ld / (4 * np.pi * R**2 * sigmaSB) )**(1/4)


                                nuLnu_cloud_int =  nuLnu_agn_int + SphCloudDiff(Teff,R,nu_int*(1+zr),DL)               
                                #nuLnu_cloud_int = nuLnu_agn_int + SphCloudSpec(n,T,R,nu_int*(1+zr) )

                                Fnu_cloud_int = nuLnu_cloud_int / nu_int / (4*np.pi*DL**2)                


                                #curvesLC_int.append( [ tpGWob/day, Fnu_cloud_int ] )
                                ts.append(tpGWob/day)
                                Fs.append(c/l_int**2 *Fnu_cloud_int)




                            #ts.append(( At_0 + xAt_max*At_max + 0.25*At_max )*(1+zr)/day)
                            ts.append(( At_0 + At_max + Atf )*(1+zr)/day )
                            Fs.append(c/(l_int**2) *Fnu_agn_int)

                            #ts.append( (At_0 + xAt_max*At_max + 0.1 + 0.5*At_max)*(1+zr)/day ) 
                            #Fs.append( c/l_int**2 * Fnu_agn_int )


                        ##Descomment the two following lines of want to continue the stationary
                            # ts.append(500)
                            # Fs.append(c/(l_int**2) *Fnu_agn_int)
                            # ts.append(600)
                            # Fs.append(c/(l_int**2) *Fnu_agn_int)
                        ##flux  after the flare
                        # ts.append(1e3)
                        # Fs.append(c/l_int**2 *Fnu_agn_int)

                        else:
                            ts.append(0.1)
                            Fs.append(c/(l_int**2) * Fnu_agn_int) 
                        #                    '''
                        # the production of the emerging cocoon is constrained by the thickness of the disc where the remnant plunges. In
                        # the present analysis, we then define
                        # ℎd > 𝑓𝛽𝑅HL, (4)
                        # as a necessary condition for the production of emerging cocoons.
                        # '''
                            # for i in range(1,1000):
                            #     ts.append(i)
                            #     Fs.append(c/(l_int**2) * Fnu_agn_int)
                        
                        # ts.append(1e3)
                        # Fs.append(c/l_int**2 *Fnu_agn_int)

                        tcvks.append(ts)
                        cvks.append(Fs)

                #    cdotms.append(cvks)
                    #cdotms.append(cvks)
                    tcdotms.append(tcvks)
                    cdotms.append(cvks)

                tczs.append(tcdotms)
                czs.append(cdotms)

            tcMBBHs.append(tczs)
            cMBBHs.append(czs)

        tcMSMBHs.append(tcMBBHs)
        cMSMBHs.append(cMBBHs)
    return tcMSMBHs, cMSMBHs


def FluxtoMag_dustext_juanpublished(l_pas,tcMSMBHs, cMSMBHs):
    '''
    Function from the unpublished paper adpated to the published one
    '''
    M_SMBHs   = l_pas[0]
    M_BBHs   = l_pas[1]
    zrs     = l_pas[2]
    fas     = l_pas[3]
    vks    = l_pas[4]

    
    
    filter_g  = speclite.filters.load_filters('lsst2016-g')
    filter_i  = speclite.filters.load_filters('lsst2016-i')
    filter_r  = speclite.filters.load_filters('lsst2016-r')
    filter_V  = speclite.filters.load_filters('bessell-V')
    wlen = l_int * u.cm


    tss    = {}
    specs  = {} 
    fluxes = {}
    mags_g = {}
    mags_r = {}
    mags_i = {}
    
    for m in range(len(M_SMBHs)):
        for l in range(len(M_BBHs)):
            for i in range(len(zrs)):
                for j in range(len(fas)):
                    for k  in range(len(vks)):
                        tss["%d %d %d %d %d"%(m,l,i,j,k)]    = np.delete(np.array(tcMSMBHs[m][l][i][j][k]), 0)
                        specs["%d %d %d %d %d"%(m,l,i,j,k)]  = np.array(cMSMBHs[m][l][i][j][k])
                        
                        #applying the extinction:####################################################################################
                        #ccm89 - Cardelli, Clayton & Mathis (1989) with A_V = 1 and R_V = 3.1
                        #O'Donnell (1994)- extinction.odonnell94(wave, 1.0, 3.1)
                        #Fitzpatrick (1999)- extinction.fitzpatrick99(wave, 1.0, 3.1)
                        #Fitzpatrick & Massa (2007) function has a fixed RV of 3.1- extinction.fm07(wave, 1.0)
                        #print(tss["%d %d %d %d %d"%(m,l,i,j,k)])

                        #teglon 
                        base_line= np.nan
                        #Darc 
                        base_line = 30.01
                        if len(specs["%d %d %d %d %d"%(m,l,i,j,k)]) == 0:
                            fluxes["%d %d %d %d %d"%(m,l,i,j,k)] = specs["%d %d %d %d %d"%(m,l,i,j,k)] * u.erg / (u.cm**2 * u.s * u.cm)  
                        else:
                            #specs["%d %d %d %d %d"%(m,l,i,j,k)] = apply(extinction.fm07(l_int*10**8, 1.0), specs["%d %d %d %d %d"%(m,l,i,j,k)])
                            fluxes["%d %d %d %d %d"%(m,l,i,j,k)] = specs["%d %d %d %d %d"%(m,l,i,j,k)] * u.erg / (u.cm**2 * u.s * u.cm)  
                        
                        #TEGLON DARC UPDATE, EVERYTHING BECOMES NAN
                        if len(np.array(tcMSMBHs[m][l][i][j][k]))==0:
                            print('Impossible set of parameters - to be discovered')
                            tss["%d %d %d %d %d"%(m,l,i,j,k)]    = np.arange(0,1000,1)/2
                            mags_g["%d %d %d %d %d"%(m,l,i,j,k)] = np.ones(1000)*base_line
                            mags_r["%d %d %d %d %d"%(m,l,i,j,k)] = np.ones(1000)*base_line
                            mags_i["%d %d %d %d %d"%(m,l,i,j,k)] = np.ones(1000)*base_line
                        if len(tss["%d %d %d %d %d"%(m,l,i,j,k)])==1:
                            print('Impossible set of parameters - JRRI-equation 4 condition')
                            tss["%d %d %d %d %d"%(m,l,i,j,k)]    = np.arange(0,1000,1)/2
                            mags_g["%d %d %d %d %d"%(m,l,i,j,k)] = np.ones(1000)*base_line
                            mags_r["%d %d %d %d %d"%(m,l,i,j,k)] = np.ones(1000)*base_line
                            mags_i["%d %d %d %d %d"%(m,l,i,j,k)] = np.ones(1000)*base_line
                            
                        else:
                            print('all Flare conditions are met!')
                            # print(M_SMBHs[m],M_BBHs[l],i,fas[j],vks[k])
                            #print(tss["%d %d %d %d %d"%(m,l,i,j,k)])

                            if tss["%d %d %d %d %d"%(m,l,i,j,k)][1]>400:
                                print('out of range starting after 400 days')
                                tss["%d %d %d %d %d"%(m,l,i,j,k)]    = np.arange(0,1000,1)/2
                                mags_g["%d %d %d %d %d"%(m,l,i,j,k)] = np.ones(1000)*base_line
                                mags_r["%d %d %d %d %d"%(m,l,i,j,k)] = np.ones(1000)*base_line
                                mags_i["%d %d %d %d %d"%(m,l,i,j,k)] = np.ones(1000)*base_line
                            else:
                                mags_g["%d %d %d %d %d"%(m,l,i,j,k)]  = np.delete(filter_g.get_ab_magnitudes(fluxes["%d %d %d %d %d"%(m,l,i,j,k)], wlen).as_array(),0)
                                
                                mags_r["%d %d %d %d %d"%(m,l,i,j,k)]  = np.delete(filter_r.get_ab_magnitudes(fluxes["%d %d %d %d %d"%(m,l,i,j,k)], wlen).as_array(),0)
                                
                                mags_i["%d %d %d %d %d"%(m,l,i,j,k)]  = np.delete(filter_i.get_ab_magnitudes(fluxes["%d %d %d %d %d"%(m,l,i,j,k)], wlen).as_array(),0)

                                first_time, second_time, last_time = tss["%d %d %d %d %d"%(m,l,i,j,k)][0], tss["%d %d %d %d %d"%(m,l,i,j,k)][1], tss["%d %d %d %d %d"%(m,l,i,j,k)][-1]
                                mags_g["%d %d %d %d %d"%(m,l,i,j,k)][0]  =  base_line 
                                mags_r["%d %d %d %d %d"%(m,l,i,j,k)][0]  =  base_line 
                                mags_i["%d %d %d %d %d"%(m,l,i,j,k)][0]  =  base_line
                                tss["%d %d %d %d %d"%(m,l,i,j,k)][0] = 0.01
                                # Ensure time_fill arrays are 1D
                                if last_time < 400:
                                    #if the last time is less than 400 it auto completes with a non detectable background as if the SMBH were brighter than the...
                                    #... Flare so we place the mag as 30.03 because that means its not observable
                                    time_fill_2 = np.arange(last_time + 1, 401, 1.0, dtype=np.float64)
                                    mag_fill_2 = np.full(len(time_fill_2), base_line, dtype=np.float64)
                                else:
                                    time_fill_2 = np.array([], dtype=np.float64)
                                    mag_fill_2 = np.array([], dtype=np.float64)
                                
                                # print('Before Filling - Mag:', mags_g["%d %d %d %d %d"%(m,l,i,j,k)], mags_g["%d %d %d %d %d"%(m,l,i,j,k)].shape)
                                # print('Before Filling - Time:', tss["%d %d %d %d %d"%(m,l,i,j,k)], tss["%d %d %d %d %d"%(m,l,i,j,k)].shape)
                                
                                # Convert structured array (tuples) to float64 array
                                existing_arrayg = np.array(mags_g["%d %d %d %d %d"%(m,l,i,j,k)]).astype(np.float64).flatten()
                                existing_arrayr = np.array(mags_r["%d %d %d %d %d"%(m,l,i,j,k)]).astype(np.float64).flatten()
                                existing_arrayi = np.array(mags_i["%d %d %d %d %d"%(m,l,i,j,k)]).astype(np.float64).flatten()
                                
                                # Ensure time_fill arrays are 1D float arrays
                                time_fill_1 = np.arange(first_time, second_time-0.5, 1.0, dtype=np.float64)
                                mag_fill_1 = np.full(len(time_fill_1), base_line, dtype=np.float64)
                                

                                # Concatenate while ensuring dtype consistency
                                tss["%d %d %d %d %d"%(m,l,i,j,k)] = np.concatenate([time_fill_1, tss["%d %d %d %d %d"%(m,l,i,j,k)], time_fill_2]).astype(np.float64)
                                mags_g["%d %d %d %d %d"%(m,l,i,j,k)] = np.concatenate([mag_fill_1, existing_arrayg, mag_fill_2]).astype(np.float64)
                                mags_r["%d %d %d %d %d"%(m,l,i,j,k)] = np.concatenate([mag_fill_1, existing_arrayr, mag_fill_2]).astype(np.float64)
                                mags_i["%d %d %d %d %d"%(m,l,i,j,k)] = np.concatenate([mag_fill_1, existing_arrayi, mag_fill_2]).astype(np.float64)
                                
                                # print('After Filling - Mag:', mags_g["%d %d %d %d %d"%(m,l,i,j,k)], mags_g["%d %d %d %d %d"%(m,l,i,j,k)].shape)
                                # print('After Filling - Time:', tss["%d %d %d %d %d"%(m,l,i,j,k)], tss["%d %d %d %d %d"%(m,l,i,j,k)].shape)
    return tss, mags_g, mags_r, mags_i 
                                
                                # print('Time stamp:',first_time, second_time, last_time)
                                # print('Mag:', mags_g["%d %d %d %d %d"%(m,l,i,j,k)], mags_g["%d %d %d %d %d"%(m,l,i,j,k)].shape)
                                # print('Time:',  tss["%d %d %d %d %d"%(m,l,i,j,k)], tss["%d %d %d %d %d"%(m,l,i,j,k)].shape)
                                
                                # time_fill_1 = np.arange(first_time, second_time, 1.0).reshape(-1, 1)   # Fill up to second time
                                # mag_fill_1 = np.full((len(time_fill_1),1), 30.02)
                                # if last_time < 400:
                                #     time_fill_2 = np.arange(last_time + 1, 401, 1.0).reshape(-1, 1)   # Fill up to 400
                                #     mag_fill_2 = np.full((len(time_fill_2),1), 30.03)
                                # else:
                                #     time_fill_2 = np.array([]).reshape(0, 1)
                                #     mag_fill_2 = np.array([]).reshape(0, 1)


                                # existing_arrayg = np.array(mags_g["%d %d %d %d %d"%(m,l,i,j,k)]).reshape(-1, 1)  
                                # existing_arrayr = np.array(mags_g["%d %d %d %d %d"%(m,l,i,j,k)]).reshape(-1, 1)  
                                # existing_arrayi = np.array(mags_g["%d %d %d %d %d"%(m,l,i,j,k)]).reshape(-1, 1)  
                                
                                # tss["%d %d %d %d %d"%(m,l,i,j,k)] = np.concatenate([time_fill_1, tss["%d %d %d %d %d"%(m,l,i,j,k)], time_fill_2])

                                # mags_g["%d %d %d %d %d"%(m,l,i,j,k)]  =np.vstack([mag_fill_1, existing_arrayg, mag_fill_2])
                                
                                # mags_r["%d %d %d %d %d"%(m,l,i,j,k)]  =np.vstack([mag_fill_1,existing_arrayr, mag_fill_2])
                                
                                # mags_i["%d %d %d %d %d"%(m,l,i,j,k)]  =np.vstack([mag_fill_1, existing_arrayi, mag_fill_2])

                                # print(mags_g["%d %d %d %d %d"%(m,l,i,j,k)] )

                                

                                
        


                                
def lightcurve_dustextinction_juanPUBLISHED(M_SMBHs0,M_BBHs0,zrs0,fas0,vks0,dotm_smbh=0.05, th_k_deg= 3, th_0_deg=8):
    '''
    Function to Generate light curves using Rodriguez-Ramires et al [published one] Model based on the 
    Kimura et al (2021) scenario
    
    - Input Parameters:
    M_SMBHs  => Mass of the Super Massive Black Hole [Msun]
    M_BBHs   => remnant Black Hole's mass [Msun]
    zrs      => Redshift 
    fas      => Distance of the Merger from the SMBH [Rg]
    vks      => kick Velocity [Km/s]
    th_k_deg => kick angle [Deg]
    dotm =  xxx
    
    #qual a banda/como eu mudo e qual a diferença do up e do down
    
    
    - OUTPUT:
    Array of the Magnitudes and the Time after the merger in days
    
    '''
    nu_agn = 0
    nu_agn = nu_g
    M_SMBHs = [M_SMBHs0*Msun]
    M_BBHs = [M_BBHs0*Msun]
    zrs    = [zrs0]
    fas    = [fas0]
    vks    = [vks0*Km]
    
    dotm = dotm_smbh

    list_params = [M_SMBHs, M_BBHs, zrs, fas, vks]


    tcurves, curves =CalcFluxes_juanpublished(1, nu_int, list_params,dotm,th_0_deg,th_k_deg)

    #print(tcurves) = [[[[[[0.1, 0.1]]]]]]
    #print(curves)

    
    tss, mags_g, mags_r, mags_i = FluxtoMag_dustext_juanpublished(list_params, tcurves, curves)

   
    if mags_g['0 0 0 0 0'].dtype.names is None:
        #print(tss.keys())
        if set(tss.keys()) == {'0 0 0 0 0'}:
            return tss['0 0 0 0 0'],mags_g['0 0 0 0 0'], mags_r['0 0 0 0 0'], mags_i['0 0 0 0 0']
        else:
            return tss,mags_g, mags_r, mags_i
    
    else:
        field_name = mags_g['0 0 0 0 0'].dtype.names[0]
        field_name2 = mags_r['0 0 0 0 0'].dtype.names[0]
        field_name3 = mags_i['0 0 0 0 0'].dtype.names[0]

        return tss['0 0 0 0 0'],mags_g['0 0 0 0 0'][field_name], mags_r['0 0 0 0 0'][field_name2], mags_i['0 0 0 0 0'][field_name3] 

def light_curve_Juan_bbhmodel(M_SMBHs_range,M_BBHs_range,zrs_range,fas_range,vks_range,th_k_range,th_0_jet,dust_ext=False):
    rows = []
    # Create an empty DataFrame to store the results
    df = pd.DataFrame(columns=['M_SMBHs', 'M_BBHs', 'zrs', 'fas', 'vks','th_k', 'tss', 'mags_g', 'mags_r',
                               'mags_i'])
    from tqdm import tqdm
    # Loop through parameter combinations
    for M_SMBHs0 in tqdm(M_SMBHs_range):
        for M_BBHs0 in tqdm(M_BBHs_range):
            for zrs0 in zrs_range:
                for fas0 in fas_range:
                    for vks0 in vks_range:
                        for th_k0 in th_k_range:
                            if dust_ext==True:
                                tss,mags_g, mags_r, mags_i = lightcurve_dustextinction_juanPUBLISHED(M_SMBHs0, M_BBHs0, zrs0, fas0, vks0,th_k_deg=th_k0,th_0_deg= th_0_jet)
                            else:
                                tss_up,mags_g_up, mags_r_up, mags_i_up,tss_do,mags_g_do, mags_r_do,mags_i_do  = lightcurve_dustextinction_juanPUBLISHED(M_SMBHs0, M_BBHs0, zrs0, fas0,
                                vks0,th_k_deg=th_k0,th_0_deg= th_0_jet)



                            #fixing the time and LC
                            # min_time = tss[0]
                            # gmag_min = mags_g[0]
                            # rmag_min = mags_r[0]
                            # imag_min = mags_i[0]
                            # Append the row as a dictionary
                            rows.append({
                                'M_SMBHs': "{:.1e}".format(M_SMBHs0),
                                'M_BBHs': int(M_BBHs0),
                                'zrs': zrs0,
                                'fas': int(fas0),
                                'vks': int(vks0),
                                'th_k': int(th_k0),
                                'tss': tss,
                                'mags_g': mags_g,
                                'mags_r': mags_r,
                                'mags_i': mags_i
                            })
    
    # Convert list of rows into DataFrame all at once
    df = pd.DataFrame(rows)
    
    # Filter valid rows
    idx_list = [
        i for i in range(len(df['tss']))
        if str(df['tss'][i]) not in ['[0.1]', "{'0 0 0 0 0': array([0, 0, 0, 0, 0])}"]
    ]
    
    # Select valid rows
    selected_rows = df.iloc[idx_list].copy()
    
    # Convert columns to float
    selected_rows[['M_SMBHs', 'M_BBHs', 'fas', 'vks', 'th_k']] = selected_rows[
        ['M_SMBHs', 'M_BBHs', 'fas', 'vks', 'th_k']
    ].astype(float)
    
    # Reset index and return
    return selected_rows.reset_index(drop=True)
                                
 
    #                         df = df.append({
    #                             'M_SMBHs': "{:.1e}".format(M_SMBHs0),
    #                             'M_BBHs': int(M_BBHs0),
    #                             'zrs': zrs0,
    #                             'fas': int(fas0),
    #                             'vks': int(vks0),
    #                             'th_k': int(th_k0),
    #                             'tss': tss,
    #                             'mags_g': mags_g,
    #                             'mags_r': mags_r,
    #                             'mags_i': mags_i}, ignore_index=True)
    # idx_list=[]
    # for i in range(len(df['tss'])):#27200
    #     if str(df['tss'][i]) != '[0.1]':#21272 samples
    #         if str(df['tss'][i]) != "{'0 0 0 0 0': array([0, 0, 0, 0, 0])}":#11464 samples
    #             idx_list.append(i)

    # idx_list  = np.array(idx_list)      
    # selected_rows = df.iloc[idx_list].copy()
    # selected_rows['M_SMBHs']= selected_rows['M_SMBHs'].astype(float)
    # selected_rows['M_BBHs']= selected_rows['M_BBHs'].astype(float)
    # selected_rows['fas']= selected_rows['fas'].astype(float)
    # selected_rows['vks']= selected_rows['vks'].astype(float)
    # selected_rows['th_k']= selected_rows['th_k'].astype(float)
    
    # return selected_rows.reset_index(drop=True)




def teglon_light_curve_Juan_bbhmodel(M_SMBHs_range,M_BBHs_range,zrs_range,fas_range,vks_range,th_k_range,th_0_jet,dust_ext=False):
    start = time.time()
    #astrodados/phelipedata/Follow-UP/BBH/Juan_Model_published/S231206cc_JUAN_onecocoon_model.py
    shutil.rmtree('/tf/astrodados/phelipedata/Follow-UP/BBH/Juan_Model_published/JRR_I_data')  # Deletes the directory and all its contents
    os.makedirs('/tf/astrodados/phelipedata/Follow-UP/BBH/Juan_Model_published/JRR_I_data')   # Recreate the directory if neededataFrame to store the results
    df = pd.DataFrame(columns=['M_SMBHs', 'M_BBHs', 'zrs', 'fas', 'vks','th_k', 'tss', 'mags_g', 'mags_r',
                               'mags_i'])
    # Loop through parametr combinations
    for M_SMBHs0 in tqdm(M_SMBHs_range):
        for M_BBHs0 in M_BBHs_range:
            for zrs0 in zrs_range:
                for fas0 in fas_range:
                    for vks0 in vks_range:
                        for th_k0 in th_k_range:
                            if dust_ext==True:
                                tss,mags_g, mags_r, mags_i = lightcurve_dustextinction_juanPUBLISHED(M_SMBHs0, M_BBHs0, zrs0, fas0, vks0,th_k_deg=th_k0,th_0_deg= th_0_jet)
                            else:
                                tss_up,mags_g_up, mags_r_up, mags_i_up,tss_do,mags_g_do, mags_r_do,mags_i_do  = lightcurve_dustextinction_juanPUBLISHED(M_SMBHs0, M_BBHs0, zrs0, fas0,
                                vks0,th_k_deg=th_k0,th_0_deg= th_0_jet)

                            #TEGLON EXPECTS THE MAG TO BE ABSOLUTE MAGNITUDE:
                            #S231206: 
                            Dl_gw= 1467*10**6*u.pc #pc
                            #--------------------------
                            lc_final_g =  mags_g - 5 * (np.log10(Dl_gw.to(u.pc).value) - 1)
                            lc_final_r =  mags_r - 5 * (np.log10(Dl_gw.to(u.pc).value) - 1)
                            lc_final_i =  mags_i - 5 * (np.log10(Dl_gw.to(u.pc).value) - 1)
                            
                            data = {
                                'time': tss,
                                'sdss_g': lc_final_g,
                                'sdss_r': lc_final_r,
                                'sdss_i': lc_final_i,
                                'Clear': lc_final_i}
                            # Convert pandas DataFrame to astropy Table
                            data = pd.DataFrame(data)
                            table = Table.from_pandas(data)
                            
                            
                            comments = f"[kick_velocity = {vks0}, Mbh = {M_BBHs0}, Msmbh = {M_SMBHs0}, fas = {fas0}, th_k_deg = {th_k0},mag_peak = {np.min(mags_g)}]"
                            table.meta['comment'] = comments
                            table.meta['MODEL'] =  f'Optical Emission Model for Binary Black Hole Merger Remnants Travelling through Discs of Active Galactic Nuclei - Juan Rodriguez-Ramirez'
                            table.meta['kick_velocity'] =  f'{vks0}'
                            table.meta['Mass_bh'] =  f'{M_BBHs0}'
                            table.meta['Mass_smbh'] =  f'{M_SMBHs0}'
                            table.meta['Rbh'] =  f'{float(fas0)}'
                            table.meta['th_k_deg'] =  f'{float(th_k0)}'
    
                            # Save the table in ECSV format
                            table.write(f'JRR_I_data/JRRI_{vks0}_{M_BBHs0}_{M_SMBHs0}_{fas0}_{th_k0}_output.dat', format='ascii.ecsv',overwrite=True)

    end = time.time()
    duration = (end - start)
    print("\n********* start DEBUG ***********")
    print("BBH `ComputeGRID` execution time: %s" % duration)
    print("********* end DEBUG ***********\n")
   

    return duration
    