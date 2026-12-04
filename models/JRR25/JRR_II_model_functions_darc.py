from input_bbhf import *
from constants import *  ## cgs units

import astropy.units as u
from astropy.cosmology import WMAP9, z_at_value
import speclite.filters
import numpy as np
import matplotlib.pyplot as plt
import os
import pandas as pd

import h5py
import time
import shutil
from tqdm import tqdm
from astropy.table import Table
from astropy.visualization import quantity_support
from astropy.io import ascii
from pagn import Sirko
import pagn.constants as ct

ref_sed_01 = 'Ho_log-1-0.csv'
ref_sed_13 = 'Ho_log-3-1.csv'


def nuLnu_SG(nu, R_sk, Teff4_sk):

    dR   = np.diff(R_sk)
    
    ss   = 0.0
    for i in range(len(dR)):
        Teff = ( Teff4_sk[i] )**(1/4)
        ss = ss + dR[i] * 2*np.pi*R_sk[i] * Bbb( nu, Teff )

    return nu * 4  * np.pi * ss  * np.cos(1.0)  ### theta= 1 is the averaged viewing angle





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



def H_SS(M, dotM, alpha, R, Rin):

    dotM16 = dotM / 1e16
    m1     = M/Msun
    R10    = R/1e10
    f      = ( 1 - (Rin/R)**(1/2) )**(1/4)
    return  1.7e8 * alpha**(-1/10) * dotM16**(3/20) * m1**(-3/8) * R10**(9/8) * f**(3/5)


def rho_SS(M, dotM, alpha, R, Rin):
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

    return nu * 4 * np.pi * ss * np.cos(1.0)  ### theta= 1 is the averaged viewing angle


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




def AngleSolver(l,R0):
    
    def  func(t):
        
        A = (1 - l/R0)**2
        
        return A*np.tan(t)**3 - 3*np.tan(t) + 3*t
    
    dth = 0.005    
    th = np.arange(np.pi/2 + 1e-8, np.pi, dth)
    #th0= np.pi/2 + dth
    
    for i in range( len(th)-1):
        F0 = func(th[i]) * func(th[i+1])
        if (F0<0):
            th0 = 0.5 * ( th[i] + th[i+1] )
            break
    
    return th0 




def rhod_Gauss(rho_c,H,z):
    
    return rho_c * np.exp(- z**2/2/H**2)


def calcCloud0(sense, eta_w, eta_a, M_BBH, rho0, vk, th_k, th_w, H, r_cav):
    
    
    def Area_up(z):
        
        return np.tan(th_w)/np.tan(th_k) * (z_Mw - z_m)*(2*z - z_Mw - z_m)

    def Area_up_A(z):
        
        return np.tan(th_w)/np.tan(th_k) * (z - z_m)**2
    
    def Area_down_A(z):
        
        return np.tan(th_w)/np.tan(th_k) * (z_Mw - z)**2

    def Area_down(z):
        
        return np.tan(th_w)/np.tan(th_k) * (z_Mw - z_m)*(z_Mw + z_m - 2*z )


    def M0calc(sense):
        
        if(sense==1):
            zz1  = np.arange(z_m, z_Mw, (z_Mw - z_m)/1e2)
            dzz1 = np.diff(zz1)
            
            zz2  = np.arange(z_Mw, z_M, (z_M - z_Mw)/1e2 )
            dzz2 = np.diff(zz2)
            
            s1 = 0.0
            for i in range(len(dzz1)):
                s1 = s1 + dzz1[i]*Area_up_A(zz1[i]) * rhod_Gauss(rho0,H,zz1[i])
            
            s2 = 0.0
            for i in range(len(dzz2)):
                s2 = s2 + dzz2[i]* Area_up(zz2[i]) * rhod_Gauss(rho0,H,zz2[i])
                
            return s1 + s2
            
            
        if(sense==-1):

            zz1  = np.arange(-z_M, z_m, (z_m + z_M)/1e2)
            dzz1 = np.diff(zz1)
            
            zz2  = np.arange(z_m, z_Mw, (z_Mw - z_m)/1e2 )
            dzz2 = np.diff(zz2)
            
            s1 = 0.0
            for i in range(len(dzz1)):
                s1 = s1 + dzz1[i]*Area_down(zz1[i])* rhod_Gauss(rho0,H,zz1[i])
            
            s2 = 0.0
            for i in range(len(dzz2)):
                s2 = s2 + dzz2[i]* Area_down_A(zz2[i]) * rhod_Gauss(rho0,H,zz2[i])
                
            return s1 + s2
    
    

    def V0calc(sense):
        
        if(sense==1):
            zz1  = np.arange(z_m, z_Mw, (z_Mw - z_m)/1e2)
            dzz1 = np.diff(zz1)
            
            
            zz2  = np.arange(z_Mw, z_M, (z_M - z_Mw)/1e2 )
            dzz2 = np.diff(zz2)
            
            s1 = 0.0
            for i in range(len(dzz1)):
                s1 = s1 + dzz1[i]*Area_up_A(zz1[i])
                            
            s2 = 0.0
            for i in range(len(dzz2)):
                s2 = s2 + dzz2[i]* Area_up(zz2[i])
                
            return s1 + s2
            
            
        if(sense==-1):

            zz1  = np.arange(-z_M, z_m, (z_m + z_M)/1e2)
            dzz1 = np.diff(zz1)
            
            zz2  = np.arange(z_m, z_Mw, (z_Mw - z_m)/1e2 )
            dzz2 = np.diff(zz2)
            
            s1 = 0.0
            for i in range(len(dzz1)):
                s1 = s1 + dzz1[i]*Area_down(zz1[i])
            
            s2 = 0.0
            for i in range(len(dzz2)):
                s2 = s2 + dzz2[i]* Area_down_A(zz2[i])
                
            return s1 + s2
    
    
    
    def At_bo_case(sense):
        
        CC =  vk * ( 250/77 * eta_w*eta_a*(G*M_BBH*c)**2 )**(-1/3)
        
        if(sense==1):
            
            return CC*(z_M - z_mw)**(5/3)
        
        if(sense==-1):
            
            return CC*(rho0/rhod_Gauss(rho0,H,z_mw))**(1/3)*(z_M + z_mw)**(5/3)
        

    
    def Irho(z_mw,z_Mw,rho0,H):
        
        Azz = (z_Mw - z_mw)/1e2
        zz = np.arange(z_mw,z_Mw,Azz)
        dzz = np.diff(zz)
        
        ss = 0.0
        for i in range(len(dzz)):
            ss = ss + dzz[i]* rhod_Gauss(rho0,H,zz[i]) 
        
        return ss
    
    
    R_HL = 2*G*M_BBH/vk**2
   
    z_m  = np.tan(th_k)*r_cav
    z_mw = np.tan(th_k)*r_cav + np.sin(th_k)*R_HL
    z_Mw = H
    z_M  = 2*H
    
    
    
    Sigma_E = Irho(z_mw,z_Mw,rho0,H)
    E_0 = eta_w*eta_a*2.0*np.pi*(G*M_BBH*c)**2 / (np.sin(th_k)*vk**4) * Sigma_E
    
    M_0 = M0calc(sense)
    V_0 = V0calc(sense)
    R_0   = ( 3/4/np.pi * V_0 )**(1/3)
    
    #print("    %1.3e  %1.3e"%(M_0,V_0))
    
    r_gap  = r_cav
    
    rho_d  = rho0
    
    E_ej = E_0
        
    
    At_cav = r_gap / np.cos(th_k) / vk
    At_HL  = 2*G*M_BBH/vk**2 / vk    
    At_bo  = At_bo_case(sense)

    Ats = [At_cav, At_HL, At_bo]

    return Ats, E_ej, M_0, R_0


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




def SphCloudDiff(T,R,nup, DL):

    nuFnu = nup * np.pi * (R/DL)**2 * Bbb(nup,T)
    nuLnu = 4*np.pi * DL**2 * nuFnu 
            
    return nuLnu 
def CalcAts(sense, nu_fix, pas):
    
    
    M_BBH = pas["M_BBH"][0]
    eta_w = pas["eta_w"][0]
    eta_a = pas["eta_a"][0]    
    cps   = pas["cp"]
    vs    = pas["vk"]
    fs    = pas["fa"]
    thks  = pas["thkD"]
    dotms = pas["dotm"]
    
    zr = cps[1][0]
    DL = cps[1][1]
    
    lmSi = np.log10( pas["MS"][0]/ Msun  )
    lmSf = np.log10( pas["MS"][-1]/ Msun )

    lM = np.arange(lmSi,lmSf,0.05)
    MSs = 10**lM * Msun
    

    curves_vks = []
    for vk in vs:
        curves_fas = []
        for fa in fs:
            curves_thks = []
            for th_k_deg in thks:
                curves_dms = []
                for dotm in dotms:
        
                    coords = {}
                    lst_MSs = []
                    lst_Atl = []
                    lst_Atd = []
                    for M_SMBH in MSs:
                    
                        Rg     = G*M_SMBH/c**2
                        Rin    = 6*Rg
                        Medd = 1.39e18 * (M_SMBH/Msun)
                        qr = M_BBH / M_SMBH
                        
                        
                                
                        dotMS = dotm * Medd
                                                             
                        nuLnu_agn_fix = nuLnu_AGN_emp(nu_fix, M_SMBH, dotm ) 
                                            
                        RHL = 2*G*M_BBH/vk**2
                        tHL = RHL/vk
                        
                        H     = H_SS(M_SMBH,dotMS,alpha,fa*Rg,Rin)
                        rho0  = rho_SS(M_SMBH,dotMS,alpha,fa*Rg, Rin)
                        
                        R_Hill = fa*Rg * qr**(1/3)/3**(1/3)
                        r_cav = R_Hill
                        #r_gap = H 
                        
                        
                        ##length of wind injection
                        
                        th_k   = th_k_deg * np.pi / 180. ### kick angle w.r.t disc plane                        
                        lw = H / np.sin(th_k) - r_cav / np.cos(th_k) - RHL
                        l_d =  H / np.sin(th_k) - r_cav / np.cos(th_k)
                        
                        
                        
                        if( lw > 0. ):
                            
                            ### Calculate initial parameters of the fire-ball
                            
                            
                            dotMHL = 4 * np.pi * rho0 * (G*M_BBH)**2 / vk**3
                            dotMa  = eta_a * dotMHL
                            
                            dotMw  = dotMa 
                            Gw     = 1 + eta_w
                            vw     = c * ( 1 - Gw**(-2) )**(1/2)
                            Rb0    = np.sqrt(  (dotMw * vw) / (4*np.pi*rho0*vk**2) )
                            
                            if(l_d > Rb0):
                        
                                Ats, E_0, M_0, R_0 = calcCloud0(sense, eta_w, eta_a, M_BBH, rho0, vk, th_k, H, Rb0, r_cav)
                                
                                At_0 = Ats[0]+Ats[1]+Ats[2]
                                V_0   = 4*np.pi/3 * R_0**3
                                rho_0 = M_0 / V_0
                                EK    = alphaK * E_0 
                                Eth   = (1-alphaK) * E_0 
                                v_0   = np.sqrt( 2*EK / M_0 )
                                T_0   = ( Eth / V_0 / arad )**(1/4)
                                                        
                                At_max = (M_0*kk / (bb*c*v_0) )**(0.5)
                                
                                t_h = R_0 / v_0
                                t_0 = kk * M_0 / (bb * c * R_0)
                                t_d = np.sqrt(2.*t_0*t_h)
                                
                                tpGW   = At_0 + At_max
                                        
                                R   = R_0 + v_0*At_max                
                                Ld = Ld_A96(At_max,R_0,M_0,T_0,v_0)   
                                Teff   = ( Ld / (4 * np.pi * R**2 * sigmaSB) )**(1/4)
                                
                                rnu =  SphCloudDiff(Teff,R,nu_fix*(1+zr), DL) / nuLnu_agn_fix
                                
                                if(rnu > rnu_th):
                                    Atl = (1+zr) * tpGW   
                                    Atd = (1+zr) * t_d
                                    
                                    #print(M_SMBH,Atl,Atd)
                                    lst_MSs.append(M_SMBH)
                                    lst_Atl.append(Atl)
                                    lst_Atd.append(Atd)
                            
                    coords["MS"]  =  np.array(lst_MSs)
                    coords["Atl"] =  np.array(lst_Atl)
                    coords["Atd"] =  np.array(lst_Atd)
                    curves_dms.append(coords)
                    
                curves_thks.append(curves_dms)
        
            curves_fas.append(curves_thks)
        
        curves_vks.append(curves_fas)
        
    return curves_vks




def plotAtvsM_arr(curves, pas, imname):
        
    vks = pas["vk"]
    fs  = pas["fa"]
    ts  = pas["thkD"]
    dms = pas["dotm"]
    
    

    font = {'family' : 'serif', 'weight' : 'normal', 'size' : 18 }
    plt.rc('font', **font)


    fig, axs = plt.subplots(len(ts),len(dms), figsize=(14,22), sharex = True, sharey = True) 
    
    
    for t in range(len(ts)):
        for m in range(len(dms)):
            
            axs[t,m].tick_params( axis='both', labelsize=44)
            axs[t,m].tick_params( which='major', direction = 'in', length=16, width=1.2, colors='k', left=1, right=1, top =1)
            axs[t,m].tick_params( which='minor', direction = 'in', length=10, width=1.2, colors='k',  left=1, labelbottom=False)#, right=1)
            
            
            ymin = 6e-1
            ymax = 3e2
            xmin = pas["MS"][0]/Msun    
            xmax = 3e7    
            ls_fas = ['-','--','-.', ':','-']
            ls_colours = ['k', 'k', 'k',]
            ls_lws = [.5,1.,2.,3.5,5.]
            
            axs[t,m].set_yscale("log")
            axs[t,m].set_xscale("log")
            axs[t,m].set_xlim(xmin,xmax)
            axs[t,m].set_ylim(ymin, ymax)
            axs[t,m].tick_params( which='major', direction = 'in', left=1, right=1, top =1)
            
            
            
            
                
            #axs[t,m].text(8e5, 4e3,r'$\theta_\mathrm{k}=$ %d$^{\circ}$ , $\dot{m}_\mathrm{SMBH} = %.2f$'%(ts[t],dms[m]), fontsize = 40, bbox={'facecolor': 'white', 'alpha': 0.5, 'pad': 10})
     
            if(m==0):
                axs[t,m].set_ylabel(r"$\Delta t$ [day]", fontsize=42)
                axs[t,m].text(1.2*xmin, 0.4*ymax,r'$\theta_\mathrm{k}=$ %d$^{\circ}$'%(ts[t]), fontsize = 40, bbox={'facecolor': 'white', 'alpha': 0.5, 'pad': 10})
                
            #if(m==1 and t==1):
                #axs[t,m].text(1e6, 3e2,r'$\Delta t_\ell$', fontsize = 40)
                #axs[t,m].text(2e6, 2e2,r'$\searrow$', fontsize = 50)
                #axs[t,m].text(4.3e7, 2.5e0,r'$\Delta t_\mathrm{d}$', fontsize = 40)
                #axs[t,m].text(2e7, 3e0,r'$\nwarrow$', fontsize = 50)                


                
    
            if(t==0):       
                axs[t,m].set_title(r'$\dot{m}_\mathrm{SMBH}$ = %.2f'%(dms[m]),fontsize = 40)# %1.3f^{%d} M$_\odot$'%(b,p))


            if(t==(len(ts)-1)):
                axs[t,m].set_xlabel(r"$M_\mathrm{SMBH}$[M$_\odot$]", fontsize=42)        
    
            for k in range(len(vks)):
                for l in range(len(fs)):
                    axs[t,m].plot(curves[k][l][t][m]["MS"]/Msun, curves[k][l][t][m]["Atl"]/day, color = colours[k], ls = ls_fas[l], lw = 4.5)#, label = "%d"%(vks[k]/Km))
                    axs[t,m].plot(curves[k][l][t][m]["MS"]/Msun, curves[k][l][t][m]["Atd"]/day, color = colours[k], ls = ls_fas[l], lw = 2.5)
                    
            if(m==(len(dms)-1) and t==(len(ts)-1)):
                for k in range(len(vks)):
                    axs[t,m].plot(curves[k][0][t][m]["MS"]/Msun, small*curves[k][0][t][m]["Atl"]/day, color = colours[k], ls = ls_fas[0], lw = 4.5,  label = "%d"%(vks[k]/Km))#,
                axs[t,m].legend(loc = "lower right", fontsize=30., title = r'$v_\mathrm{k}$ [Km/s]', title_fontsize =35, ncol = 1)


            if(m==(len(dms)-1) and t==(len(ts)-2)):
                for l in range(len(fs)):
                    axs[t,m].plot(curves[k][l][t][m]["MS"]/Msun, small*curves[k][l][t][m]["Atl"]/day, color = colours[0], ls = ls_fas[l], lw = 4.5,  label = "%d"%(fs[l]))#,
                axs[t,m].legend(loc = "lower right", fontsize=30., title = r'$a/R_\mathrm{g}$', title_fontsize =35, ncol = 1)


        
    plt.tight_layout()
    plt.savefig(imname)
    plt.close(fig)
    print("Plot figure saved in: ",imname)




def plotAtlvsM(curves, pas, imname):
        
    vks = pas["vk"]
    fs  = pas["fa"]
    ts  = pas["thkD"]
    dms = pas["dotm"]
    
    

    font = {'family' : 'serif', 'weight' : 'normal', 'size' : 18 }
    plt.rc('font', **font)


    fig, axs = plt.subplots(len(ts),len(dms), figsize=(14,13), sharex = True, sharey = True) 
    
    
    for t in range(len(ts)):
        for m in range(len(dms)):
            
            axs[t,m].tick_params( axis='both', labelsize=44)
            axs[t,m].tick_params( which='major', direction = 'in', length=16, width=1.2, colors='k', left=1, right=1, top =1)
            axs[t,m].tick_params( which='minor', direction = 'in', length=10, width=1.2, colors='k',  left=1, labelbottom=False)#, right=1)
            
            
            ymin = 5e0
            ymax = 5e2
            xmin = pas["MS"][0]/Msun    
            xmax = 3e7    
            ls_fas = ['-','--','-.', ':','-']
            ls_colours = ['k', 'k', 'k',]
            ls_lws = [.5,1.,2.,3.5,5.]
            
            axs[t,m].set_yscale("log")
            axs[t,m].set_xscale("log")
            axs[t,m].set_xlim(xmin,xmax)
            axs[t,m].set_ylim(ymin, ymax)
            axs[t,m].tick_params( which='major', direction = 'in', left=1, right=1, top =1)
            
            
            
            
                
            #axs[t,m].text(8e5, 4e3,r'$\theta_\mathrm{k}=$ %d$^{\circ}$ , $\dot{m}_\mathrm{SMBH} = %.2f$'%(ts[t],dms[m]), fontsize = 40, bbox={'facecolor': 'white', 'alpha': 0.5, 'pad': 10})
     
            if(m==0):
                axs[t,m].set_ylabel(r"$\Delta t_\ell$ [day]", fontsize=42)
                axs[t,m].text(1.2*xmin, 0.5*ymax,r'$\theta_\mathrm{k}=$ %d$^{\circ}$'%(ts[t]), fontsize = 40, bbox={'facecolor': 'white', 'alpha': 0.5, 'pad': 10})
                
            #if(m==1 and t==1):
                #axs[t,m].text(1e6, 3e2,r'$\Delta t_\ell$', fontsize = 40)
                #axs[t,m].text(2e6, 2e2,r'$\searrow$', fontsize = 50)
                #axs[t,m].text(4.3e7, 2.5e0,r'$\Delta t_\mathrm{d}$', fontsize = 40)
                #axs[t,m].text(2e7, 3e0,r'$\nwarrow$', fontsize = 50)                


                
    
            if(t==0):       
                axs[t,m].set_title(r'$\dot{m}_\mathrm{S}$ = %.2f'%(dms[m]),fontsize = 40)# %1.3f^{%d} M$_\odot$'%(b,p))


            if(t==(len(ts)-1)):
                axs[t,m].set_xlabel(r"$M_\mathrm{S}$[M$_\odot$]", fontsize=42)        
    
            for k in range(len(vks)):
                for l in range(len(fs)):
                    axs[t,m].plot(curves[k][l][t][m]["MS"]/Msun, curves[k][l][t][m]["Atl"]/day, color = colours[k], ls = ls_fas[l], lw = 3.5)#, label = "%d"%(vks[k]/Km))
                    #axs[t,m].plot(curves[k][l][t][m]["MS"]/Msun, curves[k][l][t][m]["Atd"]/day, color = colours[k], ls = ls_fas[l], lw = 2.5)
                    
            if(m==(len(dms)-1) and t==(len(ts)-1)):
                for k in range(len(vks)):
                    axs[t,m].plot(curves[k][0][t][m]["MS"]/Msun, small*curves[k][0][t][m]["Atl"]/day, color = colours[k], ls = ls_fas[0], lw = 4.5,  label = "%d"%(vks[k]/Km))#,
                axs[t,m].legend(loc = "lower right", fontsize=32., title = r'$v_\mathrm{k}$ [Km/s]', title_fontsize =32, ncol = 1)


            if(m==(len(dms)-1) and t==(len(ts)-2)):
                for l in range(len(fs)):
                    axs[t,m].plot(curves[k][l][t][m]["MS"]/Msun, small*curves[k][l][t][m]["Atl"]/day, color = colours[0], ls = ls_fas[l], lw = 3.5,  label = "%d"%(fs[l]/1000))#,
                axs[t,m].legend(loc = "lower right", fontsize=32., title = r'$a[10^3 R_\mathrm{g}]$', title_fontsize =32, ncol = 1)



        
    plt.tight_layout()
    plt.savefig(imname)
    plt.close(fig)
    print("Plot figure saved in: ",imname)





def plotAtdvsM(curves, pas, imname):
        
    vks = pas["vk"]
    fs  = pas["fa"]
    ts  = pas["thkD"]
    dms = pas["dotm"]
    
    

    font = {'family' : 'serif', 'weight' : 'normal', 'size' : 18 }
    plt.rc('font', **font)


    fig, axs = plt.subplots(len(ts),len(dms), figsize=(14,13), sharex = True, sharey = True) 
    
    
    for t in range(len(ts)):
        for m in range(len(dms)):
            
            axs[t,m].tick_params( axis='both', labelsize=44)
            axs[t,m].tick_params( which='major', direction = 'in', length=16, width=1.2, colors='k', left=1, right=1, top =1)
            axs[t,m].tick_params( which='minor', direction = 'in', length=10, width=1.2, colors='k',  left=1, labelbottom=False)#, right=1)
            
            
            ymin = 5e-1
            ymax = 5e1
            xmin = pas["MS"][0]/Msun    
            xmax = 3e7    
            ls_fas = ['-','--','-.', ':','-']
            ls_colours = ['k', 'k', 'k',]
            ls_lws = [.5,1.,2.,3.5,5.]
            
            axs[t,m].set_yscale("log")
            axs[t,m].set_xscale("log")
            axs[t,m].set_xlim(xmin,xmax)
            axs[t,m].set_ylim(ymin, ymax)
            axs[t,m].tick_params( which='major', direction = 'in', left=1, right=1, top =1)
            
            
            
            
                
            #axs[t,m].text(8e5, 4e3,r'$\theta_\mathrm{k}=$ %d$^{\circ}$ , $\dot{m}_\mathrm{SMBH} = %.2f$'%(ts[t],dms[m]), fontsize = 40, bbox={'facecolor': 'white', 'alpha': 0.5, 'pad': 10})
     
            if(m==0):
                axs[t,m].set_ylabel(r"$\Delta t_\mathrm{d}$ [day]", fontsize=42)
                axs[t,m].text(1.2*xmin, 0.5*ymax,r'$\theta_\mathrm{k}=$ %d$^{\circ}$'%(ts[t]), fontsize = 40, bbox={'facecolor': 'white', 'alpha': 0.5, 'pad': 10})
                
            #if(m==1 and t==1):
                #axs[t,m].text(1e6, 3e2,r'$\Delta t_\ell$', fontsize = 40)
                #axs[t,m].text(2e6, 2e2,r'$\searrow$', fontsize = 50)
                #axs[t,m].text(4.3e7, 2.5e0,r'$\Delta t_\mathrm{d}$', fontsize = 40)
                #axs[t,m].text(2e7, 3e0,r'$\nwarrow$', fontsize = 50)                


                
    
            if(t==0):       
                axs[t,m].set_title(r'$\dot{m}_\mathrm{S}$ = %.2f'%(dms[m]),fontsize = 40)# %1.3f^{%d} M$_\odot$'%(b,p))


            if(t==(len(ts)-1)):
                axs[t,m].set_xlabel(r"$M_\mathrm{S}$[M$_\odot$]", fontsize=42)        
    
            for k in range(len(vks)):
                for l in range(len(fs)):
                    #axs[t,m].plot(curves[k][l][t][m]["MS"]/Msun, curves[k][l][t][m]["Atl"]/day, color = colours[k], ls = ls_fas[l], lw = 3.5)#, label = "%d"%(vks[k]/Km))
                    axs[t,m].plot(curves[k][l][t][m]["MS"]/Msun, curves[k][l][t][m]["Atd"]/day, color = colours[k], ls = ls_fas[l], lw = 3.5)
                    
            if(m==(len(dms)-1) and t==(len(ts)-1)):
                for k in range(len(vks)):
                    axs[t,m].plot(curves[k][0][t][m]["MS"]/Msun, small*curves[k][0][t][m]["Atl"]/day, color = colours[k], ls = ls_fas[0], lw = 4.5,  label = "%d"%(vks[k]/Km))#,
                axs[t,m].legend(loc = "lower right", fontsize=32., title = r'$v_\mathrm{k}$ [Km/s]', title_fontsize =32, ncol = 1)


            if(m==(len(dms)-1) and t==(len(ts)-2)):
                for l in range(len(fs)):
                    axs[t,m].plot(curves[k][l][t][m]["MS"]/Msun, small*curves[k][l][t][m]["Atl"]/day, color = colours[0], ls = ls_fas[l], lw = 3.5,  label = "%d"%(fs[l]/1000))#,
                axs[t,m].legend(loc = "lower right", fontsize=32., title = r'$a[10^3 R_\mathrm{g}]$', title_fontsize =32, ncol = 1)


        
    plt.tight_layout()
    plt.savefig(imname)
    plt.close(fig)
    print("Plot figure saved in: ",imname)









def plotAtvsM(curves, pas, imname, lab):

    vks = pas[1]
    MSs  = pas[2]
    ts  = pas[3]
    dms = pas[4]
    

    font = {'family' : 'serif', 'weight' : 'normal', 'size' : 18 }
    plt.rc('font', **font)



    fig, axs = plt.subplots(1,3, figsize=(28,12)) 

    for t in range(len(ts)):
        axs[t].tick_params( axis='both', labelsize=44)
        axs[t].tick_params( which='major', direction = 'in', length=16, width=1.2, colors='k', left=1, right=1, top =1)
        axs[t].tick_params( which='minor', direction = 'in', length=10, width=1.2, colors='k',  left=1, labelbottom=False)#, right=1)
        
        
        ymin = 0.1
        ymax = 1e4
        xmin = 6e5    
        xmax = 6e8    
        ls_fas = ['-','--','-.', ':','-']
        ls_colours = ['k', 'k', 'k',]
        ls_lws = [.5,1.,2.,3.5,5.]
        
        axs[t].set_yscale("log")
        axs[t].set_xscale("log")
        axs[t].set_xlim(xmin,xmax)
        axs[t].set_ylim(ymin, ymax)
        if(t==0):
            axs[t].set_ylabel(r"$\Delta t$ [day]", fontsize=42)
        #ax1.set_ylabel(r"$m_\mathrm{AB}$ SDSS2010  g,i,V", fontsize=28)
        axs[t].set_xlabel(r"$M_\mathrm{SMBH}$[M$_\odot$]", fontsize=42)
        #ax1.set_yscale("log")
        axs[t].tick_params( which='major', direction = 'in', left=1, right=1, top =1)
        
        
        if(lab=="thks"):
            axs[t].text(8e5, 4e3,r'$\theta_\mathrm{k}=$ %d$^{\circ}$'%(ts[t]), fontsize = 40, bbox={'facecolor': 'white', 'alpha': 0.5, 'pad': 10})
            dd=1
            for k in range(len(vks)):
                for l in range(len(fs)):
                    axs[t].plot(curves[k][l][t][dd]["MS"]/Msun, curves[k][l][t][dd]["Atl"]/day, color = colours[k],  ls = ls_fas[l],  lw = 3.5)#, label = "%d"%(vks[k]/Km))
                    axs[t].plot(curves[k][l][t][dd]["MS"]/Msun, curves[k][l][t][dd]["Atd"]/day, color = colours[k], ls = ls_fas[l], lw = 3.5)


        if(lab=="dotms"):
            axs[t].text(8e5, 4e3,r'$\dot{m}_\mathrm{SMBH}=$ %.2f'%(dms[t]), fontsize = 40, bbox={'facecolor': 'white', 'alpha': 0.5, 'pad': 10})
            dd=1
            for k in range(len(vks)):
                for l in range(len(fs)):
                    axs[t].plot(curves[k][l][dd][t]["MS"]/Msun, curves[k][l][dd][t]["Atl"]/day, color = colours[k],  ls = ls_fas[l],  lw = 3.5)#, label = "%d"%(vks[k]/Km))
                    axs[t].plot(curves[k][l][dd][t]["MS"]/Msun, curves[k][l][dd][t]["Atd"]/day, color = colours[k], ls = ls_fas[l], lw = 3.5)




        
        ### to put lables in panels:
    dd=0
    tt=2  
    for k in range(len(vks)):
        axs[tt].plot(curves[k][0][tt][dd]["MS"]/Msun, small*curves[k][0][tt][dd]["Atl"]/day, color = colours[k],  ls = ls_fas[0],  lw = 3.5, label = "%d"%(vks[k]/Km))

    axs[tt].legend(loc = "lower right", fontsize=25., title = r'$v_\mathrm{k}$ [Km s$^{-1}$]', title_fontsize =30, ncol = 1)
    
    tt=1
    k=1
    for l in range(len(fs)):
        axs[tt].plot(curves[k][l][tt][dd]["MS"]/Msun, small*curves[k][l][tt][dd]["Atl"]/day, color = colours[k],  ls = ls_fas[l],  lw = 3.5, label = "%d"%(fs[l]))
    axs[tt].legend(loc = "lower right", fontsize=25., title = r'$a/R_\mathrm{g}$', title_fontsize =30, ncol = 1)



        
        
        
    plt.tight_layout()
    plt.savefig(imname)
    plt.close(fig)
    print("Plot figure saved in: ",imname)







def CalcAtComps(sense, nu_fix, pas):
    
    h5_file = "dataset_discs_comov.h5"
    mod = "SG03"

    
    M_BBH = pas["M_BBH"][0]
    eta_w = pas["eta_w"][0]
    eta_a = pas["eta_a"][0]    
    th_w_deg = pas["thwD"][0]    
    cps   = pas["cp"]
    vs    = pas["vk"]
    fs    = pas["fa"]
    thks  = pas["thkD"]
    dotms = pas["dotm"]
    MSs   = pas["MS"]
    
    zr = cps[1][0]
    DL = cps[1][1]


    curves_vks = []
    for vk in vs:
        curves_MSs = []
        for M_SMBH in MSs:
            m = M_SMBH/Msun
            Rg     = G*M_SMBH/c**2
            
            curves_thks = []
            for th_k_deg in thks:
                curves_dms = []
                for dotm in dotms:
        
                    coords = {}
                    lst_fas = []
                    lst_At0 = []
                    lst_At1 = []
                    lst_At2 = []
                    lst_At3 = []
                    lst_Atl = []
                    lst_Atd = []
                    
                    with h5py.File(h5_file, "r") as cv:
                        config = f"m_{m}_dotm_{dotm}"
                        R_arr   = cv[config][mod]["a"][:]
                        H_arr   = cv[config][mod]["H"][:]
                        rho0_arr= cv[config][mod]["rho"][:]
                        cs_arr  = cv[config][mod]["cs"][:]
                        
                        nu_agn_co = cv[config]["host"]["nu_co"][:]
                        nuLnu_agn = cv[config]["host"]["nuLnu"][:]
                        
                    lfai = np.log10(fs[0])
                    lfaf = np.log10(max(R_arr)/Rg)                        
                    lfas = np.arange(lfai, lfaf, 0.02)
                    fas = 10**lfas

                    nu_co = (1+zr)*nu_fix
                    if( (np.log10(nu_co)<np.log10(np.min(nu_agn_co)) ) or  (np.log10(nu_co)>=np.log10(np.max(nu_agn_co)) )  ):
                        print(" !!!  Requested frequency for nuLu is out of range of pre-calculated disc solution  !!!")
                        #print("    lRmin,  lRmax,  laa :  ",np.log10(np.min(R_arr)), np.log10(np.max(R_arr)), np.log10(aa))
                    
                    for jj in range(len(nu_agn_co)-1):
                        if( (nu_agn_co[jj]<nu_co) and (nu_co<=nu_agn_co[jj+1]) ):
                            idx_nu_co = jj
                            break
                    
                    nuLnu_agn_fix = np.sqrt(nuLnu_agn[idx_nu_co] * nuLnu_agn[idx_nu_co+1]) 

                    agn_props = {}
                    agn_props["nu_obs"] = nu_fix
                    agn_props["nuLnu"]  = nuLnu_agn_fix
                    
                    for fa in fas:
                        aa = fa*Rg

                        if( (np.log10(aa)<np.log10(np.min(R_arr)) ) or  (np.log10(aa)>=np.log10(np.max(R_arr)) )  ):
                            print(" !!!  radial point a is out of range of pre-calculated disc solution  !!!")
                            print("    lRmin,  lRmax,  laa :  ",np.log10(np.min(R_arr)), np.log10(np.max(R_arr)), np.log10(aa))
                        
                        for ii in range(len(R_arr)-1):
                            if( (R_arr[ii]<aa) and (aa<=R_arr[ii+1]) ):
                                idx_a = ii
                                break
                                        
                        H    = np.sqrt( H_arr[idx_a] * H_arr[idx_a+1] )
                        rho0 = np.sqrt( rho0_arr[idx_a] * rho0_arr[idx_a+1] )
                        cs   = np.sqrt( cs_arr[idx_a]  * cs_arr[idx_a+1] )
                        
                        agn_props["H"]    = np.sqrt( H_arr[idx_a] * H_arr[idx_a+1] )
                        agn_props["rho0"] = np.sqrt( rho0_arr[idx_a] * rho0_arr[idx_a+1] )
                        agn_props["cs"]   = np.sqrt( cs_arr[idx_a]  * cs_arr[idx_a+1] )


                        
                        #Fnu_agn_int  =  nuLnu_agn_int /nu_int / (4*np.pi*DL**2)
                        RHL = 2*G*M_BBH/vk**2
                        qr = M_BBH / M_SMBH                    
                        R_Hill = fa*Rg * qr**(1/3)/3**(1/3)
                        r_cav = R_Hill
                        
                        ##length of wind injection                    
                        th_k   = th_k_deg * np.pi / 180. ### kick angle w.r.t disc plane                        
                        th_w   = th_w_deg * np.pi / 180. ### kick angle w.r.t disc plane                        

                        if( (RHL<H) and ( (np.tan(th_k)*r_cav/H + np.sin(th_k)*RHL/H ) < 1.0) ):
                                                            
                            At_cav, At_HL, At_bo, At_esc, Atl, Atd, rnu = AtComps_rnu_func(sense, DL, M_SMBH, dotm, fa, agn_props, M_BBH, vk, th_k, eta_w, eta_a, th_w)

                            if(rnu > rnu_th):

                                #Atd = (1+zr) * t_d
                                
                                lst_fas.append(fa)
                                lst_At0.append(At_cav)
                                lst_At1.append(At_HL )
                                lst_At2.append(At_bo )
                                lst_At3.append(At_esc)
                                lst_Atl.append(Atl)
                                
                                
                                print("appending for M=%1.3e fa=%d vk=%d"%(M_SMBH/Msun, fa, vk/Km))
                                
                                #lst_Atd.append(Atd)
                            
                    coords["fa"]        =  np.array(lst_fas)
                    coords["At_cav"]    =  np.array(lst_At0)
                    coords["At_HL"]     =  np.array(lst_At1)
                    coords["At_bo"]     =  np.array(lst_At2)
                    coords["At_esc"]    =  np.array(lst_At3)
                    coords["Atl"]        =  np.array(lst_Atl)
                                        
                    #coords["Atd"] =  np.array(lst_Atd)
                    curves_dms.append(coords)
                    
                curves_thks.append(curves_dms)
        
            curves_MSs.append(curves_thks)
        
        curves_vks.append(curves_MSs)
        
    return curves_vks







def plotAtComps_arr(curves, pas, imname):
    fs   = pas["fa"]    
    vks  = pas["vk"]
    MSs  = pas["MS"]
    ts   = pas["thkD"]
    dms  = pas["dotm"]
    
    #MSs = [MSs[1],MSs[2]]

    font = {'family' : 'serif', 'weight' : 'normal', 'size' : 18 }
    plt.rc('font', **font)
    
    
    ls_fas = ['-','--',':', '-.','-']
    ls_colours = ['k', 'k', 'k',]
    ls_lws = [.5,1.,2.,3.5,5.]



    fig, axs = plt.subplots(3,2, figsize=(15,18), sharex = True, sharey =True) 
    
    #xmin = fs[0]
    xmin = 9e2
    xmax = 3e5    
    ymin = 3e-1
    ymax = 3e2
        
    
    for m in range(len(MSs)):
        for t in range(len(ts)):
            
                
            if(t==0 and m==0):
                pm = int(np.log10(MSs[m]/Msun))
                bm = MSs[m]/Msun / 10**pm 
                #axs[t,m].set_title('$M_\mathrm{S}=$ %d$\\times 10^%d$  M$_\odot$\n $v_\mathrm{k}= %d$ Km/s'%(bm, pm, vks[1]/Km),fontsize = 40)# %1.3f^{%d} M$_\odot$'%(b,p))
                axs[t,m].set_title('$M_\mathrm{S}=$ %d$\\times 10^%d$  M$_\odot$'%(bm, pm),fontsize = 40)# %1.3f^{%d} M$_\odot$'%(b,p))


            if(t==0 and m==1):       
                pm = int(np.log10(MSs[m]/Msun))
                bm = MSs[m]/Msun / 10**pm 
#                axs[t,m].set_title('$M_\mathrm{S}=$ %d$\\times 10^%d$  M$_\odot$\n $v_\mathrm{k}= %d$ Km/s'%(bm, pm, vks[0]/Km),fontsize = 40)# %1.3f^{%d} M$_\odot$'%(b,p))
                axs[t,m].set_title('$M_\mathrm{S}=$ %d$\\times 10^%d$  M$_\odot$'%(bm, pm),fontsize = 40)# %1.3f^{%d} M$_\odot$'%(b,p))
                
                
                
            if(t==(0) and m==1):       

                axs[t,m].plot(curves[0][m][t][0]["fa"], small*curves[0][m][t][0]["At_cav"]/day, color = 'k', ls = '--', lw = 4.0, label = r"$\Delta t_\mathrm{cav}$")
                axs[t,m].plot(curves[0][m][t][0]["fa"], small*curves[0][m][t][0]["At_HL"]/day, color = 'k', ls = '-', lw = 4.0, label = r"$\Delta t_\mathrm{HL}$")
                axs[t,m].plot(curves[0][m][t][0]["fa"], small*curves[0][m][t][0]["At_bo"]/day, color = 'k', ls = ':', lw = 4.0, label = r"$\Delta t_\mathrm{bo}$")
                axs[t,m].plot(curves[0][m][t][0]["fa"], small*curves[0][m][t][0]["At_esc"]/day, color = 'k', ls = '-.', lw = 4.0, label = r"$\Delta t_\mathrm{ph}$")
                axs[t,m].plot(curves[0][m][t][0]["fa"], small*curves[0][m][t][0]["Atl"]/day, color = 'blue', ls = '-', lw = 4.0, label = r"Total")
                
                axs[t,m].legend(loc = "lower right", fontsize=28., ncol = 1)

            if(t==(len(ts)-1)):
                axs[t,m].set_xlabel(r"a [$R_\mathrm{g}$]", fontsize=42)
                
    

#vs, MSs,thks,dotms:

            if(m==0):
                
                axs[t,m].tick_params( axis='both', labelsize=45)
                axs[t,m].tick_params( which='major', direction = 'in', length=20, width=1.5, colors='k', left=1, right=1, top =1)
                axs[t,m].tick_params( which='minor', direction = 'in', length=10, width=1.2, colors='k',  left=1, labelbottom=False)#, right=1)
                
                #ymin = 6e-2
                #ymax = 6e2
                
                axs[t,m].set_ylabel(r"$\Delta t$ [day]", fontsize=45)
                
                axs[t,m].text(1.4*xmin, 0.4 *ymax, r'$\theta_\mathrm{k}$ = %d$^\circ$'%(ts[t]),fontsize = 40, bbox={'facecolor': 'white', 'alpha': 0.5, 'pad': 10})                



                
                axs[t,m].set_yscale("log")
                axs[t,m].set_xscale("log")
                axs[t,m].set_xlim(xmin,xmax)
                axs[t,m].set_ylim(ymin, ymax)
                axs[t,m].tick_params( which='major', direction = 'in', left=1, right=1, top =1)

                #if(t==0):
                    #axs[m,t].set_ylabel(r"$\Delta t$ [day]", fontsize=42)
                    #axs[m,t].text(1.1*xmin, 0.7*ymax, r'$M_\mathrm{SMBH}=$ %1.1e M$_\odot$'%(MSs[m]/Msun), fontsize = 30, bbox={'facecolor': 'white', 'alpha': 0.5, 'pad': 10})  
                
                
                
                axs[t,m].plot(curves[1][m][t][0]["fa"], curves[1][m][t][0]["At_cav"]/day, color = 'k', ls = '--', lw = 5.)#, label = "%d"%(vks[k]/Km))
                axs[t,m].plot(curves[1][m][t][0]["fa"], curves[1][m][t][0]["At_HL"]/day, color = 'k', ls = '-', lw = 5.)#, label = "%d"%(vks[k]/Km))
                axs[t,m].plot(curves[1][m][t][0]["fa"], curves[1][m][t][0]["At_bo"]/day, color = 'k', ls = ':', lw = 5.)#, label = "%d"%(vks[k]/Km))
                axs[t,m].plot(curves[1][m][t][0]["fa"], curves[1][m][t][0]["At_esc"]/day, color = 'k', ls = '-.', lw = 5.)#, label = "%d"%(vks[k]/Km))
                axs[t,m].plot(curves[1][m][t][0]["fa"], curves[1][m][t][0]["Atl"]/day, color = 'blue', ls = '-', lw = 5.)#, label = "%d"%(vks[k]/Km))



            if(m==1):

                axs[t,m].tick_params( axis='both', labelsize=45)
                axs[t,m].tick_params( which='major', direction = 'in', length=20, width=1.5, colors='k', left=1, right=1, top =1)
                axs[t,m].tick_params( which='minor', direction = 'in', length=10, width=1.2, colors='k',  left=1, labelbottom=False)#, right=1)
                
                
                    #axs[t,m].text(1.1*xmin, 0.7*ymax, r'$M_\mathrm{SMBH}=$ %1.1e M$_\odot$'%(MSs[m]/Msun), fontsize = 30, bbox={'facecolor': 'white', 'alpha': 0.5, 'pad': 10})                
                
                
                axs[t,m].set_yscale("log")
                axs[t,m].set_xscale("log")
                axs[t,m].set_xlim(xmin,xmax)
                axs[t,m].set_ylim(ymin, ymax)
                axs[t,m].tick_params( which='major', direction = 'in', left=1, right=1, top =1)
                

                axs[t,m].plot(curves[0][m][t][0]["fa"], curves[0][m][t][0]["At_cav"]/day, color = 'k', ls = '--', lw = 5.)#, label = "%d"%(vks[k]/Km))
                axs[t,m].plot(curves[0][m][t][0]["fa"], curves[0][m][t][0]["At_HL"]/day, color = 'k', ls = '-', lw = 5.)#, label = "%d"%(vks[k]/Km))
                axs[t,m].plot(curves[0][m][t][0]["fa"], curves[0][m][t][0]["At_bo"]/day, color = 'k', ls = ':', lw = 5.)#, label = "%d"%(vks[k]/Km))
                axs[t,m].plot(curves[0][m][t][0]["fa"], curves[0][m][t][0]["At_esc"]/day, color = 'k', ls = '-.', lw = 5.)#, label = "%d"%(vks[k]/Km))
                axs[t,m].plot(curves[0][m][t][0]["fa"], curves[0][m][t][0]["Atl"]/day, color = 'blue', ls = '-', lw = 5.)#, label = "%d"%(vks[k]/Km))
                    
        
    plt.tight_layout()
    plt.savefig(imname)
    plt.close(fig)
    print("Plot figure saved in: ",imname)








def CalcSEDs(dmodel, sense, pas, nn):
    
    M_BBH = pas["M_BBH"][0]
    eta_w = pas["eta_w"][0]
    eta_a = pas["eta_a"][0]    
    cps   = pas["cp"][0]
    vs    = pas["vk"]
    fs    = pas["fa"]
    thks  = pas["thkD"]
    dotms = pas["dotm"]
    MSs   = pas["MS"]
    
    th_w_deg  = pas["thwD"][0]
    
    M_SMBH = pas["MS"][0]
    dotm   = pas["dotm"][0]
    
    zr = cps[0]
    DL = cps[1]
        
    
    h5_file = "dataset_discs_comov.h5"
    mod = dmodel
    m = M_SMBH/Msun

    with h5py.File(h5_file, "r") as cv:
                                
        config  = f"m_{m}_dotm_{dotm}"
        R_arr   = cv[config][mod]["a"][:]
        H_arr   = cv[config][mod]["H"][:]
        rho0_arr= cv[config][mod]["rho"][:]
        cs_arr  = cv[config][mod]["cs"][:]
        
        nu_disc_co    = cv[config][mod]["nu_co"][:]
        nuLnu_disc    = cv[config][mod]["nuLnu"][:]
        
        nu_agn_co = cv[config]["host"]["nu_co"][:]
        nuLnu_agn = cv[config]["host"]["nuLnu"][:]

        
        
    curves_vks = []
    for vk in vs:
        curves_thks = []
        for th_k_deg in thks:
            curves_fas =[]
            for fa in fs:
            
                SEDset     = {}
                t_eject    = []
                seds_eject = []
                
                
                Rg     = G*M_SMBH/c**2
                Rin    = 6*Rg
                Rout   = 1e4 * Rg 
                Medd   = 1.39e18 * (M_SMBH/Msun)
                qr = M_BBH / M_SMBH
                
                aa = fa*Rg
                if( (np.log10(aa)<np.log10(np.min(R_arr)) ) or  (np.log10(aa)>=np.log10(np.max(R_arr)) )  ):
                    print(" !!!  radial point a is out of range of pre-calculated disc solution  !!!")
                    print("    lRmin,  lRmax,  laa :  ",np.log10(np.min(R_arr)), np.log10(np.max(R_arr)), np.log10(aa))
                
                for ii in range(len(R_arr)-1):
                    if( (R_arr[ii]<aa) and (aa<=R_arr[ii+1]) ):
                        idx_a = ii
                        break
                                
                H    = 0.5*( H_arr[idx_a] + H_arr[idx_a+1] )
                rho0 = 0.5*( rho0_arr[idx_a] + rho0_arr[idx_a+1] )
                cs   = 0.5*( cs_arr[idx_a]  + cs_arr[idx_a+1] )

                SEDset["AGN"] = [nu_agn_co/(1+zr), nuLnu_agn]
                SEDset["disc"] = [nu_disc_co/(1+zr), nuLnu_disc]
                
                                    
                RHL = 2*G*M_BBH/vk**2
                tHL = RHL/vk
                
                #H     = H_SS(M_SMBH,dotMS,alpha,fa*Rg,Rin)
                #rho0  = rho_SS(M_SMBH,dotMS,alpha,fa*Rg, Rin)
                
                R_Hill = fa*Rg * qr**(1/3)/3**(1/3)
                r_cav = R_Hill
                                        
                th_k   = th_k_deg * np.pi / 180. ### kick angle w.r.t disc plane   
                th_w   = th_w_deg * np.pi / 180.
                
                
                if( (RHL<H) and ( ( np.tan(th_k)*r_cav/H + np.sin(th_k)*RHL/H ) < 1.0 )  ):
                    
#                    if( ( np.tan(th_k)*r_cav/H + np.sin(th_k)*RHL/H ) < 1.0 ):
                
                    Ats, E_0, M_0, R_0 = calcCloud0(sense, eta_w, eta_a, M_BBH, rho0, vk, th_k, th_w,H, r_cav)
                    
                                                    
                    V_0   = 4*np.pi/3 * R_0**3
                    rho_0 = M_0 / V_0
                    EK    = alphaK * E_0 
                    Eth   = (1-alphaK) * E_0 
                    v_0   = np.sqrt( 2*EK / M_0 )
                    T_0   = ( Eth / V_0 / arad )**(1/4)
                                            
                    At_max = (M_0*kk / (bb*c*v_0) )**(0.5)
                    
                    t_h = R_0 / v_0
                    t_0 = kk * M_0 / (bb * c * R_0)
                    t_d = np.sqrt(2.*t_0*t_h)
                    
                                                                                            
                    tc = np.arange( At_max, At_max + 2.5*t_d, 2.0*t_d/nn )
                    At_0  = Ats[0] + Ats[1] + Ats[2]
                    
                    
                    for i in range(len(tc)):
                        tpGW   = At_0 + tc[i]
                        tpGWob = (1+zr)*tpGW 
                        
                        Ld = Ld_A96(tc[i],R_0,M_0,T_0,v_0)   
                        R   = R_0 + v_0*tc[i]
                        Teff   = ( Ld / (4 * np.pi * R**2 * sigmaSB) )**(1/4)
                        
                        nu_pk = kB*Teff / h /(1+zr)
                        lnu = np.arange(np.log10(1e-3*nu_pk), np.log10(1e2*nu_pk),0.05)
                        nu_ej  = 10**lnu

                        nuLnu_ej = SphCloudDiff(Teff,R,nu_ej*(1+zr), DL)
                        
                        t_eject.append("%.1f"%(tpGWob/day))   
                        seds_eject.append([ nu_ej, nuLnu_ej ]) 

                SEDset["tlabs"]   = t_eject 
                SEDset["ejects"]  = seds_eject
                        
                curves_fas.append(SEDset)
            curves_thks.append(curves_fas)        
        curves_vks.append(curves_thks)
        
    return curves_vks







def plotSEDs(curves, pas, imname, nn):
    
    #references on wavelenghts intruments:
    #https://www.uvex.caltech.edu/page/about
    
    nu_uvex     = c / (1600*Ams)
    nu_ultrasat = c /(250*nm)

    
    nu_uvw2 = c / (1928*Ams)            
    gb = c / (464 *nm)    
    
    fs   = pas["fa"]    
    vks  = pas["vk"]
    MSs  = pas["MS"]
    ts   = pas["thkD"]
    dms  = pas["dotm"]
    
    
    font = {'family' : 'serif', 'weight' : 'normal', 'size' : 18 }
    plt.rc('font', **font)
    
    
    ls_fas = ['-','--','-.', ':','-']
    ls_colours = ['k', 'k', 'k',]
    lw_list = [4.5,3.,2,0.5]
    ls_list = ['-','--',':','-.','-','--',':','-.']



    fig, axs = plt.subplots(len(vks),len(fs), figsize=(22,26), sharex = True, sharey =True) 
    
    xmin = 2e14   
    xmax = 1.2e16     
    
    ymin = 8e40
    ymax = 8e44

    
    
    for m in range(len(fs)):
        for t in range(len(vks)):
            
                            
            axs[t,m].tick_params( axis='both', labelsize=55)
            axs[t,m].tick_params( which='major', direction = 'in', length=25, width=2.0, colors='k', left=1, right=1, top =1)
            axs[t,m].tick_params( which='minor', direction = 'in', length=10, width=1.2, colors='k',  left=1, labelbottom=False)#, right=1)
        

            
            axs[t,m].set_yscale("log")
            axs[t,m].set_xscale("log")
            axs[t,m].set_xlim(xmin,xmax)
            axs[t,m].set_ylim(ymin, ymax)
            axs[t,m].tick_params( which='major', direction = 'in', left=1, right=1, top =1)

            axs[t,m].plot(curves[t][0][m]["AGN"][0],  curves[t][0][m]["AGN"][1], color = 'grey', ls = '-', lw = 6)#, label = "host")
            axs[t,m].plot(curves[t][0][m]["disc"][0], curves[t][0][m]["disc"][1], color = 'black', ls = '--', lw = 6)#, label = "disc")
            
            
            axs[t,m].legend(loc = "lower left", fontsize=35., title = r'$t_\mathrm{pGW}$ [days]', title_fontsize =35,ncol = 1)



            axs[t,m].axvline(x=gb,ls = '-', color = "limegreen", lw =3.5)
            axs[t,m].axvline(x=nu_ultrasat,ls = '-', color = "magenta", lw=3.5)
            axs[t,m].axvline(x=nu_uvex,ls = '-', color = "cyan", lw=3.5)
       
            

            if(len(curves[t][0][m]["ejects"])>0 ):
                for s in range(nn):
                    tlab = curves[t][0][m]["tlabs"][s]
                    axs[t,m].plot(curves[t][0][m]["ejects"][s][0], curves[t][0][m]["ejects"][s][1], color = 'blue', ls = ls_list[s], lw = 4.0, label = tlab)
            
                    axs[t,m].legend(loc = "upper right", fontsize=36., title = r'$t_\mathrm{pGW}$ [d]', title_fontsize =36,ncol = 1, framealpha=1.0)



            if(m==0):
                axs[t,m].set_ylabel(r"$\nu L_\nu $ [erg/s]", fontsize=50)
                axs[t,m].text(1.3*xmin, 0.3 *ymax, '$v_\mathrm{k}$[Km/s]\n%d'%(vks[t]/Km),fontsize = 40, bbox={'facecolor': 'white', 'alpha': .6, 'pad': 10})                


            if(t==0):
                pa = int(np.log10(fs[m]))
                ba = fs[m]/ 10**pa 
                #axs[t,m].set_title('$M_\mathrm{S}=$ %d$\\times 10^%d$  M$_\odot$'%(bm, pm),fontsize = 40)# %1.3f^{%d} M$_\odot$'%(b,p))
                axs[t,m].set_title('$\mathit{a}=%1.1f \\times 10^{%d} R_\mathrm{g}$'%(ba,pa),fontsize = 45)# %1.3f^{%d} M$_\odot$'%(b,p))

            if(t==(len(vks)-1)):
                axs[t,m].set_xlabel(r"$\nu$ [Hz]", fontsize=50)
            
            
            if(t==(len(vks)-1) and m==(len(fs)-1)):
                

                axs[t,m].annotate(" $g$-band", fontsize = 36, xy =(gb, 0.57*ymax), xytext =(1.05*xmin, 0.5*ymax), arrowprops=dict(arrowstyle='->', color='k', linewidth=2, mutation_scale=40))                    
                                    
                axs[t,m].annotate("near UV ", fontsize = 36, xy =(nu_ultrasat, 0.32*ymax), xytext =(1.05*xmin, 0.28*ymax), arrowprops=dict(arrowstyle='->', color='k', linewidth=2, mutation_scale=40))
                
                axs[t,m].annotate("far UV", fontsize = 36, xy =(nu_uvex, 0.17*ymax), xytext =(1.05*xmin, 0.15*ymax), arrowprops=dict(arrowstyle='->', color='k', linewidth=2, mutation_scale=40))                



    nu_uvex     = c / (1600*Ams)
    nu_ultrasat = c /(250*nm)

        
    plt.tight_layout()
    plt.savefig(imname)
    plt.close(fig)
    print("Plot figure saved in: ",imname)



def CalcFluxes_SGcalc(sense, nu_int, pas, mod):
    
    
    M_BBH = pas["M_BBH"][0]
    eta_w = pas["eta_w"][0]
    eta_a = pas["eta_a"][0]    
    cps   = pas["cp"]
    vks    = pas["vk"]
    fa    = pas["fa"][0]
    th_k_deg  = pas["thkD"][0]
    dotms = pas["dotm"]
    #M_Ss   = pas["MS"]
    th_w_deg = pas["thwD"][0]
    M_SMBH = pas["MS"][0]

    
    h5_file = "dataset_discs_comov.h5"
    m = M_SMBH/Msun

    rmax_sk = 1e4*(1e8*Msun / M_SMBH )**(1/2) ### outer disc boundary in Rg units
    print('Rmax0',rmax_sk)

    tcdotms = []
    cdotms = []
    for dotm in dotms:        
        print("  #### M_S[Msun] = %1.1e  dotm = %.3f sense = %d ####"%(M_SMBH/Msun, dotm, sense) )
        sk_props, sk_spec = SG03_disc_h5(M_SMBH/Msun, dotm, nu_int, rmax_sk) ### equivalent as using, (1+zr)*nu_int, since sk_spec is not employed
                        
        tczs = []
        czs = []
        for cp in cps:    
            tcvks = []
            cvks  = []                
            for vk in vks:
                
                allLCs      = {}
                curvesLC_g  = []
                curvesLC_r  = []
                curvesLC_z  = []
                
                ts = []
                Fs = []
    
                zr = cp[0]
                DL = cp[1]


                R_arr = sk_props[0]
                rho0_arr = sk_props[1]
                H_arr = sk_props[2]

                
                Rg     = G*M_SMBH/c**2
                Medd   = 1.39e18 * (M_SMBH/Msun)
                qr = M_BBH / M_SMBH
                
                aa = fa*Rg
                if( (np.log10(aa)<np.log10(np.min(R_arr)) ) or  (np.log10(aa)>=np.log10(np.max(R_arr)) )  ):
                    print(" !!!  radial point a is out of range of pre-calculated disc solution  !!!")
                    print("    lRmin,  lRmax,  laa :  ",np.log10(np.min(R_arr)), np.log10(np.max(R_arr)), np.log10(aa))
                
                for ii in range(len(R_arr)-1):
                    if( (R_arr[ii]<aa) and (aa<=R_arr[ii+1]) ):
                        idx_a = ii
                        break
                                

                H    = np.sqrt( H_arr[idx_a] * H_arr[idx_a+1] )
                rho0 = np.sqrt( rho0_arr[idx_a] * rho0_arr[idx_a+1] )
                #cs   = np.sqrt( cs_arr[idx_a]  * cs_arr[idx_a+1] )


                
                dotMS = dotm * Medd
                                                     
                for l in range(len(nu_int)):
                    nuLnu_agn_int[l] = nuLnu_AGN_emp((1+zr)*nu_int[l], M_SMBH, dotm )         
                
                Fnu_agn_int  =  nuLnu_agn_int /nu_int / (4*np.pi*DL**2)
                                                    
                                
                RHL = 2*G*M_BBH/vk**2
                tHL = RHL/vk
            
                qr = M_BBH / M_SMBH                    
                    
                R_Hill = fa*Rg * qr**(1/3)/3**(1/3)
                r_cav = R_Hill
                
                ##length of wind injection                    
                th_k   = th_k_deg * np.pi / 180. ### kick angle w.r.t disc plane                        
                th_w   = th_w_deg * np.pi / 180. ### kick angle w.r.t disc plane                        

                if( (RHL<H) and ( ( np.tan(th_k)*r_cav/H + np.sin(th_k)*RHL/H ) < 1.0 )  ):
    
                    Ats, E_0, M_0, R_0 = calcCloud0(sense, eta_w, eta_a, M_BBH, rho0, vk, th_k, th_w, H, r_cav)
                    
                    
                    At_0  = Ats[0] + Ats[1] + Ats[2]
                    V_0   = 4*np.pi/3 * R_0**3
                    rho_0 = M_0 / V_0
                    EK    = alphaK * E_0 
                    Eth   = (1-alphaK) * E_0 
                    v_0   = np.sqrt( 2*EK / M_0 )
                    T_0   = ( Eth / V_0 / arad )**(1/4)
                                            
                    At_max = (M_0*kk / (bb*c*v_0) )**(0.5)
                    
                    t_h = R_0 / v_0
                    t_0 = kk * M_0 / (bb * c * R_0)
                    t_d = np.sqrt(2.*t_0*t_h)
                    
                    tf_i = At_max
                    tf_f = At_max + 2.5*t_d
                    Atf  = (tf_f - tf_i)
                    dtf  = (tf_f - tf_i)/15
                    tc    = np.arange(tf_i, tf_f, dtf)
                    
                    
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
                        
                        nuLnu_cloud_int =  nuLnu_agn_int + SphCloudDiff(Teff,R,nu_int*(1+zr), DL) 
                        
                        Fnu_cloud_int = nuLnu_cloud_int / nu_int / (4*np.pi*DL**2)                
                        
                        ts.append(tpGWob/day)
                        Fs.append(c/l_int**2 * Fnu_cloud_int)
                        
                    
                    ts.append( ( At_0 + At_max + Atf )*(1+zr)/day )
                    Fs.append(c/l_int**2 *Fnu_agn_int)
                                                    
                else:
                    ts.append(0.1)
                    Fs.append(c/l_int**2 * Fnu_agn_int)
        
                tcvks.append(ts)
                cvks.append(Fs)
                
            tczs.append(tcvks)
            czs.append(cvks)
        
        tcdotms.append(tczs)
        cdotms.append(czs)
        
        
    print(" -->>> End of function CalcFluxes <<<-- ")
    return tcdotms, cdotms

def SG03_disc_h5(m_s, dotm, nu_co, rmax_sk):
    
    '''
    This function calculate the properties of the Sirko & Godman 03 accretion disc
    employing the pagn code refXXX, 
    returning the propoerties associated to each radial points in cgs units
    '''

    Mbh= m_s * ct.MSun ### SI units
    le=dotm #Eddington ratio
    Mdot= None #let the accretion rate be calculated through lE
    alpha=0.01 #standard Shakura Sunyaev parameter value
    X=0.7 #Hydrogen abundance is 0.7 for this disk
    b=0 #Let's see the alpha-disk case
    Opacity="combined" #most up to date opacity values
    
    
    sk = Sirko.SirkoAGN(Mbh=Mbh, le=le, Mdot=Mdot, alpha=alpha, X=X,
                        b=b, opacity = Opacity)
    
    
    Rg = ct.G * Mbh / ct.c**2

    ####sk.Rmax = (10**8 * ct.MSun / Mbh  )**(1/2) * 10**4 * Rg
    sk.Rmax = rmax_sk * Rg
    
    sk.solve_disk(N=1e4) 
    
    R_sk_SI   = sk.R
    H_sk_SI   = sk.h
    rho_sk_SI = sk.rho

    cs_sk_SI = sk.cs        
    cs_sk    = cs_sk_SI * 1e2
    
    R_sk    = R_sk_SI * 1e2   ## converting to cgs units
    H_sk    = H_sk_SI * 1e2
    rho_sk  = rho_sk_SI * 1e-3
    Tc_sk   = sk.T
    Teff4_sk = sk.Teff4
    

    nuLnu = np.zeros(len(nu_co))
    
    z = 0.5
    
    for jj in range(len(nu_co)):
#        nuLnu[jj] = nuLnu_SG(nu_ea[jj]*(1+z), R_sk, Teff4_sk)
        nuLnu[jj] = nuLnu_SG(nu_co[jj], R_sk, Teff4_sk)
        

    disc_props = []
    spec = []
    disc_props = [R_sk, rho_sk, H_sk, Tc_sk, cs_sk]  ## return disc properties in cgs units 
    spec       = [nu_co, nuLnu]

    print("    Sirko & Godman disc model, calculated")    
    
    return disc_props, spec






def CalcFluxes(sense, nu_int, pas, mod):
    
    
    M_BBH = pas["M_BBH"][0]
    eta_w = pas["eta_w"][0]
    eta_a = pas["eta_a"][0]    
    cps   = pas["cp"]
    vks    = pas["vk"]
    fa    = pas["fa"][0]
    th_k_deg  = pas["thkD"][0]
    dotms = pas["dotm"]
    #M_Ss   = pas["MS"]
    th_w_deg = pas["thwD"][0]
    M_SMBH = pas["MS"][0]

    
    h5_file = "dataset_discs_comov.h5"
    m = M_SMBH/Msun

    
    
    
    tcdotms = []
    cdotms = []
    for dotm in dotms:        
        print(" M_S[Msun] = %1.1e  dotm = %.3f sense = %d"%(M_SMBH/Msun, dotm, sense) )
        
        with h5py.File(h5_file, "r") as cv:    ### load the disc model from pre-calculated data base
                                
            config  = f"m_{m}_dotm_{dotm}"
            R_arr   = cv[config][mod]["a"][:]
            H_arr   = cv[config][mod]["H"][:]
            rho0_arr= cv[config][mod]["rho"][:]
            cs_arr  = cv[config][mod]["cs"][:]
            
            #nu_disc_co    = cv[config][mod]["nu_co"][:]
            #nuLnu_disc    = cv[config][mod]["nuLnu"][:]
            nu_agn_co = cv[config]["host"]["nu_co"][:]
            nuLnu_agn = cv[config]["host"]["nuLnu"][:]
            
            
        tczs = []
        czs = []
        for cp in cps:    
            tcvks = []
            cvks  = []                
            for vk in vks:
                
                allLCs      = {}
                curvesLC_g  = []
                curvesLC_r  = []
                curvesLC_z  = []
                
                ts = []
                Fs = []
    
                zr = cp[0]
                DL = cp[1]
                
                Rg     = G*M_SMBH/c**2
#                Rin    = 6*Rg
#                Rout   = 1e4 * Rg 
                Medd   = 1.39e18 * (M_SMBH/Msun)
                qr = M_BBH / M_SMBH
                
                aa = fa*Rg
                if( (np.log10(aa)<np.log10(np.min(R_arr)) ) or  (np.log10(aa)>=np.log10(np.max(R_arr)) )  ):
                    print(" !!!  radial point a is out of range of pre-calculated disc solution  !!!")
                    print("    lRmin,  lRmax,  laa :  ",np.log10(np.min(R_arr)), np.log10(np.max(R_arr)), np.log10(aa))
                
                for ii in range(len(R_arr)-1):
                    if( (R_arr[ii]<aa) and (aa<=R_arr[ii+1]) ):
                        idx_a = ii
                        break
                                

                H    = np.sqrt( H_arr[idx_a] * H_arr[idx_a+1] )
                rho0 = np.sqrt( rho0_arr[idx_a] * rho0_arr[idx_a+1] )
                cs   = np.sqrt( cs_arr[idx_a]  * cs_arr[idx_a+1] )


                
                dotMS = dotm * Medd
                                                     
                for l in range(len(nu_int)):
                    #nuLnu_agn_int[l] = nuLnu_AGN_emp((1+zr)*nu_int[l], M_SMBH, dotm ) 
                    
                    nu_co = (1+zr)*nu_int[l]
                    if( (np.log10(nu_co)<np.log10(np.min(nu_agn_co)) ) or  (np.log10(nu_co)>=np.log10(np.max(nu_agn_co)) )  ):
                        print(" !!!  Requested frequency for nuLu is out of range of pre-calculated disc solution  !!!")
                        #print("    lRmin,  lRmax,  laa :  ",np.log10(np.min(R_arr)), np.log10(np.max(R_arr)), np.log10(aa))
                    
                    for jj in range(len(nu_agn_co)-1):
                        if( (nu_agn_co[jj]<nu_co) and (nu_co<=nu_agn_co[jj+1]) ):
                            idx_nu_co = jj
                            break
                    
                    nuLnu_agn_int[l] = np.sqrt(nuLnu_agn[idx_nu_co] * nuLnu_agn[idx_nu_co+1]) 

                
                Fnu_agn_int  =  nuLnu_agn_int /nu_int / (4*np.pi*DL**2)
                                                    
                                
                RHL = 2*G*M_BBH/vk**2
                tHL = RHL/vk
            
                qr = M_BBH / M_SMBH                    
                    
                R_Hill = fa*Rg * qr**(1/3)/3**(1/3)
                r_cav = R_Hill
                
                ##length of wind injection                    
                th_k   = th_k_deg * np.pi / 180. ### kick angle w.r.t disc plane                        
                th_w   = th_w_deg * np.pi / 180. ### kick angle w.r.t disc plane                        

                if( (RHL<H) and ( ( np.tan(th_k)*r_cav/H + np.sin(th_k)*RHL/H ) < 1.0 )  ):
    
                    Ats, E_0, M_0, R_0 = calcCloud0(sense, eta_w, eta_a, M_BBH, rho0, vk, th_k, th_w, H, r_cav)
                    
                    
                    At_0  = Ats[0] + Ats[1] + Ats[2]
                    V_0   = 4*np.pi/3 * R_0**3
                    rho_0 = M_0 / V_0
                    EK    = alphaK * E_0 
                    Eth   = (1-alphaK) * E_0 
                    v_0   = np.sqrt( 2*EK / M_0 )
                    T_0   = ( Eth / V_0 / arad )**(1/4)
                                            
                    At_max = (M_0*kk / (bb*c*v_0) )**(0.5)
                    
                    t_h = R_0 / v_0
                    t_0 = kk * M_0 / (bb * c * R_0)
                    t_d = np.sqrt(2.*t_0*t_h)
                    
                    tf_i = At_max
                    tf_f = At_max + 2.5*t_d
                    Atf  = (tf_f - tf_i)
                    dtf  = (tf_f - tf_i)/15
                    tc    = np.arange(tf_i, tf_f, dtf)
                    
                    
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
                        
                        nuLnu_cloud_int =  nuLnu_agn_int + SphCloudDiff(Teff,R,nu_int*(1+zr), DL) 
                        
                        Fnu_cloud_int = nuLnu_cloud_int / nu_int / (4*np.pi*DL**2)                
                        
                        ts.append(tpGWob/day)
                        Fs.append(c/l_int**2 * Fnu_cloud_int)
                        
                    
                    ts.append( ( At_0 + At_max + Atf )*(1+zr)/day )
                    Fs.append(c/l_int**2 *Fnu_agn_int)
                                                    
                else:
                    ts.append(0.1)
                    Fs.append(c/l_int**2 * Fnu_agn_int)
        
                tcvks.append(ts)
                cvks.append(Fs)
                
            tczs.append(tcvks)
            czs.append(cvks)
        
        tcdotms.append(tczs)
        cdotms.append(czs)
        
        
    #print(" -->>> End of function CalcFluxes <<<-- ")
    return tcdotms, cdotms



def FluxtoMag(pas, tcurves, curves):
    
    
    M_BBH     = pas["M_BBH"][0]
    eta_w     = pas["eta_w"][0]
    eta_a     = pas["eta_a"][0]    
    cps       = pas["cp"]
    vks       = pas["vk"]
    fa       = pas["fa"][0]
    th_k_deg  = pas["thkD"][0]
    dotms     = pas["dotm"]
    M_Ss      = pas["MS"][0]



    filter_g  = speclite.filters.load_filters('sdss2010-g')
    filter_i  = speclite.filters.load_filters('sdss2010-i')
    filter_r  = speclite.filters.load_filters('sdss2010-r')
    wlen = l_int * u.cm
    
    tss    = {}
    specs  = {} 
    fluxes = {}
    mags_g = {}
    mags_r = {}
    mags_i = {}
    
    #for m in range(len(M_Ss)):
    for d in range(len(dotms)):
        for i in range(len(cps)):
            for k  in range(len(vks)):

                tss["%d %d %d"%(d,i,k)]    = np.array(tcurves[d][i][k])
                specs["%d %d %d"%(d,i,k)]  = np.array(curves[d][i][k])
                fluxes["%d %d %d"%(d,i,k)] = specs["%d %d %d"%(d,i,k)] * u.erg / (u.cm**2 * u.s * u.cm)
                
                #Teglon modifications
                base_line= np.nan

                #TEGLON DARC UPDATE, EVERYTHING BECOMES NAN
                if len(np.array(tcurves[d][i][k]))==0:
                    print('Impossible set of parameters - to be discovered')
                    tss["%d %d %d"%(d,i,k)]    = np.arange(0,1000,1)/2
                    mags_g["%d %d %d"%(d,i,k)] = np.ones(1000)*base_line
                    mags_r["%d %d %d"%(d,i,k)] = np.ones(1000)*base_line
                    mags_i["%d %d %d"%(d,i,k)] = np.ones(1000)*base_line
                if len( np.array(tcurves[d][i][k]))==1:
                    print('Impossible set of parameters - JRRI-equation 4 condition')
                    tss["%d %d %d"%(d,i,k)]    = np.arange(0,1000,1)/2
                    mags_g["%d %d %d"%(d,i,k)] = np.ones(1000)*base_line
                    mags_r["%d %d %d"%(d,i,k)] = np.ones(1000)*base_line
                    mags_i["%d %d %d"%(d,i,k)] = np.ones(1000)*base_line

                else:
                    print('all Flare conditions are met!')
                    if tss["%d %d %d"%(d,i,k)][1]>450:
                        print('out of range starting after 450 days')
                        tss["%d %d %d"%(d,i,k)]   = np.arange(0,1000,1)/2
                        mags_g["%d %d %d"%(d,i,k)] = np.ones(1000)*base_line
                        mags_r["%d %d %d"%(d,i,k)] = np.ones(1000)*base_line
                        mags_i["%d %d %d"%(d,i,k)] = np.ones(1000)*base_line
                    else:
                        mags_g["%d %d %d"%(d,i,k)]  = filter_g.get_ab_magnitudes(fluxes["%d %d %d"%(d,i,k)], wlen).as_array()
                                
                        mags_r["%d %d %d"%(d,i,k)]  = filter_r.get_ab_magnitudes(fluxes["%d %d %d"%(d,i,k)], wlen).as_array()
                        
                        mags_i["%d %d %d"%(d,i,k)]  = filter_i.get_ab_magnitudes(fluxes["%d %d %d"%(d,i,k)], wlen).as_array()

                        first_time, second_time, last_time = tss["%d %d %d"%(d,i,k)][0], tss["%d %d %d"%(d,i,k)][1], tss["%d %d %d"%(d,i,k)][-1]
                        #print('First/second/ time:',first_time, second_time, last_time)
                        mags_g["%d %d %d"%(d,i,k)][0]  =  base_line 
                        mags_r["%d %d %d"%(d,i,k)][0]  =  base_line 
                        mags_i["%d %d %d"%(d,i,k)][0]  =  base_line
                        tss["%d %d %d"%(d,i,k)][0] = 0.01
                        
                        # Ensure time_fill arrays are 1D
                        if last_time < 450:
                            #if the last time is less than 450 it auto completes with a non detectable background as if the SMBH were brighter than the...
                        
                            time_fill_2 = np.arange(last_time + 1, 451, 1.0, dtype=np.float64)
                            mag_fill_2 = np.full(len(time_fill_2), base_line, dtype=np.float64)
                        else:
                            time_fill_2 = np.array([], dtype=np.float64)
                            mag_fill_2 = np.array([], dtype=np.float64)
                        
                        # Convert structured array (tuples) to float64 array
                        existing_arrayg = np.array(mags_g["%d %d %d"%(d,i,k)]).astype(np.float64).flatten()
                        existing_arrayr = np.array(mags_r["%d %d %d"%(d,i,k)]).astype(np.float64).flatten()
                        existing_arrayi = np.array(mags_i["%d %d %d"%(d,i,k)]).astype(np.float64).flatten()
                        
                        # Ensure time_fill arrays are 1D float arrays
                        time_fill_1 = np.arange(tss["%d %d %d"%(d,i,k)][0], second_time-0.5, 1.0, dtype=np.float64)
                        #print('Time fill 1 : ',time_fill_1)
                        mag_fill_1 = np.full(len(time_fill_1), base_line, dtype=np.float64)
                        

                        # Concatenate while ensuring dtype consistency
                        tss["%d %d %d"%(d,i,k)]    = np.concatenate([time_fill_1, tss["%d %d %d"%(d,i,k)], time_fill_2]).astype(np.float64)
                        mags_g["%d %d %d"%(d,i,k)] = np.concatenate([mag_fill_1, existing_arrayg, mag_fill_2]).astype(np.float64)
                        mags_r["%d %d %d"%(d,i,k)] = np.concatenate([mag_fill_1, existing_arrayr, mag_fill_2]).astype(np.float64)
                        mags_i["%d %d %d"%(d,i,k)] = np.concatenate([mag_fill_1, existing_arrayi, mag_fill_2]).astype(np.float64)
                        print('peak g-band Mag (apparent):',np.min(mags_g['0 0 0']))
                     
    
    #print("FluxtoMag     WELL DONE!")

    return tss, mags_g, mags_r, mags_i



def plotMagLCcomp(tss_up, mags_g_up, tss_do, mags_g_do, pas, imname):
    

    M_BBH     = pas["M_BBH"][0]
    eta_w     = pas["eta_w"][0]
    eta_a     = pas["eta_a"][0]    
    cps       = pas["cp"]
    vks       = pas["vk"]
    fas       = pas["fa"]
    th_k_deg  = pas["thkD"][0]
    dotms     = pas["dotm"]
    M_S       = pas["MS"][0]
    

    font = {'family' : 'serif', 'weight' : 'normal', 'size' : 18 }
    plt.rc('font', **font)



    fig, axs = plt.subplots(1,len(dotms), figsize=(34,18),sharey = True) 


    ls_vk = ['-.','-','--', ':','-.']
    ls_colours = ['k', 'k', 'k',]
    ls_lws = [2.5,2.5,2.5,2.5,4.]
    
    if(M_S==1e6*Msun): 
        ymin = 25.0
        ymax = 17.75
        xmin = 0    
        xmax = 29
        xlabel_c1 = xmin + (xmax - xmin) * 0.02 
        ylabel_c1 = ymax + (ymin - ymax) * 0.08
        x0mlim_c1 = xmin + (xmax - xmin) * 0.85
    
    if(M_S==1e7*Msun):
        ymin = 25.0
        ymax = 17.75
        xmin = 0    
        xmax = 155
        xlabel_c1 = xmin + (xmax - xmin) * 0.02 
        ylabel_c1 = ymax + (ymin - ymax) * 0.08
        x0mlim_c1 = xmin + (xmax - xmin) * 0.85
        
    
    
    for d in range(len(dotms)):
            
            #if(l==(len(thks)-1)):  #<<<< thks
        axs[d].set_xlabel(r"$\Delta t_\mathrm{pGW}$ [day]", fontsize=50)
        

        

        if(d==0):
            
            axs[d].hlines(lmg_DDOTI,x0mlim_c1,3*x0mlim_c1,color='red',lw=7,ls='-')            
            axs[d].hlines(lmg_ZTF,x0mlim_c1,3*x0mlim_c1,color='cyan',lw=7,ls='-')
            axs[d].hlines(lmg_SPLUS,x0mlim_c1,3*x0mlim_c1,color='purple',lw=7,ls='-')                                    
            axs[d].hlines(lmg_DECam,x0mlim_c1,3*x0mlim_c1,color='brown',lw=7,ls='-')
            axs[d].hlines(lmg_Vera,x0mlim_c1,3*x0mlim_c1,color='darkcyan',lw=7,ls='-')

            axs[d].set_ylabel(r"$m_\mathrm{AB}$ $g-$band", fontsize=50)


            for k in range(len(vks)):
                axs[d].plot(tss_up["%d %d %d"%(d,0,k)], small*tss_up["%d %d %d"%(d,0,k)], color = 'black', lw = 3.5, ls=ls_vk[k], label= "%d"%(vks[k]/Km))
            axs[d].legend(loc = "upper right", fontsize=45., title = r'$v_\mathrm{k}$ [Km/s]', title_fontsize =45, ncol = 2)  

            
            if(M_S==1e6*Msun):
                axs[d].text(3, 20.2,r'$z=$ %.2f'%(cps[0][0]), fontsize = 40)
                axs[d].text(3, 21.9,r'$z=$ %.2f'%(cps[1][0]), fontsize = 40)
                axs[d].text(3, 23.9,r'$z=$ %.2f'%(cps[2][0]), fontsize = 40)


            if(M_S==1e7*Msun):
                axs[d].text(14, 19.7,r'$z=$ %.2f'%(cps[0][0]), fontsize = 40)
                axs[d].text(14, 22.0,r'$z=$ %.2f'%(cps[1][0]), fontsize = 40)
                axs[d].text(14, 24.0,r'$z=$ %.2f'%(cps[2][0]), fontsize = 40)




        if(d==1):
            
            axs[d].hlines(lmg_DDOTI,x0mlim_c1,3*x0mlim_c1,color='red',lw=7,ls='-', label = 'DDOTI')
            axs[d].hlines(lmg_ZTF,x0mlim_c1,3*x0mlim_c1,color='cyan',lw=7,ls='-', label = 'ZTF')
            axs[d].hlines(lmg_SPLUS,x0mlim_c1,3*x0mlim_c1,color='purple',lw=7,ls='-', label = 'SPLUS')                                    
            axs[d].hlines(lmg_DECam,x0mlim_c1,3*x0mlim_c1,color='brown',lw=7,ls='-', label = 'DECam')
            axs[d].hlines(lmg_Vera,x0mlim_c1,3*x0mlim_c1,color='darkcyan',lw=7,ls='-', label = 'Rubin')
            axs[d].legend(loc = "lower left", fontsize=45., ncol = 1)  

            
            

        
         
            

        ### dotm1 curves
        axs[d].tick_params( axis='both', labelsize=55)
        axs[d].tick_params( which='major', direction = 'in', length=16, width=1.2, colors='k', left=1, right=1, top =1)
        axs[d].tick_params( which='minor', direction = 'in', length=10, width=1.2, colors='k',  left=1, labelbottom=False)#, right=1)
            
        axs[d].set_xlim(xmin,xmax)
        axs[d].set_ylim(ymin, ymax)
        #axs[l,m].set_xlabel(r"$\Delta t_\mathrm{pGW}$ [day]", fontsize=42)
        #axs[l,m].set_ylabel(r"$m_\mathrm{AB}$ SDSS bessel-V", fontsize=42)
        axs[d].tick_params( which='major', direction = 'in', left=1, right=1, top =1)

        axs[d].set_title(r'$\dot{m}_\mathrm{S} = %.3f$'%(dotms[d]),fontsize = 50)# %1.3f^{%d} M$_\odot$'%(b,p))
        
#m,d,i,f,k
        if(M_S==1e6*Msun):
            for i in range(len(cps)):
                for k in range(len(vks)):  #
                    axs[d].plot(tss_up["%d %d %d"%(d,i,k)], mags_g_up["%d %d %d"%(d,i,k)], color='red', ls = ls_vk[k],  lw = 3.5)
                    axs[d].plot(tss_do["%d %d %d"%(d,i,k)], mags_g_do["%d %d %d"%(d,i,k)], color='blue', ls = ls_vk[k], lw = 3.5)


        if(M_S==1e7*Msun):
            for i in range(len(cps)):
                for k in range(len(vks)):  #
                    axs[d].plot(tss_up["%d %d %d"%(d,i,k)], mags_g_up["%d %d %d"%(d,i,k)], color='red', ls = ls_vk[k],  lw = 3.5)
                    axs[d].plot(tss_do["%d %d %d"%(d,i,k)], mags_g_do["%d %d %d"%(d,i,k)], color='blue', ls = ls_vk[k], lw = 3.5)

                
    


    plt.tight_layout()
    plt.savefig(imname)
    plt.close(fig)
    print("Plot figure saved in: ",imname)






def CalcAts_fas(sense, nu_fix, pas, mod):
    
    
    M_BBH = pas["M_BBH"][0]
    eta_w = pas["eta_w"][0]
    eta_a = pas["eta_a"][0]    
    th_w_deg = pas["thwD"][0]
    cps   = pas["cp"]
    vs    = pas["vk"]
    fs    = pas["fa"]
    thks  = pas["thkD"]
    dotms = pas["dotm"]
    
    zr = cps[1][0]
    DL = cps[1][1]
        
    MSs = pas["MS"]
    
    #lfai = np.log10(fs[0])
    #lfaf = np.log10(fs[-1])
    #lfas = np.arange(lfai, lfaf, 0.05)
    #fas = 10**lfas

    
    h5_file = "dataset_discs_comov.h5"
    
    with h5py.File(h5_file, "r") as cv:

        curves_vks = []
        for vk in vs:
            print("  ====>>>>  vk [km/s] =", vk/Km)
            curves_mss = []
            for M_SMBH in MSs:
                m = M_SMBH/Msun
                Rg     = G*M_SMBH/c**2

                curves_thks = []
                for th_k_deg in thks:
                    curves_dms = []
                    for dotm in dotms:
                        
                        config = f"m_{m}_dotm_{dotm}"
                        R_arr   = cv[config][mod]["a"][:]
                        H_arr   = cv[config][mod]["H"][:]
                        rho0_arr= cv[config][mod]["rho"][:]
                        cs_arr  = cv[config][mod]["cs"][:]
                        
                        nu_agn_co = cv[config]["host"]["nu_co"][:]
                        nuLnu_agn = cv[config]["host"]["nuLnu"][:]

                        coords = {}
                        lst_fas = []
                        lst_Atl = []
                        lst_Atd = []

                        lfai = np.log10(fs[0])
                        lfaf = np.log10(max(R_arr)/Rg)                        
                        lfas = np.arange(lfai, lfaf, 0.02)
                        fas = 10**lfas
                        
                        
                        nu_co = (1+zr)*nu_fix
                        if( (np.log10(nu_co)<np.log10(np.min(nu_agn_co)) ) or  (np.log10(nu_co)>=np.log10(np.max(nu_agn_co)) )  ):
                            print(" !!!  Requested frequency for nuLu is out of range of pre-calculated disc solution  !!!")
                            #print("    lRmin,  lRmax,  laa :  ",np.log10(np.min(R_arr)), np.log10(np.max(R_arr)), np.log10(aa))
                        
                        for jj in range(len(nu_agn_co)-1):
                            if( (nu_agn_co[jj]<nu_co) and (nu_co<=nu_agn_co[jj+1]) ):
                                idx_nu_co = jj
                                break
                        
                        nuLnu_agn_fix = np.sqrt(nuLnu_agn[idx_nu_co] * nuLnu_agn[idx_nu_co+1]) 

                        agn_props = {}
                        agn_props["nu_obs"] = nu_fix
                        agn_props["nuLnu"]  = nuLnu_agn_fix
                    
                        for fa in fas:
                            aa = fa*Rg

                            if( (np.log10(aa)<np.log10(np.min(R_arr)) ) or  (np.log10(aa)>=np.log10(np.max(R_arr)) )  ):
                                print(" !!!  radial point a is out of range of pre-calculated disc solution  !!!")
                                print("    lRmin,  lRmax,  laa :  ",np.log10(np.min(R_arr)), np.log10(np.max(R_arr)), np.log10(aa))
                            
                            for ii in range(len(R_arr)-1):
                                if( (R_arr[ii]<aa) and (aa<=R_arr[ii+1]) ):
                                    idx_a = ii
                                    break
                                            
                            H    = np.sqrt( H_arr[idx_a] * H_arr[idx_a+1] )
                            rho0 = np.sqrt( rho0_arr[idx_a] * rho0_arr[idx_a+1] )
                            cs   = np.sqrt( cs_arr[idx_a]  * cs_arr[idx_a+1] )
                            
                            agn_props["H"]    = np.sqrt( H_arr[idx_a] * H_arr[idx_a+1] )
                            agn_props["rho0"] = np.sqrt( rho0_arr[idx_a] * rho0_arr[idx_a+1] )
                            agn_props["cs"]   = np.sqrt( cs_arr[idx_a]  * cs_arr[idx_a+1] )


                            
                            #Fnu_agn_int  =  nuLnu_agn_int /nu_int / (4*np.pi*DL**2)
                            RHL = 2*G*M_BBH/vk**2
                            qr = M_BBH / M_SMBH                    
                            R_Hill = fa*Rg * qr**(1/3)/3**(1/3)
                            r_cav = R_Hill
                            
                            ##length of wind injection                    
                            th_k   = th_k_deg * np.pi / 180. ### kick angle w.r.t disc plane                        
                            th_w   = th_w_deg * np.pi / 180. ### kick angle w.r.t disc plane                        

                            if( (RHL<H) and ( (np.tan(th_k)*r_cav/H + np.sin(th_k)*RHL/H ) < 1.0) ):
                                                                
                                Atl, Atd, rnu = Ats_rnu_func(sense, DL, M_SMBH, dotm, fa, agn_props, M_BBH, vk, th_k, eta_w, eta_a, th_w)
                                
                                if(rnu > rnu_th):
                                    
                                    lst_fas.append(fa)
                                    lst_Atl.append(Atl)
                                    lst_Atd.append(Atd)
                                
                        coords["fa"]  =  np.array(lst_fas)
                        coords["Atl"] =  np.array(lst_Atl)
                        coords["Atd"] =  np.array(lst_Atd)
                        curves_dms.append(coords)
                        
                    curves_thks.append(curves_dms)
            
                curves_mss.append(curves_thks)
            
            curves_vks.append(curves_mss)
        
    return curves_vks








def Ats_rnu_func(sense, DL, M_SMBH, dotm, fa, agn_props, M_BBH, vk, th_k, eta_w, eta_a, th_w):
    
        
    zr = z_at_value(WMAP9.luminosity_distance, (DL/Mpc)*u.Mpc).value
    
    H    = agn_props["H"]
    rho0 = agn_props["rho0"]
    cs   = agn_props["cs"]
    nu_fix = agn_props["nu_obs"]
    nuLnu_agn_fix = agn_props["nuLnu"]
        
        
    Rg = G*M_SMBH/c**2
    qr = M_BBH / M_SMBH                    
    R_Hill = fa*Rg * qr**(1/3)/3**(1/3)
    r_cav = R_Hill
    
    Ats, E_0, M_0, R_0 = calcCloud0(sense, eta_w, eta_a, M_BBH, rho0, vk, th_k, th_w, H, r_cav)
                            
    At_0 = Ats[0]+Ats[1]+Ats[2]
    V_0   = 4*np.pi/3 * R_0**3
    rho_0 = M_0 / V_0
    EK    = alphaK * E_0 
    Eth   = (1-alphaK) * E_0 
    v_0   = np.sqrt( 2*EK / M_0 )
    T_0   = ( Eth / V_0 / arad )**(1/4)
                            
    At_max = (M_0*kk / (bb*c*v_0) )**(0.5)
    
    t_h = R_0 / v_0
    t_0 = kk * M_0 / (bb * c * R_0)
    t_d = np.sqrt(2.*t_0*t_h)
    
    tpGW   = At_0 + At_max

    Atl = (1+zr) * tpGW   
    Atd = (1+zr) * t_d
    
    
    R   = R_0 + v_0*At_max                
    Ld = Ld_A96(At_max,R_0,M_0,T_0,v_0)   
    Teff   = ( Ld / (4 * np.pi * R**2 * sigmaSB) )**(1/4)
    
    rnu =  SphCloudDiff(Teff,R,nu_fix*(1+zr), DL) / nuLnu_agn_fix
    
    Atl = (1+zr) * tpGW   
    Atd = (1+zr) * t_d
    
    return Atl, Atd, rnu




def AtComps_rnu_func(sense, DL, M_SMBH, dotm, fa, agn_props, M_BBH, vk, th_k, eta_w, eta_a, th_w):
    
        
    zr = z_at_value(WMAP9.luminosity_distance, (DL/Mpc)*u.Mpc).value
    
    H    = agn_props["H"]
    rho0 = agn_props["rho0"]
    cs   = agn_props["cs"]
    nu_fix = agn_props["nu_obs"]
    nuLnu_agn_fix = agn_props["nuLnu"]
        
        
    Rg = G*M_SMBH/c**2
    qr = M_BBH / M_SMBH                    
    R_Hill = fa*Rg * qr**(1/3)/3**(1/3)
    r_cav = R_Hill
    
    Ats, E_0, M_0, R_0 = calcCloud0(sense, eta_w, eta_a, M_BBH, rho0, vk, th_k, th_w, H, r_cav)
                            
    At_0 = Ats[0]+Ats[1]+Ats[2]
    V_0   = 4*np.pi/3 * R_0**3
    rho_0 = M_0 / V_0
    EK    = alphaK * E_0 
    Eth   = (1-alphaK) * E_0 
    v_0   = np.sqrt( 2*EK / M_0 )
    T_0   = ( Eth / V_0 / arad )**(1/4)
                            
    At_max = (M_0*kk / (bb*c*v_0) )**(0.5)
    
    t_h = R_0 / v_0
    t_0 = kk * M_0 / (bb * c * R_0)
    t_d = np.sqrt(2.*t_0*t_h)
    
    tpGW   = At_0 + At_max

    Atl = (1+zr) * tpGW   
    Atd = (1+zr) * t_d
    
    
    R   = R_0 + v_0*At_max                
    Ld = Ld_A96(At_max,R_0,M_0,T_0,v_0)   
    Teff   = ( Ld / (4 * np.pi * R**2 * sigmaSB) )**(1/4)
    
    rnu =  SphCloudDiff(Teff,R,nu_fix*(1+zr), DL) / nuLnu_agn_fix
    
    At_cav = (1+zr) * Ats[0]
    At_HL  = (1+zr) * Ats[1]
    At_bo  = (1+zr) * Ats[2]
    At_esc = (1+zr) * At_max
    Atl    = (1+zr) * tpGW   
    Atd    = (1+zr) * t_d
    
    return At_cav, At_HL, At_bo, At_esc, Atl, Atd, rnu







def v_kick_comps(q, X1, th1, phi1, X2, th2, phi2):
    """
    This function retuns the thre components of the kick velocity
    as given by the fomulae of the paper of (using their eq. 12):
    Lousto et al. PRD 85, 084015 (2012) 
    which is the same used by Fragione & Loeb MNRAS 502,3879 (2021)
    out puts
    velocity components in cm s^{-1} in
    - two ortogonal in-plane directions (first two components), and
    - components aligned witht the binary orbital angular momentum L  (the "z" component)
    
    """
    
    ### The normalising coefficients are converted to cgs units
    
    A_m  = 1.2e4 * Km
    H_m  = 6.9e3 * Km 
    Bf   = -0.93
    V_11 = 3678 * Km
    V_A  = 2481 * Km 
    V_B  = 1793 * Km
    V_C  = 1507 * Km
    xxi_DEG = 145
    xxi = xxi_DEG * np.pi / 180
    
    
    #del_1 = np.random.uniform(0.0, 2.0*np.pi) 
    del_1 = np.pi/20
    
    etam = q/(1+q)**2
    
    X1_ll =  X1*np.cos(th1)
    X2_ll =  X2*np.cos(th2)
    
    ## in-plane components
    X1_Lx = X1 * np.cos(phi1)*np.sin(th1)
    X1_Ly = X1 * np.sin(phi1)*np.sin(th1)
    
    
    X2_Lx = X2 * np.cos(phi2)*np.sin(th2)
    X2_Ly = X2 * np.sin(phi2)*np.sin(th2)
    
    norm_X2L_qX1L = np.sqrt( (X2_Lx - q*X1_Lx)**2 + (X2_Ly - q*X1_Ly)**2 )
    tS_ll = 2.0/( 1.0 + q )**2 * ( X2_ll + q**2 * X1_ll )    #### we introduced the q**2 * X1_ll correction        
    
    hAx = X2_Lx -  q* X1_Lx 
    hAy = X2_Ly -  q* X1_Ly 
    norm_hA = np.sqrt(hAx**2 + hAy**2)
    
    del_A = np.arccos(hAx / norm_hA)
    
    
    v_m  = A_m *etam**2 * np.sqrt(1. - 4.*etam) * (1. + Bf*etam) 
    v_L  = H_m * etam**2 / (1.+ q) * ( X2_ll - q*X1_ll )
    v_ll = 16.0 * etam**2 / (1+q) * ( V_11 + V_A*tS_ll + V_B*tS_ll**2 + V_C*tS_ll**3 ) * norm_X2L_qX1L * np.cos(del_A - del_1)
    
    
    vk_x = v_m + v_L* np.cos(xxi)
    vk_y = v_L * np.sin(xxi) 
    vk_z = v_ll
    
    
    return vk_x, vk_y, vk_z
        



                        
def MM_corr(N_samples, pfix, arr_sol, prange, MM):

    ##fiducial parameters
    th_w = np.pi/4
    eta_w = 0.05
    eta_a = 0.1
    rnu_th = 0.25

    DL     = pfix["DL"]    
    M_SMBH = pfix["M_SMBH"]
    dotm   = pfix["mdot"]  
    nu_fix = pfix["nu_obs"]
    rnu_th = pfix["rnu_th"]
    
    m = M_SMBH/Msun
    Rg     = G*M_SMBH/c**2
    zr = z_at_value(WMAP9.luminosity_distance, (DL/Mpc)*u.Mpc).value
    
                        
    R_arr     = arr_sol["a"]
    H_arr     = arr_sol["H"]
    rho0_arr  = arr_sol["rho0"]
    cs_arr    = arr_sol["cs"]
                
    nu_agn_co = arr_sol["nu_co"]
    nuLnu_agn = arr_sol["nuLnu"]  
                        
                        
    nu_co = (1+zr)*nu_fix
    if( (np.log10(nu_co)<np.log10(np.min(nu_agn_co)) ) or  (np.log10(nu_co)>=np.log10(np.max(nu_agn_co)) )  ):
        print(" !!!  Requested frequency for nuLu is out of range of pre-calculated disc solution  !!!")
        #print("    lRmin,  lRmax,  laa :  ",np.log10(np.min(R_arr)), np.log10(np.max(R_arr)), np.log10(aa))
    
    for jj in range(len(nu_agn_co)-1):
        if( (nu_agn_co[jj]<nu_co) and (nu_co<=nu_agn_co[jj+1]) ):
            idx_nu_co = jj
            break
        
    nuLnu_agn_fix = np.sqrt(nuLnu_agn[idx_nu_co] * nuLnu_agn[idx_nu_co+1]) 

    agn_props = {}
    agn_props["nu_obs"] = nu_fix
    agn_props["nuLnu"]  = nuLnu_agn_fix
    
    # Random sampling
    m1   = np.random.uniform(*prange["m1"], N_samples)    
    qs   = np.random.uniform(*prange["q"], N_samples)
    X1s  = np.random.uniform(*prange["X1"], N_samples)
    X2s  = np.random.uniform(*prange["X2"], N_samples)
    th1s = np.random.uniform(*prange["th1"], N_samples)
    th2s = np.random.uniform(*prange["th2"], N_samples)
    ph1s = np.random.uniform(*prange["ph1"], N_samples)
    ph2s = np.random.uniform(*prange["ph2"], N_samples)
    lfas  = np.random.uniform(*prange["lfa"], N_samples)

    
    M1 = m1*Msun    
    M_BBHs =  (1+qs)*M1
    
    Xeffs = ( X1s * np.cos(th1s) + qs* X2s*np.cos(th2s) ) / ( 1.0 + qs )
    vk_x, vk_y, vk_z = v_kick_comps(qs, X1s, th1s, ph1s, X2s, th2s, ph2s)
    vks = np.sqrt( vk_x**2 + vk_y**2 + vk_z**2 )
    thks = np.arcsin( vk_z / vks )
    senses = np.sign(thks) 
    thks_abs = np.abs(thks)
    
    if(MM==0):
        ## thk_ws stads for "angle with sign"
        cols_BBH_DF =["M_BBH", "q","Xeff", "vk", "thk_ws"]
        BBH_DF = pd.DataFrame({
            "M_BBH" : M_BBHs,
            "q"     : qs,
            "Xeff"  : Xeffs,
            "vk"    : vks,
            "thk_ws": thks
                })
        return BBH_DF

    

    
    if(MM==1):
    
        MM_conf = []
        cols_MM_DF =["M_BBH", "q","Xeff", "vk", "thk", "sense", "Atl", "rnu"]
        
        Aprint = int(N_samples/10)
        print_at = 0
        for i in range(N_samples):
            
            if(i== print_at):
                print("    Calculating sample # %1.0e of %1.0e"%(i,N_samples))
                print_at = print_at + Aprint
            
            sense   = senses[i]
            fa      = 10**lfas[i]
            M_BBH   = M_BBHs[i]
            vk      = vks[i]
            th_k    = thks_abs[i]
            qr      = qs[i]
            Xeff    = Xeffs[i]
            
            
            aa = fa*Rg
            RHL = 2*G* M_BBH/vk**2
            r_cav = aa * (M_BBH/M_SMBH/3)**(1/3)
            
            if( (np.log10(aa)<np.log10(np.min(R_arr)) ) or  (np.log10(aa)>=np.log10(np.max(R_arr)) )  ):
                print(" !!!  radial point a is out of range of pre-calculated disc solution  !!!")
                print("    lRmin,  lRmax,  laa :  ",np.log10(np.min(R_arr)), np.log10(np.max(R_arr)), np.log10(aa))
            
            for ii in range(len(R_arr)-1):
                if( (R_arr[ii]<aa) and (aa<=R_arr[ii+1]) ):
                    idx_a = ii
                    break
            
            H = np.sqrt( H_arr[idx_a] * H_arr[idx_a+1] )
            rho0 =  np.sqrt( rho0_arr[idx_a] * rho0_arr[idx_a+1] )
            cs = np.sqrt( cs_arr[idx_a]  * cs_arr[idx_a+1] )
            agn_props["H"]    = H
            agn_props["rho0"] = rho0
            agn_props["cs"]   = cs
            
            if( (RHL<H) and ( (np.tan(th_k)*r_cav/H + np.sin(th_k)*RHL/H ) < 1.0) ):
        
                Atl, Atd, rnu = Ats_rnu_func(sense, DL, M_SMBH, dotm, fa, agn_props, M_BBH, vk, th_k, eta_w, eta_a, th_w)
                if(rnu>=rnu_th):
                    MM_conf.append( [M_BBH, qr, Xeff, vk, th_k, sense, Atl, rnu] )
                    
        MM_DF = pd.DataFrame(MM_conf, columns=cols_MM_DF)
        
        return  MM_DF
            




def MMDF_dotm_MS(MS, dotm, N_samp, prange, MM):

    pfix = {}
    pfix["DL"]     = 1600*Mpc
    pfix["M_SMBH"] = MS
    pfix["mdot"]   = dotm
    pfix["nu_obs"] = nu_g
    pfix["rnu_th"] = 0.25
    
    Rg = G*pfix["M_SMBH"]/c**2
    
    h5_file = "dataset_discs_comov.h5"
    disc_m = "SG03"
    arr_sol = {}
    
    with h5py.File(h5_file, "r") as cv:
        
        m    = pfix["M_SMBH"]/Msun
        dotm = pfix["mdot"]
        config = f"m_{m}_dotm_{dotm}"    
        arr_sol["a"]      =  cv[config][disc_m]["a"][:]
        arr_sol["H"]      =  cv[config][disc_m]["H"][:]
        arr_sol["rho0"]   =  cv[config][disc_m]["rho"][:]
        arr_sol["cs"]     =  cv[config][disc_m]["cs"][:]
        arr_sol["nu_co"]  =  cv[config]["host"]["nu_co"][:]
        arr_sol["nuLnu"]  =  cv[config]["host"]["nuLnu"][:]
        
    
    #prange = {}
    #prange["m1"]   = [5,80]
    #prange["q"]    = [0.05, 0.99]
    ##prange["X1"]   = [0.1, 0.95]
    #prange["X1"]   = [0.1, 0.95]
    ##prange["X2"]   = [0.1, 0.95]
    #prange["X2"]   = [0.1, 0.95]
    ##prange["th1"]  = [0.01, np.pi]    
    #prange["th1"]  = [0.01, 0.02]
    #prange["th2"]  = [0.01, np.pi]    
    ##prange["th2"]  = [0.01, 0.02]
    ##prange["th2"]  = [0.95* np.pi, np.pi]

    #prange["ph1"] = [0.0, 1.99*np.pi]
    #prange["ph2"] = [0.0, 1.99*np.pi]
    
    fa_max = max(arr_sol["a"])/Rg
    prange["lfa"]   = [np.log10(3e2), np.log10(fa_max)]
    print("############ fa_max = %1.3e"%(fa_max))
    
    DF = MM_corr(N_samp, pfix, arr_sol, prange, MM)
    
    return DF





















def teglon_lc_JRR_II(M_SMBHs0, M_BBHs0, zrs0, fas0, vks0,th_k_deg,th_0_deg):
    Params = {}
    discmod = "SG03"
    #S240413p -- Change
    Dmd = 526 * u.Mpc #+-101
    

    zmd = z_at_value(WMAP9.luminosity_distance, Dmd).value
    
    cpmd = [zmd, Dmd.value * Mpc]
    
    #Model Parameters
    Params["MS"]   =  [M_SMBHs0*Msun]
    Params["vk"]   =  [vks0*Km] 
    Params["fa"]   =  [fas0]
    Params["eta_w"] = [0.05]
    Params["eta_a"] = [0.1]
    Params["M_BBH"] = [M_BBHs0 * Msun]
    Params["cp"]   =  [cpmd]
    Params["dotm"] =  [0.05] #10**(-0.269)
    Params["thkD"] =  [th_k_deg]
    Params["thwD"] =  [th_0_deg]
    

    import random
    x = random.random()
    #randomly selecting the Flux Calculations:
    if x>0.5:
        #CalcFluxes_SGcalc(sense, nu_int, pas, mod) -- Using SG disk models
        tcurves_up, curves_up = CalcFluxes_SGcalc(1, nu_int, Params, discmod)
    else:
        tcurves_up, curves_up = CalcFluxes_SGcalc(-1, nu_int, Params, discmod)    
    
    tss_up, mags_g_up,mags_r_up,mags_i_up = FluxtoMag(Params, tcurves_up, curves_up)
    #tss_do, mags_g_do,mags_r_do,mags_i_do = FluxtoMag(Params, tcurves_do, curves_do)

    return tss_up['0 0 0'],mags_g_up['0 0 0'], mags_r_up['0 0 0'], mags_i_up['0 0 0']
        

def lightcurve_JRRII(M_SMBHs_range,M_BBHs_range,zrs_range,fas_range,vks_range,th_k_range,th_0_jet):
    start = time.time()
    # shutil.rmtree('/tf/astrodados/phelipedata/Follow-UP/BBH/JRR_II_25/JRR_II_data')  # Deletes the directory and all its contents
    # os.makedirs('/tf/astrodados/phelipedata/Follow-UP/BBH/JRR_II_25/JRR_II_data')   # Recreate the directory if neededataFrame to store the results
    df = pd.DataFrame(columns=['M_SMBHs', 'M_BBHs', 'zrs', 'fas', 'vks','th_k', 'tss', 'mags_g', 'mags_r',
                               'mags_i'])
    # Loop through parametr combinations
    for M_SMBHs0 in tqdm(M_SMBHs_range):
        for M_BBHs0 in M_BBHs_range:
            for zrs0 in zrs_range:
                for fas0 in fas_range:
                    for vks0 in vks_range:
                        for th_k0 in th_k_range:
                            tss,mags_g, mags_r, mags_i = teglon_lc_JRR_II(M_SMBHs0, M_BBHs0, zrs0, fas0, vks0,th_k_deg=th_k0,th_0_deg= th_0_jet)
                            #print('peak g-band Mag (apparent):',np.min(mags_g))
                            #TEGLON EXPECTS THE MAG TO BE ABSOLUTE MAGNITUDE:
                            #S240413p:
                            Dl_gw= 526*10**6*u.pc #pc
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
                            table.meta['MODEL'] =  f'Optical and UV flares from binary black hole mergers in active galactic nuclei - Juan Rodriguez-Ramirez'
                            table.meta['kick_velocity'] =  f'{vks0}'
                            table.meta['Mass_bh'] =  f'{M_BBHs0}'
                            table.meta['Mass_smbh'] =  f'{M_SMBHs0}'
                            table.meta['Rbh'] =  f'{float(fas0)}'
                            table.meta['th_k_deg'] =  f'{float(th_k0)}'
    
                            # Save the table in ECSV format
                            table.write(f'JRR_II_data/JRRII_{vks0}_{M_BBHs0}_{M_SMBHs0}_{fas0}_{th_k0}_output.dat', format='ascii.ecsv',overwrite=True)

    end = time.time()
    duration = (end - start)
    print("\n********* start DEBUG ***********")
    print("BBH `ComputeGRID` execution time: %s" % duration)
    print("********* end DEBUG ***********\n")
   

    return duration