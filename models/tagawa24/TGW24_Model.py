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
import seaborn as sns
from astropy.constants import h, c, k_B, G ,sigma_sb 
from astropy.table import Table
from astropy.visualization import quantity_support
from astropy.io import ascii    
import sys
import os

# Suppress all print statements
sys.stdout = open(os.devnull, 'w')


#Shakura Sunayev - Disk - EQUATIONS

def Hagn_SS(M_smbh,Mdot_smbh,R_bh):
    alpha = 0.1
    rswart = (2*G*M_smbh.to(u.kg)/c**2).to(u.pc) #rg is the Schwarzschild radius,
    #critical mass-flow 
    Mcrit = 2.22e-9 * M_smbh/u.yr
    #Introduce the following dimentionaless quantities:
    msmbh = M_smbh.to(u.solMass)/u.solMass
    mdotsmbh = Mdot_smbh/Mcrit
    #rg = 2.95e5 * msmbh * u.cm
    r_chapeu = R_bh.to(u.cm)/rswart
    f = (1-(3*rswart/R_bh.to(u.cm))**(1/2))
    #defining the regions:
    Rlimit = 18 * (alpha*msmbh)**(2/21) * (mdotsmbh)**(16/21) * rswart
    print('Rlimt_inner: ',Rlimit.to(u.pc))
    if R_bh.to(u.pc).value < Rlimit.to(u.pc).value:
        #calculating inner region:
        Hagnss = 5.5e4 * msmbh * mdotsmbh * f * u.cm
        print('AGN Disk Inner Region')
    elif R_bh.to(u.pc).value > Rlimit.to(u.pc).value:
        f = 1
        Rlimit_outer = 2.5e3 * mdotsmbh**(2/3) * rswart
        print('Rlimt outer: ',Rlimit_outer.to(u.pc))
        if R_bh.to(u.pc).value<Rlimit_outer.to(u.pc).value:
            #calculating middle region:
            Hagnss = 2.7e3 * (alpha)**(-1/10) * (msmbh)**(9/10) * (mdotsmbh)**(1/5) * (r_chapeu)**(21/20) * (f)**(1/5) * u.cm
            print('AGN Disk middle Region')
        if R_bh.to(u.pc).value>Rlimit_outer.to(u.pc).value:
            #calculating outer region:
            Hagnss = 1.5e3 * (alpha)**(-1/10) * (msmbh)**(9/10) * (mdotsmbh)**(3/20) * (r_chapeu)**(9/8) * (f)**(3/20) * u.cm
            print('AGN Disk outer Region')

    return Hagnss

def rhoagn_SS(M_smbh,Mdot_smbh,R_bh):
    alpha = 0.1
    #critical mass-flow 
    Mcrit = 2.22e-9 * M_smbh/u.yr
    #Introduce the following dimentionaless quantities:
    msmbh = M_smbh.to(u.solMass)/u.solMass
    mdotsmbh = Mdot_smbh/Mcrit
    #rg = 2.95e5 * msmbh * u.cm
    rswart = (2*G*M_smbh.to(u.kg)/c**2).to(u.cm)
    r_chapeu = R_bh.to(u.cm)/rswart
    f = (1-(3*rswart/R_bh.to(u.cm))**(1/2))
    #defining the regions:
    Rlimit = 18 * (alpha*msmbh)**(2/21) * (mdotsmbh)**(16/21) * rswart
    print('Rlimt_inner: ',Rlimit.to(u.pc))
    if R_bh.to(u.pc).value < Rlimit.to(u.pc).value:
        #calculating inner region:
        rhoagnss = 9e-4 * (alpha)**(-1) * (mdotsmbh)**(-2) *(msmbh)**(1) *  (r_chapeu)**(3/2) * (f)**(-2) * u.g/u.cm**3
        print('AGN Disk Inner Region')
    elif R_bh.to(u.pc).value > Rlimit.to(u.pc).value:
        f = 1
        Rlimit_outer = 2.5e3 * mdotsmbh**(2/3) * rswart
        print('Rlimt outer: ',Rlimit_outer.to(u.pc))
        if R_bh.to(u.pc).value<Rlimit_outer.to(u.pc).value:
            #calculating middle region:
            rhoagnss = 8.0 * (alpha)**(-7/10) * (mdotsmbh)**(2/5) *(msmbh)**(-7/10) *  (r_chapeu)**(-33/20) * (f)**(2/5) * u.g/u.cm**3
            print('AGN Disk middle Region')
        if R_bh.to(u.pc).value>Rlimit_outer.to(u.pc).value:
            #calculating outer region:
            rhoagnss =47 * (alpha)**(-7/10) * (mdotsmbh)**(11/20) * (msmbh)**(-7/10) * (r_chapeu)**(-15/8) * (f)**(11/20) * u.g/u.cm**3
            print('AGN Disk outer Region')

    return rhoagnss



#-------------------------------------------------------------------------------------------------------------------
#TAGAWA EQUATIONS:
def mdot_bhl(Hagn,rhoagn,R_bh,m_bh,M_smbh):
    fc = 10 #is a normalization constant (Tanigawa & Watanabe 2002)
    constant = 3e-4*(u.solMass/u.year)
    constant2 = (fc/10) * (Hagn.to(u.pc)/(0.003*u.pc)) * (R_bh.to(u.pc)/(1*u.pc))**(1/2)
    constant3 = (rhoagn/(4e-17*u.g/u.cm**3)) * (m_bh/(10*u.solMass))**(2/3) * (M_smbh/(1e6*u.solMass))**(-1/6)
    mdot_bhl = constant*constant2*constant3
    return mdot_bhl
    
#fbhl is a variable parameter from table 1 of tagawa... I will fix it to 30  (value most commom in the table of Tagawa) but it can vary from
def vej(Hagn,rhoagn,R_bh,m_bh,M_smbh,theta0):
    fcorr = 3
    #after fixing the fjetbhl to 30 the only possible value for facc is 6
    facc = 0.5
    tbre2 = (9/25)*(36/49)*(Hagn.to(u.cm)**2)*((fcorr**2/c**2))
    #calculating the beta_h
    constant0 = (1/tbre2) * ((c**2 *0.49*facc*mdot_bhl(Hagn,rhoagn,R_bh,m_bh,M_smbh).to(u.g/u.s))/(rhoagn * theta0**4 * c**5))
    
    beta_h = (constant0)**(1/3)
    
    #calculating the beta_c
    beta_c = beta_h*theta0

    #calculating the vej
    v_ej = beta_c*c.to(u.cm/u.s)
    #print(beta_c)
    return v_ej.to(u.m/u.s)

    
def Lsc(Hagn,rhoagn,theta0,tdiff,vej):
    fcorr = 3
    kej = 0.4*(u.cm**2/u.g)
    RDIFF = (tdiff * vej)
    RBO = (c*vej*tdiff**2 *(1/(kej*rhoagn)))**(1/3)
    EBO = (1/2)*(2*np.pi*(Hagn.to(u.cm)**3)*(fcorr**3)*(theta0**2)*(rhoagn))*(vej**2/c**2)*c**2
    
    Lsc_c0= (EBO*RBO)/(RDIFF*tdiff)
    
    return Lsc_c0

    
def t_diff(Hagn,rhoagn,theta0,vej):
    kej = 0.4*(u.cm**2/u.g)
    fcorr = 3
    constante = (kej/(4*np.pi*c*vej.to(u.cm/u.s)))*(2*np.pi*(Hagn.to(u.cm)**3)*(fcorr**3)*(theta0**2)*(rhoagn))
    
    td = (constante)**(1/2)

    return td

    
def t_pl(rhoagn,vej):
    '''
    the duration of emission from a breakout shell in the cocoon
    '''
    kej = 0.4*(u.cm**2/u.g)
    betac = vej/c
    const = betac**2 * c.to(u.cm/u.s) * kej * rhoagn
    
    t_pl = 1/const
    
    return t_pl

    
def t_sph(rhoagn,vej, tdiff):
    '''
     is the transition between the
     planar and spherical geometries of the breakout shell
    '''
    kej = 0.4*(u.cm**2/u.g)
    fcorr = 3
    betac = vej/c
    #RBO
    rbo= ((c.to(u.cm/u.s)*vej*tdiff.to(u.s)**2)/(kej*rhoagn))**(1/3)
    t_sph = rbo/vej
    return t_sph


def t_break(Hagn,theta0,vej):
    fcorr = 3
    betac = vej/c
    bh = betac/theta0
    bfs = (7/6)*bh
    tbr = (3/5)*(Hagn*fcorr)/(bfs*c)
    return tbr.to(u.s)
    

def t_dyn(Hagn,vej):

    return Hagn/vej

def R_diff(tdiff,vej):

    return tdiff*vej


def temperature_bb(R_bh,m_bh,M_smbh,Mdot_smbh,theta0):
    '''
     temperature evolves as
    '''



    
    total_points = 1000*10
    kej = 0.4 *(u.cm**2/u.g)
    fcorr = 3
    #constraining our analysis to events in less than 300 days
    temperature = np.zeros(total_points)
    luminosity_tagawa = np.zeros(total_points)
   

    #time = timeday*86400 #days to second
    #-----------------------SHAKURA MODEL + ASSUMPTIONS--------------------------
    
    Hagn = Hagn_SS(M_smbh,Mdot_smbh,R_bh).to(u.cm)
    rhoagn = rhoagn_SS(M_smbh,Mdot_smbh,R_bh)

    
    print(f'Hagn: {Hagn.to(u.pc)}')
    print(f'Density agn: {rhoagn}')
    print(f'Inflow Rate SMBH Mdot_smbh: {Mdot_smbh}')
    print('hagn (Hagn/Rbh):',Hagn.to(u.pc)/R_bh.to(u.pc))
    vej0 = vej(Hagn,rhoagn,R_bh,m_bh,M_smbh,theta0).to(u.cm/u.s)
    tdiff0 = t_diff(Hagn,rhoagn,theta0,vej0).to(u.s)
    
    Rdiff = R_diff(tdiff0,vej0)
    tej = c/vej0
    Lsc0 = Lsc(Hagn,rhoagn,theta0,tdiff0,vej0)

    a0 = (4*sigma_sb)/(c)
    c0 = c.to(u.cm/u.s)
    t4 = (Lsc0*tej)/(4*np.pi*(Rdiff**2)*c0*a0)
    Temperature0 = (t4**(1/4)).to(u.K)
    #------------------------------------------------------------------------------
     # Constants
    Tdiff = tdiff0.value
    t_jump_low = Tdiff  - 0.5e6
    t_jump_high = Tdiff + 0.4e7
    
    # Time scales
    t_early = 1e5  # Time until which points are dense
    t_total = 1e8  # Total time range
    
    # First set: more points in the early times
    early_times = np.linspace(0.001, t_early, 7000)
    
    # Second set: sparser points in the later times
    later_times = np.linspace(t_early + 1, t_total, 3000)
    
    # Combine both early and later times
    time = np.concatenate((early_times, later_times))
    time = logarithmic_sampling(0.01, 10**8, 10000)
    
    # #JUMPING THE TIME AROUND TDIFF!
    # for i in range(len(time)):
    #     if (time[i]>t_jump_low)&(time[i] < t_jump_high):
    #         #print('Time near tdiff')
    #         time[i] = t_jump_high
    

    #-----------------------------------------------------------
    t_dyn0 = t_dyn(Hagn,vej0).to(u.s).value
    t_pl0 = t_pl(rhoagn,vej0).to(u.s).value
    t_sph0=t_sph(rhoagn,vej0, tdiff0).to(u.s).value
    t_diff0=t_diff(Hagn,rhoagn,theta0,vej0).to(u.s).value
    t_break0 = t_break(Hagn,theta0,vej0).to(u.s).value
    a = 4*sigma_sb/c #radiation constant
    #---------------------------------------------------------------------------------------
    print('Time delay (Tbreak):',t_break(Hagn,theta0,vej0).to(u.day))
    print('Time planar (Tpl):',t_pl(rhoagn,vej0).to(u.day) )
    print('Time spherical (Tsph):',t_sph(rhoagn,vej0, tdiff0).to(u.day))
    print('Time diff (Tdiff):',t_diff(Hagn,rhoagn,theta0,vej0).to(u.day))
    print('#'*90)
     #---------------------------------------------------------------------------------------
    print('Time delay (Tbreak) sec:',t_break(Hagn,theta0,vej0).to(u.s) )
    print('Time planar (Tpl) sec:',t_pl(rhoagn,vej0).to(u.s) )
    print('Time spherical (Tsph) sec:',t_sph(rhoagn,vej0, tdiff0).to(u.s) )
    print('Time diff (Tdiff) sec:',t_diff(Hagn,rhoagn,theta0,vej0).to(u.s) )
    print('#'*90)
    print('Calculating the Temperature over time')
    #---------------------------------------------------------------------------------------
    RDIFF = (t_diff(Hagn,rhoagn,theta0,vej0).to(u.s) * vej0)
    RBO = (c*vej0*tdiff0**2 *(1/(kej*rhoagn)))**(1/3)
    EBO = (1/2)*(2*np.pi*(Hagn.to(u.cm)**3)*(fcorr**3)*(theta0**2)*(rhoagn))*(vej0**2/c**2)*c**2
    print('Velocity ejecta:',vej0.to(u.m/u.s))
    print('Beta_c:',vej0.to(u.m/u.s)/c.to(u.m/u.s))
    luminosity0 = (EBO.to(u.erg))/t_dyn(Hagn,vej0).to(u.s)
    
    n= -0.038
    #nt = -0.6
    nt=- 0.338

    
    
    for i in range(len(time)):
        tempo = time[i]
        if tempo<0.0:
            print('Starting phase')
            temperature[i] = 0 
            luminosity_tagawa[i] = 0
            
        if (tempo>=0) & (tempo<=t_pl0):
            print('emission from a breakout shell in the cocoon')
            
            temperature[i] = Tbb0(rhoagn,vej0).to(u.K).value
            luminosity_tagawa[i] = luminosity0.value
            print(temperature[i])
            print(luminosity_tagawa[i])
        
        if (tempo>=t_pl0) & (tempo<=t_sph0):
            print('Breakout emission in the planar phase (before the shocked gas doubles its radius by expansion) ')
            temperature[i] = Tbb0(rhoagn,vej0).to(u.K).value * (tempo/t_pl0)**((-2/3)*((9*n+5)/(17*n+9)))
            #print(Tbb0(rhoagn,a,betac).to(u.K).value * (tempo/t_pl0)**((-2/3)*((9*n+5)/(17*n+9))))
            print(temperature[i])

            luminosity_tagawa[i] = (luminosity0.value)*(tempo/t_pl0)**(-4/3)
            
            
        if (tempo>=t_sph0) & (tempo<t_diff0):
            print('Breakout emission in the spherical phase (after the shocked gas doubles and before the shock cooling emission phase) ')
            temperature[i] = (Tbb0(rhoagn,vej0).to(u.K).value)*(t_sph0/t_pl0)**((-2/3)*((9*n+5)/(17*n+9))) * (tempo/t_sph0)**(nt)
            print(f'Temperature: {temperature[i]}')
            luminosity_tagawa[i] = (luminosity0.value)*(t_sph0/t_pl0)**(-4/3) * (tempo/t_sph0)**(-1*(((2.28*n)-2)/(3*(1.19*n+1))))
            print(f'luminosity: {luminosity_tagawa[i]}')
            print(f'Tempo: {tempo}')
        
        if tempo>=t_diff0:
            print('shock cooling emission phase-----------------------------------------------------------------------------------------')
            #temperature[i] = Tbb(kej,Hagn,rhoagn,theta0,fcorr,betac, a,R_bh).to(u.K).value * (((tempo**2)/(t_diff0**2)) - 1)**(1/2)
            temperature[i] = (Tbb(Hagn,rhoagn,R_bh,m_bh,M_smbh,theta0).to(u.K).value) * ((tempo**2/t_diff0**2) - 1)**(-1/2) #* 1e-5
            
            print(f'Temperature: {temperature[i]}')
            luminosity_tagawa[i] = (luminosity0.value)*(t_dyn0/t_diff0)*(RBO/RDIFF)*np.exp((-1/2)*((tempo**2/(t_diff0**2))-1))
            print(f'luminosity: {luminosity_tagawa[i]}')
            print(f'Tempo:{tempo}')
            
    
    return temperature, time, luminosity_tagawa, t_pl0,t_sph0,t_diff0,t_break0


def plancks_law(wavelength, temperature):
    from astropy.constants import h, c, k_B, G
    """
    Calculate the spectral radiance of a black body at a given temperature and wavelength.
    
    Parameters:
    wavelength: Wavelength in Angstrom
    temperature: Temperature in Kelvin
    
    Returns:
    Spectral radiance in ergs/s/cm**2/A
    """
    wavelength = wavelength * u.m
    temperature = temperature.to(u.K)
    #solid_angle_integration = 4*np.pi
    spectral_radiance = (2 * h * c**2 / wavelength**5) *1/ (np.exp((h * c) / (wavelength * k_B * temperature)) - 1)
    return spectral_radiance

def Tbb(Hagn,rhoagn,R_bh,m_bh,M_smbh,theta0):
    '''
    NEW 30/07/24
    The blackbody temperature of the shock cooling radiation
    a is the radiation constant
    
    
    using tau = c/vej
    
    '''
    a0 = (4*sigma_sb)/(c)
    c0 = c.to(u.cm/u.s)

    vej0 = vej(Hagn,rhoagn,R_bh,m_bh,M_smbh,theta0).to(u.cm/u.s)
    tdiff0 = t_diff(Hagn,rhoagn,theta0,vej0).to(u.s)
    
    Rdiff = R_diff(tdiff0,vej0)
    tej = c/vej0
    Lsc0 = Lsc(Hagn,rhoagn,theta0,tdiff0,vej0)

    a0 = (4*sigma_sb)/(c)
    c0 = c.to(u.cm/u.s)
    t4 = (Lsc0*tej)/(4*np.pi*(Rdiff**2)*c0*a0)
    Temperature0 = (t4**(1/4)).to(u.K)
    return Temperature0
    
def Tbb0(rhoagn,vej):
    '''
     black body temperature of the breakout shell
    '''
    betac = vej/c
    a0 = (4*sigma_sb)/(c)
    
    Tbb0 = ((7*rhoagn*betac**2 *(c.to(u.cm/u.s))**2)/(2*a0))**(1/4)
    
    return Tbb0.to(u.K)

# Constants
b = 2.897e-3  # Wien's displacement constant in m*K

def classify_wavelength(wavelength_angstroms):
    """
    Classify the wavelength into different categories of the electromagnetic spectrum.
    
    Parameters:
    wavelength_angstroms (float): Wavelength in angstroms.
    
    Returns:
    str: The type of electromagnetic radiation.
    """
    if wavelength_angstroms < 1e-2:
        return "Gamma Rays"
    elif 1e-2 <= wavelength_angstroms < 10:
        return "X-Rays"
    elif 10 <= wavelength_angstroms < 4000:
        return "Ultraviolet"
    elif 4000 <= wavelength_angstroms < 7000:
        return "Optical (Visible)"
    elif 7000 <= wavelength_angstroms < 10000:
        return "Near Infrared (NIR)"
    elif 10000 <= wavelength_angstroms < 1e7:
        return "Infrared"
    elif 1e7 <= wavelength_angstroms < 1e9:
        return "Microwave"
    else:
        return "Radio Waves"

def peak_wavelength(T):
    """
    Calculate the peak wavelength for a given temperature T using Wien's displacement law
    and classify the type of radiation.

    Parameters:
    T (float): Temperature in Kelvin

    Returns:
    float: Peak wavelength in angstroms
    str: The type of electromagnetic radiation
    """
    # Calculate the peak wavelength in meters
    lambda_peak_meters = b / T
    
    # Convert meters to angstroms (1 meter = 10^10 angstroms)
    lambda_peak_angstroms = lambda_peak_meters * 1e10
    
    # Classify the wavelength
    classification = classify_wavelength(lambda_peak_angstroms)
    
    return lambda_peak_angstroms, classification

import numpy as np

def logarithmic_sampling(start, end, num_points):
  """
  Generates a logarithmically spaced array.

  Args:
    start: The starting value.
    end: The ending value.
    num_points: The number of points to generate.

  Returns:
    A logarithmically spaced array.
  """

  return np.logspace(np.log10(start), np.log10(end), num_points)


def expected_Mdot_smbh(M_smbh,Rbh,Hagn,rhoagn):
    alpha=0.1
    fcons = 1
    nrad = 0.1
    omega = (G*M_smbh.to(u.kg)/Rbh**3)**(1/2)
    constante = fcons*4*np.pi*(Hagn**3)*(rhoagn)*omega*alpha
    Mdotsmbh = constante
    return Mdotsmbh



# --------------------------------------------------------------------------------------------------------------------------------------------
#----------------------FIXED VALUES-------------------------------------
kej_test = 0.4 *(u.cm**2/u.g) #cm**2/g correto

theta0_test = 0.2 #correto

#--------------------------PLANK EQUATIONS------------------------------------
def flux_to_ABmag(Flux_density_band):

    M_band =  -2.5 * np.log10(Flux_density_band / (3631 * u.Jy))   
    return M_band
    
def planck_law_nu(nu, temperature):
    """Calculate Planck's law (spectral radiance) for a given wavelength and temperature."""
    numerator = (2 *np.pi* h * nu**3)/c**2
    denominator = np.exp((h * nu) / (k_B * temperature)) - 1
    return (numerator / denominator).to(u.W / (u.m**2 * u.Hz))

#-------------------------Outer region: 𝑃 = 𝑃gas, 𝜅 = 𝜅𝑓 𝑓 (free-free opacity)----------------------------------------
def juan_H_SS(M_smbh,Mdot_smbh,R_bh):
    #using the book -- accreation power in astrophysics
    alpha =0.1
    rswart = (2*G*M_smbh.to(u.kg)/c**2).to(u.cm)
    Rin = 3*rswart
    dotM16 = Mdot_smbh.to(u.g/u.s) /(1e16*u.g/u.s)
    m1     = M_smbh.to(u.solMass)/(1*u.solMass)
    R10    = R_bh.to(u.cm)/(1e10*u.cm)
    f      = ( 1 - (Rin/R_bh)**(1/2) )**(1/4)
    return  1.7e8 * alpha**(-1/10) * dotM16**(3/20) * m1**(-3/8) * R10**(9/8) * f**(3/5) *u.cm


def juan_rho_SS(M_smbh,Mdot_smbh,R_bh):
  #using the book --  accreation power in astrophysics
    alpha =0.1
    rswart = (2*G*M_smbh.to(u.kg)/c**2).to(u.cm)
    Rin = 3*rswart
    dotM16 = Mdot_smbh.to(u.g/u.s) /(1e16*u.g/u.s)
    m1     = M_smbh.to(u.solMass)/(1*u.solMass)
    R10    = R_bh.to(u.cm)/(1e10*u.cm)
    f      = ( 1 - (Rin/R_bh)**(1/2) )**(1/4)
 
    return 3.1e-8 * alpha**(-7/10) * dotM16**(11/20) * m1**(5/8) * R10**(-15/8) * f**(11/5) *u.g/u.cm**3
    
def temperature_unperturbed_agndisk(M_smbh, mdot_smbh, r_bh):
    '''
    Calculate the temperature of an unperturbed AGN disk.
    
    Parameters:
    M_smbh: Mass of the supermassive black hole in solar masses
    mdot_smbh: Accretion rate in Eddington units [0.01-0.1]
    r_bh: Radius of the black hole in gravitational radii

    Returns:
    Temp: Temperature in Kelvin
    '''
    Mdotedd = 1  # Eddington accretion rate [arbitrary unit]
    Tmax = 6e5 * (M_smbh /(u.solMass* 10**8))**(1 / 4) * (mdot_smbh / 1 * Mdotedd)**(1 / 4)
    Temp = Tmax * r_bh**(-3 / 4)
    return Temp*u.K

#--------------------------------------------------------------------------------------------------------------------------

# Distance from the GW event 1467.0 Mpc
# Redshift GW 0.2824626593813402
def lightcurve_tgw24_model(M_smbh,Mdot_smbh,R_bh, m_bh,theta0):

    Dl_gw= 1467*10**6*u.pc #pc
    z_gw = 0.2824626593813402

    mbh_test = m_bh*u.solMass 
    
    M_smbh_test = M_smbh*u.solMass
    
    R_bh_test = R_bh*u.pc #ALWAYS IN PARSEC
    
    
    Mdot_ed = 1.39e18*(M_smbh_test/u.solMass)*(u.g/u.s) #from JRR-I 23 paper
    
    Mdot_smbh_test = (Mdot_smbh)*Mdot_ed.to(u.solMass/u.yr)

    theta0_test = theta0


    temperature_tagawa0, time_tagawa, luminosity_tagawa0,t_pl_infer,t_sph_infer,t_diff_infer,t_break_infer = temperature_bb(R_bh_test,mbh_test,M_smbh_test,Mdot_smbh_test,theta0_test)

    # Load LSST filters
    filter_g = speclite.filters.load_filters('lsst2023-g')
    filter_r = speclite.filters.load_filters('lsst2023-r')
    filter_i = speclite.filters.load_filters('lsst2023-u')
    
    mag_g_final=[]
    mag_r_final=[]
    mag_i_final=[]

    
    Hagn_test = Hagn_SS(M_smbh_test,Mdot_smbh_test,R_bh_test).to(u.cm)
    rhoagn_test = rhoagn_SS(M_smbh_test,Mdot_smbh_test,R_bh_test)

    vej0 = vej(Hagn_test,rhoagn_test,R_bh_test,mbh_test,M_smbh_test,theta0_test).to(u.cm/u.s)
    tdiff0 = t_diff(Hagn_test,rhoagn_test,theta0_test,vej0).to(u.s)
    RDIFF = (tdiff0 * vej0)
    RBO = (c*vej0*tdiff0**2 *(1/(kej_test*rhoagn_test)))**(1/3)
    
    #light curve only after t_sph
    mask = time_tagawa>t_sph_infer
    temperature_tagawa1 = temperature_tagawa0[mask]
    time_tagawa1 = time_tagawa[mask]
    luminosity_tagawa1 = luminosity_tagawa0[mask]
    temperature_effective = [] 

    
    # Define a range of wavelengths (in meters)
    wavelengths = np.linspace(10/10**10, 20000/10**10, 100000) 
    wavelengths_ang = wavelengths*10**10
    #define a range of frequency in Hz
    fg=6.29e14 *u.Hz
    
    fr= 4.82e14*u.Hz
    
    fi=3.98e14*u.Hz
    #fi = ((c.to(u.nm/u.s).value)/260)*u.Hz
    fz = 3.45e14*u.Hz 
    
    fNUV = 1.30e15*u.Hz
    
    print('#'*100)
    print('Breakout Radius Rbo: ',RBO.to(u.pc))
    print('Diffusion Radius Rdiff: ',RDIFF.to(u.pc))
    print('#'*100)
    temperature_effective = []
    
    for i in range(len(temperature_tagawa1)):
        #condition only valid for TEmperature but now I'm using the luminosity
        # if time_tagawa1[i]<tdiff0.value:
        #     raio_emitting = RBO.to(u.cm)
        # else:
        #     raio_emitting = RDIFF.to(u.cm)
        ################################################################################################
        raio_emitting = RDIFF.to(u.cm)
        area_emission = 4*np.pi*raio_emitting**2    
        ################################################################################################
        #The tempeature is now given by the luminosity by calculating the Teff - STEFAN BOLTZMAN LAW
        L = luminosity_tagawa1[i]*u.erg/u.s
        Teff = (L/(4*np.pi*raio_emitting**2 * sigma_sb.to(u.erg/u.s/u.cm**2/u.K**4)))**(1/4)
        temperature_effective.append(Teff.value)
        T = temperature_tagawa1[i]  # Temperature in Kelvin
        ################################################################################################
        wavelengt, classification = peak_wavelength(T)
        print('~'*100)
        print(f"The peak wavelength for a temperature of {T} K is {wavelengt:.2f} angstroms.")
        print(f"This wavelength falls into the category: {classification}.")
        wavelengt, classification = peak_wavelength(Teff.value)
        print(f"Effective The peak wavelength for a temperature of {Teff}  is {wavelengt:.2f} angstroms.")
        print(f"Effective This wavelength falls into the category: {classification}.")
        print('-'*100)  
        #temperature = temperature_tagawa1[i]*u.K
        temperature = Teff
        temperature_effective.append(Teff.value)
        #>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>
        
        #spectral_radiance = plancks_law(wavelengths, temperature).to(u.erg/(u.s*u.cm**3))
        #original using wavelength:
        spectral_radiance = plancks_law(wavelengths, temperature).to(u.erg/(u.s*u.cm**3))
        
        print('Spectral Radiance:',spectral_radiance[17000])
        #Convert spectral radiance to observed frame using luminosity distance -- MAGNITUDE APPARENT
        spectral_radiance_obs = (spectral_radiance * area_emission) / (4 * np.pi * (Dl_gw.to(u.cm))**2)
    
        print('Spectral Radiance OBS:',spectral_radiance_obs[17000])
        # Convert spectral radiance to flux density in erg/s/cm^2/Å
        flux_density = spectral_radiance_obs.to(u.erg / (u.s * u.cm**2 * u.AA))
        
        print('flux_density OBS:',flux_density[17000])
        #UPDATE SKIPPING Z CORRECTIONS
        flux_density_erg_obs = flux_density / (1 + z_gw)
        wavelengths_obs = wavelengths_ang * (1 + z_gw) * u.AA
    
    
        # Apply dust extinction due to the intergalactic medium
        #flux_density_erg_obs = apply(extinction.fm07(wavelengths_obs, 1), flux_density_erg_obs)
    
        # Calculate magnitudes in different filters
        mag_g = filter_g.get_ab_magnitudes(flux_density_erg_obs, wavelengths_obs).as_array()
        mag_r = filter_r.get_ab_magnitudes(flux_density_erg_obs, wavelengths_obs).as_array()
        mag_i = filter_i.get_ab_magnitudes(flux_density_erg_obs, wavelengths_obs).as_array()
        
    
        mag_g_final.append(mag_g[0][0])
        mag_r_final.append(mag_r[0][0])
        mag_i_final.append(mag_i[0][0])
        print('Magnitude:', mag_g[0][0])

    mag_g_final=np.array(mag_g_final) 
    mag_r_final=np.array(mag_r_final)
    mag_i_final=np.array(mag_i_final)     
    #tss,mags_g, mags_r, mags_i  
    #background emission:
    raio_grav = 2*G*M_smbh_test/c**2
    r_bh = R_bh_test / raio_grav.to(u.pc)
    
    T_agn  = temperature_unperturbed_agndisk(M_smbh =M_smbh_test , mdot_smbh=Mdot_smbh, r_bh= r_bh)
    agn_base_spectral_radiance = plancks_law(wavelengths, T_agn)
    agn_base_r_em = r_bh*raio_grav.to(u.cm)
    agn_base_area_emission = 4 * np.pi *(agn_base_r_em)**2
    agn_base_spectral_radiance_obs = (agn_base_spectral_radiance * agn_base_area_emission) / (4 * np.pi * (Dl_gw.to(u.cm))**2)
    agn_base_flux_density = agn_base_spectral_radiance_obs.to(u.erg / (u.s * u.cm**2 * u.AA))
    agn_base_flux_density_erg_obs = agn_base_flux_density / (1 + z_gw)
    wavelengths_obs = wavelengths_ang * (1 + z_gw) * u.AA
    agn_base_mag_g = filter_g.get_ab_magnitudes(agn_base_flux_density_erg_obs, wavelengths_obs).as_array()
    agn_base_mag_r = filter_r.get_ab_magnitudes(agn_base_flux_density_erg_obs, wavelengths_obs).as_array()
    agn_base_mag_i = filter_i.get_ab_magnitudes(agn_base_flux_density_erg_obs, wavelengths_obs).as_array()
    agn_base_emissiong = agn_base_mag_g[0][0]
    agn_base_emissionr = agn_base_mag_r[0][0]
    agn_base_emissioni = agn_base_mag_i[0][0]
    #Agn brighter than the flare -- set to nan
    if np.min(agn_base_emissiong) < np.min(mag_g_final):
        mag_g_final = np.ones(len(mag_g_final))*np.nan
        mag_r_final = np.ones(len(mag_r_final))*np.nan
        mag_i_final = np.ones(len(mag_i_final))*np.nan
    else:
        maskagn = mag_g_final>agn_base_emissiong
        # mag_g_final[maskagn] = agn_base_emission
        # mag_r_final[maskagn] = agn_base_emission
        # mag_i_final[maskagn] = agn_base_emission
        #for teglon only
        mag_g_final[maskagn] = np.nan
        mag_r_final[maskagn] = np.nan
        mag_i_final[maskagn] = np.nan
    time_final = time_tagawa1/86400
    #filling the values with the AGN base emission:
    first_time,last_time = time_final[0],time_final[-1]
    # if first_time> 400:
    #     #flare starting after 400days

    
    if last_time < 400:
        #if the last time is less than 400 it auto completes with a non detectable background as if the SMBH were brighter than the...
        #... Flare so we place the mag as 30.03 because that means its not observable
        time_fill_2 = np.arange(last_time + 1, 401, 1.0, dtype=np.float64)
        mag_fill_2 = np.full(len(time_fill_2), np.nan, dtype=np.float64)
    else:
        time_fill_2 = np.array([], dtype=np.float64)
        mag_fill_2 = np.array([], dtype=np.float64)
    
    time_fill_1 = np.arange(0, first_time-0.5, 1.0, dtype=np.float64)
    mag_fill_1 = np.full(len(time_fill_1), np.nan, dtype=np.float64)

    time_final  = np.concatenate((time_fill_1,time_final ,time_fill_2), axis=0)
    mag_g_final  = np.concatenate((mag_fill_1,mag_g_final ,mag_fill_2), axis=0)
    mag_r_final = np.concatenate((mag_fill_1,mag_r_final,mag_fill_2), axis=0)
    mag_i_final = np.concatenate((mag_fill_1,mag_i_final,mag_fill_2), axis=0)
    #we only want the emission up to 400 days -- Teglons
    mask_time = time_final<400
    
    return time_final[mask_time], mag_g_final[mask_time], mag_r_final[mask_time],mag_i_final[mask_time]



def teglon_light_curve_tgw24_bbhmodel(M_SMBHs_range,M_BBHs_range,zrs_range,R_bh_range,M_dot_SMBH_range,th_0_range):
    import time
    import shutil
    start = time.time()
    #astrodados/phelipedata/Follow-UP/BBH/Juan_Model_published/S231206cc_JUAN_onecocoon_model.py
    shutil.rmtree('/tf/astrodados/phelipedata/Follow-UP/BBH/Tagawa_Model/TGW24_data')  # Deletes the directory and all its contents
    os.makedirs('/tf/astrodados/phelipedata/Follow-UP/BBH/Tagawa_Model/TGW24_data')   # Recreate the directory if neededataFrame to store the results
    # df = pd.DataFrame(columns=['M_SMBHs', 'M_BBHs', 'zrs', 'R_bh', 'M_dot_SMBH','th_0', 'tss', 'mags_g', 'mags_r',
    #                            'mags_i'])
    # Loop through parameter combinations
    for M_SMBHs0 in M_SMBHs_range:
        for M_BBHs0 in M_BBHs_range:
            for M_dot_SMBH0 in M_dot_SMBH_range:
                for R_bh0 in R_bh_range:
                    for zrs0 in zrs_range:
                        for th_00 in th_0_range:
                            tss,mags_g, mags_r, mags_i = lightcurve_tgw24_model(M_smbh =M_SMBHs0 ,Mdot_smbh = M_dot_SMBH0,R_bh = R_bh0, m_bh =M_BBHs0 ,theta0 = th_00)
                            
                            #TEGLON EXPECTS THE MAG TO BE ABSOLUTE MAGNITUDE:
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
                            
                            
                            comments = f"[M_dot_SMBH = {M_dot_SMBH0},Mbh = {M_BBHs0}, Msmbh = {M_SMBHs0}, R_bh = {R_bh0}, th_0_deg = {th_00}, app_mag_peak = {np.min(mags_g)}]"
                            table.meta['comment'] = comments
                            table.meta['MODEL'] =  f'Shock Cooling and Breakout Emission for Optical Flares Associated with Gravitationalwave Events - Hiromichi Tagawa 2024'
                            table.meta['M_dot_SMBH'] =  f'{M_dot_SMBH0}'
                            table.meta['Mass_bh'] =  f'{M_BBHs0}'
                            table.meta['Mass_smbh'] =  f'{M_SMBHs0}'
                            table.meta['Rbh'] =  f'{float(R_bh0)}'
                            table.meta['th_0_deg'] =  f'{float(th_00)}'
    
                            # Save the table in ECSV format
                            table.write(f'TGW24_data/TGW24_{M_dot_SMBH0}_{M_BBHs0}_{M_SMBHs0}_{R_bh0}_{th_00}_output.dat', format='ascii.ecsv',overwrite=True)

    end = time.time()
    duration = (end - start)/60
    print("\n********* start DEBUG ***********")
    print("BBH TGW24 `ComputeGRID` execution time: %s" % duration)
    print("********* end DEBUG ***********\n")
   

    return duration









