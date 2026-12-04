import pickle
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
import astropy.units as u
import astropy.cosmology.units as cu
#bibliotecas de extinção
import extinction
from extinction import ccm89, apply
from astropy.cosmology import WMAP9, z_at_value
import speclite.filters
import numpy as np
import os
from astropy.cosmology import Planck18
from astropy.constants import h, c, k_B, G
from astropy.table import Table
from astropy.visualization import quantity_support
from astropy.io import ascii
import numpy as np
import astropy.units as u
Dmd = 1467 * u.Mpc
zmd = z_at_value(WMAP9.luminosity_distance, Dmd).value
print(f'Distance GW event {Dmd} -- Redshift: {zmd}')
def Hagn_SS(M_smbh,Mdot_smbh,R_bh):
    
    M_smbh =M_smbh*u.solMass
    R_g =  G*M_smbh.to(u.kg)/c**2 
    
    R_bh = R_bh*R_g.to(u.pc)
    
    Mdot_ed = 1.39e18*(M_smbh/u.solMass)*(u.g/u.s) #from JRR-I 23 paper
    Mdot_smbh = (Mdot_smbh)*Mdot_ed.to(u.solMass/u.yr)
    
    alpha = 0.1
    rswart = (2*G*M_smbh.to(u.kg)/c**2).to(u.cm) #rg is the Schwarzschild radius,
    #critical mass-flow 
    Mcrit = 2.22e-9 * M_smbh/u.yr
    #Introduce the following dimentionaless quantities:
    msmbh = M_smbh.to(u.solMass)/u.solMass
    mdotsmbh = Mdot_smbh/Mcrit
    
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
            print(msmbh,mdotsmbh,r_chapeu,f)
            print('AGN Disk middle Region')
        if R_bh.to(u.pc).value>Rlimit_outer.to(u.pc).value:
            #calculating outer region:
            Hagnss = 1.5e3 * (alpha)**(-1/10) * (msmbh)**(9/10) * (mdotsmbh)**(3/20) * (r_chapeu)**(9/8) * (f)**(3/20) * u.cm
            print('AGN Disk outer Region')

    return Hagnss.to(u.cm)/R_g.to(u.cm)

def rhoagn_SS(M_smbh,Mdot_smbh,R_bh):
    M_smbh =M_smbh*u.solMass
    R_g =  G*M_smbh.to(u.kg)/c**2 
    R_bh = R_bh*R_g.to(u.pc)

    Mdot_ed = 1.39e18*(M_smbh/u.solMass)*(u.g/u.s) #from JRR-I 23 paper
    
    Mdot_smbh = (Mdot_smbh)*Mdot_ed.to(u.solMass/u.yr)

    
    alpha = 0.1
    #critical mass-flow 
    Mcrit = 2.22e-9 * M_smbh/u.yr
    #Introduce the following dimentionaless quantities:
    msmbh = M_smbh.to(u.solMass)/u.solMass
    mdotsmbh = Mdot_smbh/Mcrit
    #rg = 2.95e5 * msmbh * u.cm
    rswart = (2*G*M_smbh.to(u.kg)/c**2).to(u.cm)
    r_chapeu = R_bh.to(u.cm)/rswart.to(u.cm)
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

    return rhoagnss.to(u.g/u.cm**3)

def energy_kick(v_kick, M_hill):
    '''
    Calculate the energy kick from a given velocity and hill mass.
    
    Parameters:
    v_kick: Velocity kick in km/s 
    M_hill: Mass of the hill sphere in solar masses

    Returns:
    energy: Energy in ergs
    '''
    #energy = 1e47 * (M_hill)*((v_kick)/((10**2)*u.km/u.s))
    energy = (1/2) * M_hill * v_kick**2
    return energy.to(u.erg)

def energy_kick_graham2020(v_kick, M_bh,rho):
    '''
    Calculate the energy kick from a given velocity and hill mass.
    
    Parameters:
    v_kick: Velocity kick in km/s 
    M_hill: Mass of the hill sphere in solar masses

    Returns:
    energy: Energy in ergs
    '''
    energy = 3e45 * (rho/1e-10)*((M_bh/(1e2*u.solMass))**3) * (v_kick/(200*u.km/u.s))**-4
    return energy*u.erg

def duration_flare(v_kick, M_smbh, M_bh, r_bh):
    '''
    Calculate the duration of the flare given the velocity kick, 
    supermassive black hole mass, black hole mass, and radius of the black hole.
    
    Parameters:
    v_kick: Velocity kick in km/s
    M_smbh: Mass of the supermassive black hole in solar masses
    M_bh: Mass of the black hole in solar masses
    r_bh: Radius of g the black hole in gravitational radii

    Returns:
    duration: Duration of the flare in seconds
    '''
    R_g =  G*M_smbh.to(u.kg)/c**2 
    q = M_bh / M_smbh  # Mass ratio
    Rh = r_bh * (q / 3)**(1 / 3)  # Hill radius [rg]
    duration = ((Rh)*R_g).to(u.km) / (v_kick)  # Duration in seconds
    return duration 

def temperature_flare(v_kick):
    '''
    Calculate the temperature of the flare given the velocity kick.
    
    Parameters:
    v_kick: Velocity kick in km/s

    Returns:
    temp: Temperature in Kelvin
    '''
    temp = (10**5 * (v_kick / (10**2 * u.km / u.s))) * u.K
    return temp

def M_hill(M_smbh, M_bh, r_bh, rho):
    '''
    Calculate the mass within the hill sphere using the Thompson et al. 2005 disk model.
    
    Parameters:
    M_smbh: Mass of the supermassive black hole in solar masses
    M_bh: Mass of the black hole in solar masses
    r_bh: Radius of the black hole in gravitational radii
    rho: Density in appropriate units

    Returns:
    m_hill: Mass within the hill sphere
    '''
    Mdot_smbh = 0.05
    R_g =  G*M_smbh.to(u.kg)/c**2 
    H = Hagn_SS(M_smbh.value,Mdot_smbh,r_bh)*R_g  # Disk height [rg]
    q = M_bh / M_smbh  # Mass ratio
    Rh = r_bh*R_g * (q / 3)**(1 / 3)  # Hill radius [rg]
    
    Vhill = (4/3) * np.pi * Rh**3  # Volume of the hill sphere

    rho  = rhoagn_SS(M_smbh.value,Mdot_smbh,r_bh)
    
    if Rh >= H:
        Vgas = Vhill - ((2 / 3) * np.pi * (Rh - H)**2) * (3 * Rh - (Rh - H))
        m_hill = rho * Vgas
    else:
        print('weak delayed Flare')
        m_hill = Vhill*rho  # Not a Number to indicate weak delayed flare case
    
    return m_hill.to(u.solMass)

def emitting_area_hillsphere(M_smbh, M_bh, r_bh):
    '''
    Calculate the emitting area of the hill sphere.
    
    Parameters:
    M_smbh: Mass of the supermassive black hole in solar masses
    M_bh: Mass of the black hole in solar masses
    r_bh: Radius of the black hole in gravitational radii

    Returns:
    emt_area: Emitting area as a fraction of the disk area
    '''
    Rdisk = 10**4  # Disk radius [rg]
    q = M_bh / M_smbh  # Mass ratio
    Rh = r_bh * (q / 3)**(1 / 3)  # Hill radius [rg]
    
    emt_area = (Rh / Rdisk)**2  # Emitting area as a fraction of the disk area
    return emt_area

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



def hill_radius(M_smbh, M_bh,r_bh):
    R_g0 = G*M_smbh.to(u.kg)/c**2 
    q = M_bh / M_smbh  # Mass ratio
    Rh = r_bh * (q / 3)**(1 / 3)*R_g0  # Hill radius [rg]
    return Rh.to(u.cm)



###ZTF + Graham assumptions:
def radius_bounding_gas(M_smbh, M_bh, r_bh,v_kick):
    q = M_bh / M_smbh  # Mass ratio
    Rh = r_bh * (q / 3)**(1 / 3)  # Hill radius [rg]
    factor = 0.34*((q/10**-6)**(2/3)) * ((r_bh/(10**3))**-1) * (v_kick/(200*u.km/u.s))**-2
    R_bound_gas = Rh * factor
    
    return R_bound_gas
    
def t_ram(R_bound_gas,v_kick, M_bh):
    '''
    The dynamical time in the source-frame associated with the ram pressure shock (or the time for the merger remnant
    to cross the sphere of bound gas)
    
    We do have to tranform this time to the observed-frame time using the redshift!!
    
    tobs = (1+z)trest
    
    '''
    #tram = R_bound_gas/v_kick
    tram = 20 * (M_bh/(100*u.solMass)) * (v_kick/(200*u.km/u.s))**-3    *u.day
    return tram

def BondiHoyleLyttleton_luminosity(M_bh,v_kick, neff):
    '''
    The BH leaves behind bound gas after tram and enters unperturbed disk gas at t > tram. Nearby gas is accelerated
    around the BH, producing a shocked Bondi tail [e.g., 57–59] which both acts as a drag on the BH and accretes onto it.
    We approximate the Bondi-Hoyle-Lyttleton (BHL) luminosity as LBHL = ηM˙ BHLc
    2 where η is the radiative efficiency
    
    v_gas  =Gas sound speed velocity assumed to be ~ 50 km/s
    
    assuming the sock emerges after the gas reprocessing with luminosity
    
    pho ~ 10**-10 [g/cm**3] value appropriate for a radius of r_bh~ 700rg 
    (. Sirko and J. Goodman, 
    Mon. Notices Royal Astron. Soc 341, 501 (2003), arXiv:astro-ph/0209469 [astro-ph].)
    
    pho = disk density in g /cm**3
    M_bbh in solar masses
    V_ks in km/s
    Luminosity in ergs/s
    '''
    v_gas = 50
    
    Mdot_bhl = ((4*np.pi*G**2)*(M_bh**2)*pho)/(v_kick+v_gas)
    
    L = 2.5e45 * (neff/0.1) * (M_bh/100)**2 * (v_kick/200)**-3 * (pho/1e-10)
    
    return L
    
def duration_bhl_emission(v_kick, r_bh, M_smbh, theta_k):
    '''
    The source-frame time for the EM signature to end is
    t_end in days
    theta_k = kick angle in degree
    '''
    H = 1  # Disk height [rg]
    rate_disk = h/r_bh
    t_end = 67*(v_kick/200)**-1 * (r_bh/700) * (M_smbh/10**8) * (rate_disk/0.01) * (1/np.sin(theta_k/60))
    
    return t_end
def scientific_notation(number, precision=2):
    d = Decimal(number)
    exponent = d.adjusted()
    mantissa = d.scaleb(-exponent).quantize(Decimal(f"1.{'0'*precision}"))
    return f"{mantissa} x 10^{exponent}"
from astropy.constants import G, c    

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
    spectral_radiance = (2 * h * c**2 / wavelength**5) / (np.exp((h * c) / (wavelength * k_B * temperature)) - 1)
    return spectral_radiance

def light_curve_hotspot_McKernan_2019(v_kick, M_smbh, M_bh, r_bh,rho, Dl_gw, z_gw):
    
    """
    Calculate the light curve of a hotspot around a black hole merger event.

    Parameters:
    v_kick : float
        Kick velocity of the remnant black hole [km/s].
    M_smbh : float
        Mass of the supermassive black hole [solar masses].
    M_bh : float
        Mass of the remnant black hole [solar masses].
    r_bh : float
        Radial distance of the black hole from the center (SMBH) [rg].
    rho : float
        Density of the disk medium [g/cm^3].
    Dl_gw : float
        Luminosity distance to the gravitational wave source [Mpc].
    z_gw : float
        Redshift of the gravitational wave source.

    Returns:
    lc_g, lc_r, lc_i : arrays
        Light curves in the g, r, and i bands.
    lc_time : array
        Time array corresponding to the light curves.
    """
    from astropy.constants import G, c , h
    #from extinction import ccm89, apply
    #import extinction
    import speclite.filters
    R_g0 = G*M_smbh.to(u.kg)/c**2 
    # Calculate the temperature of the flare in Kelvin
    T_flare = temperature_flare(v_kick)
    print(f'Temperature of the Flare: {T_flare} K')
    print(blackbody_peak_band(T_flare.value))
    mhill = M_hill(M_smbh, M_bh, r_bh, rho)
    print('Hill Mass: ' , mhill)
    print(f'Energy of the Flare: {energy_kick(v_kick, mhill)}')
    rho = rhoagn_SS(M_smbh.value,0.05,r_bh)
    print(f'Energy of the Flare - graham202: {energy_kick_graham2020(v_kick, M_bh,rho.value)}')

    # Calculate the duration of the flare
    Duration = duration_flare(v_kick, M_smbh, M_bh, r_bh)

    # Calculate the radius of the emitting hotspot
    #or it can also be approximated by the hill radius R_hill r_hotspot = r_hill
    r_hotspot = radius_bounding_gas(M_smbh, M_bh, r_bh, v_kick)
    print(f'Emisson hotspot radius: {r_hotspot} [Rg] -- {r_hotspot*R_g0.to(u.cm)} [cm]')
    #r_hotspot = hill_radius(M_smbh, M_bh,r_bh)
    
    # Define a range of wavelengths (in meters)
    wavelengths = np.linspace(1000 / 10**10, 20000 / 10**10, 1000) # meters
    wavelengths_ang = wavelengths * 10**10 # angstroms
    
    # Calculate the spectral radiance using Planck's law
    spectral_radiance = plancks_law(wavelengths, T_flare)
    r_em = r_hotspot*R_g0.to(u.cm)
    # Calculate the area of emission
    area_emission = 4 * np.pi * (r_em)**2
    
    # Convert spectral radiance to observed frame using luminosity distance
    spectral_radiance_obs = (spectral_radiance * area_emission) / (4 * np.pi * (Dl_gw.to(u.cm))**2)
    # Convert spectral radiance to flux density in erg/s/cm^2/Å
    flux_density = spectral_radiance_obs.to(u.erg / (u.s * u.cm**2 * u.AA))

    # Convert to observed frame taking redshift into account
    flux_density_erg_obs = flux_density / (1 + z_gw)
    wavelengths_obs = wavelengths_ang * (1 + z_gw) * u.AA
    print(flux_density_erg_obs.shape)
    print(wavelengths_obs.shape)
    # Apply dust extinction due to the intergalactic medium
    #flux_density_erg_obs = apply(extinction.fm07(wavelengths_obs, 1), flux_density_erg_obs)
    
    # Load LSST filters
    filter_g = speclite.filters.load_filters('lsst2023-g')
    filter_i = speclite.filters.load_filters('lsst2023-i')
    filter_r = speclite.filters.load_filters('lsst2023-r')

    # Calculate magnitudes in different filters
    mag_g = filter_g.get_ab_magnitudes(flux_density_erg_obs, wavelengths_obs).as_array()
    mag_r = filter_r.get_ab_magnitudes(flux_density_erg_obs, wavelengths_obs).as_array()
    mag_i = filter_i.get_ab_magnitudes(flux_density_erg_obs, wavelengths_obs).as_array()
    print('Magnitudes: ',mag_g,mag_r,mag_i)
    # Create time array for the duration of the flare
    tram = t_ram(r_hotspot,v_kick, M_bh)*(1+z_gw) #multiply by *(1+z_gw) to get the observed frame
    Duration_days = Duration.to(u.day).value
    print(f'Duration of the Flare (rest frame): {Duration_days} days')
    print(f'Duration of the Flare (Observed Frame): {Duration_days *(1+z_gw)} Days')
    print(f't_ram Time (observed Frame/Delay time): {tram} Days')

    
    time = np.arange(0, Duration_days*(1+z_gw), 1)
    lc_g = mag_g[0][0] # magnitude peak band g
    lc_r = mag_r[0][0] # magnitude peak band r
    lc_i = mag_i[0][0] # magnitude peak band i

    #tram ∼ tdelay Graham assumption 
    delay_time = tram
    lc_time = time + tram.value

    
    #The temperature of an unperturbed thin AGN disk-------------------------------------------
    T_agn  = temperature_unperturbed_agndisk(M_smbh =M_smbh , mdot_smbh=0.05, r_bh= r_bh)
    agn_base_spectral_radiance = plancks_law(wavelengths, T_agn)
    agn_base_r_em = r_bh*R_g0.to(u.cm)
    agn_base_area_emission = 4 * np.pi *(agn_base_r_em)**2
    agn_base_spectral_radiance_obs = (agn_base_spectral_radiance * agn_base_area_emission) / (4 * np.pi * (Dl_gw.to(u.cm))**2)
    agn_base_flux_density = agn_base_spectral_radiance_obs.to(u.erg / (u.s * u.cm**2 * u.AA))
    agn_base_flux_density_erg_obs = agn_base_flux_density / (1 + z_gw)
    #agn_base_flux_density_erg_obs = apply(extinction.fm07(wavelengths_obs, 1), agn_base_flux_density_erg_obs)
    agn_base_mag_g = filter_g.get_ab_magnitudes(agn_base_flux_density_erg_obs, wavelengths_obs).as_array()
    agn_base_mag_r = filter_r.get_ab_magnitudes(agn_base_flux_density_erg_obs, wavelengths_obs).as_array()
    agn_base_mag_i = filter_i.get_ab_magnitudes(agn_base_flux_density_erg_obs, wavelengths_obs).as_array()
    agn_base_emissiong = agn_base_mag_g[0][0]
    agn_base_emissionr = agn_base_mag_r[0][0]
    agn_base_emissioni = agn_base_mag_i[0][0]

    #IMPROVE THE AGN BASE EMISSION SYSTEM-09/12/24
    # print('lc_g',lc_g)
    # print('agn_base',agn_base_mag_g[0][0])

    #Agn is brighter than the flare they are both set to not observable (apparent mag =30):
    if lc_g>agn_base_mag_g[0][0]:
        agn_base_emissiong = np.nan
        lc_g = np.nan
    if lc_r>agn_base_mag_r[0][0]:
        agn_base_emissionr = np.nan
        lc_r = np.nan
    if lc_i>agn_base_mag_i[0][0]:
        agn_base_emissioni = np.nan
        lc_i = np.nan

    if delay_time.value>400.0:
        agn_base_emissiong = np.nan
        lc_g = np.nan
        agn_base_emissionr = np.nan
        lc_r = np.nan
        agn_base_emissioni = np.nan
        lc_i = np.nan

        
    
    print('AGN base magnitude:',agn_base_mag_g,agn_base_mag_r,agn_base_mag_i)
    # Assuming a sin**2(pi/2 t/tram) rising phase and a exp decay----------------------------------------
    print(f'Peak Magnitudes -- g-band->{lc_g} r-band->{lc_r}  i-band->{lc_i}')
    day = 60*60*24
    At_dec = Duration_days*(1+z_gw)*day #duration of the flare
    At_delay = tram.value*day #delay of the flare
    t_rise = np.arange(0, 0.98*At_delay, day/100)
    riselc_final_g = agn_base_emissiong-(agn_base_emissiong-lc_g)*sin2rise(t_rise,At_delay)
    riselc_final_r = agn_base_emissionr-(agn_base_emissionr-lc_r)*sin2rise(t_rise,At_delay)
    riselc_final_i = agn_base_emissioni-(agn_base_emissioni-lc_i)*sin2rise(t_rise,At_delay)

    t_decay = np.arange(At_delay, (At_delay + 3*At_dec), day/100)
    decaylc_final_g = agn_base_emissiong-(agn_base_emissiong-lc_g)*Edec(t_decay, At_delay, At_dec)
    decaylc_final_r = agn_base_emissionr-(agn_base_emissionr-lc_r)*Edec(t_decay, At_delay, At_dec)
    decaylc_final_i = agn_base_emissioni-(agn_base_emissioni-lc_i)*Edec(t_decay, At_delay, At_dec)
    print('#-#'*60)
    #     #tail of the lc
    #     t_tail = np.array([At_delay/(day*2)-3,At_delay/(day*2)-2,At_delay/(day*2)-0.5])
        
    #     lc_final_g = np.concatenate((np.array([agn_base_emissiong,agn_base_emissiong,agn_base_emissiong]),riselc_final_g,decaylc_final_g),axis=0)
    #     lc_final_r = np.concatenate((np.array([agn_base_emissionr,agn_base_emissionr,agn_base_emissionr]),riselc_final_r,decaylc_final_r),axis=0)
    #     lc_final_i = np.concatenate((np.array([agn_base_emissioni,agn_base_emissioni,agn_base_emissioni]),riselc_final_i,decaylc_final_i),axis=0)
    #     time_final = np.concatenate((t_tail,t_rise/day,t_decay/day),axis=0)
    #     #tail of the lc
    #     t_tail = np.array([At_delay/(day*2)-3,At_delay/(day*2)-2,At_delay/(day*2)-0.5])
    
    lc_final_g = np.concatenate((riselc_final_g,decaylc_final_g),axis=0)
    lc_final_r = np.concatenate((riselc_final_r,decaylc_final_r),axis=0)
    lc_final_i = np.concatenate((riselc_final_i,decaylc_final_i),axis=0)

    

    #Changing from apparent Magnitude to absolute magnitude

    lc_final_g =  lc_final_g - 5 * (np.log10(Dl_gw.to(u.pc).value) - 1)
    lc_final_r =  lc_final_r - 5 * (np.log10(Dl_gw.to(u.pc).value) - 1)
    lc_final_i =  lc_final_i - 5 * (np.log10(Dl_gw.to(u.pc).value) - 1)


    

    
    time_final = np.concatenate((t_rise/day,t_decay/day),axis=0)
    #only picking the time less than 400 days
    mask = time_final<400
        
    

    return lc_final_g[mask], lc_final_r[mask], lc_final_i[mask], time_final[mask]



def plotlight_curve_hotspot_McKernan_2019(v_kick, M_smbh, M_bh, r_bh,rho, Dl_gw, z_gw,appmag=True):
    
    """
    Calculate the light curve of a hotspot around a black hole merger event.

    Parameters:
    v_kick : float
        Kick velocity of the remnant black hole [km/s].
    M_smbh : float
        Mass of the supermassive black hole [solar masses].
    M_bh : float
        Mass of the remnant black hole [solar masses].
    r_bh : float
        Radial distance of the black hole from the center (SMBH) [rg].
    rho : float
        Density of the disk medium [g/cm^3].
    Dl_gw : float
        Luminosity distance to the gravitational wave source [Mpc].
    z_gw : float
        Redshift of the gravitational wave source.

    Returns:
    lc_g, lc_r, lc_i : arrays
        Light curves in the g, r, and i bands.
    lc_time : array
        Time array corresponding to the light curves.
    """

    #Factor for the time arrays:
    factor_time = 30



    
    from astropy.constants import G, c , h
    #from extinction import ccm89, apply
    #import extinction
    import speclite.filters
    R_g0 = G*M_smbh.to(u.kg)/c**2 
    # Calculate the temperature of the flare in Kelvin
    T_flare = temperature_flare(v_kick)
    print(f'Temperature of the Flare: {T_flare} K')
    print(peak_wavelength(T_flare))
    # Calculate the duration of the flare
    Duration = duration_flare(v_kick, M_smbh, M_bh, r_bh)
    mhill = M_hill(M_smbh, M_bh, r_bh, rho)
    print(f'Energy of the Flare: {energy_kick(v_kick, mhill)}')


    # Calculate the radius of the emitting hotspot
    #or it can also be approximated by the hill radius R_hill r_hotspot = r_hill
    r_hotspot = radius_bounding_gas(M_smbh, M_bh, r_bh, v_kick)
    print(f'Emisson hotspot radius: {r_hotspot} [Rg] -- {r_hotspot*R_g0.to(u.cm)} [cm]')
    #r_hotspot = hill_radius(M_smbh, M_bh,r_bh)
    
    # Define a range of wavelengths (in meters)
    wavelengths = np.linspace(1000 / 10**10, 20000 / 10**10, 1000) # meters
    wavelengths_ang = wavelengths * 10**10 # angstroms
    
    # Calculate the spectral radiance using Planck's law
    spectral_radiance = plancks_law(wavelengths, T_flare)
    
    r_em = r_hotspot*R_g0.to(u.cm)
    # Calculate the area of emission
    area_emission = 4 * np.pi * (r_em)**2
    
    # Convert spectral radiance to observed frame using luminosity distance
    spectral_radiance_obs = (spectral_radiance * area_emission) / (4 * np.pi * (Dl_gw.to(u.cm))**2)
    # Convert spectral radiance to flux density in erg/s/cm^2/Å
    flux_density = spectral_radiance_obs.to(u.erg / (u.s * u.cm**2 * u.AA))

    # Convert to observed frame taking redshift into account
    flux_density_erg_obs = flux_density / (1 + z_gw)
    wavelengths_obs = wavelengths_ang * (1 + z_gw) * u.AA
    print(flux_density_erg_obs.shape)
    print(wavelengths_obs.shape)
    # Apply dust extinction due to the intergalactic medium
    #flux_density_erg_obs = apply(extinction.fm07(wavelengths_obs, 1), flux_density_erg_obs)
    
    # Load LSST filters
    filter_g = speclite.filters.load_filters('lsst2016-g')
    filter_i = speclite.filters.load_filters('lsst2016-i')
    filter_r = speclite.filters.load_filters('lsst2016-r')

    # Calculate magnitudes in different filters
    mag_g = filter_g.get_ab_magnitudes(flux_density_erg_obs, wavelengths_obs).as_array()
    mag_r = filter_r.get_ab_magnitudes(flux_density_erg_obs, wavelengths_obs).as_array()
    mag_i = filter_i.get_ab_magnitudes(flux_density_erg_obs, wavelengths_obs).as_array()
    print('Magnitudes: ',mag_g,mag_r,mag_i)
    # Create time array for the duration of the flare
    tram = t_ram(r_hotspot,v_kick, M_bh)*(1+z_gw) #multiply by *(1+z_gw) to get the observed frame
    Duration_days = Duration.to(u.day).value
    print(f'Duration of the Flare (rest frame): {Duration_days} days')
    print(f'Duration of the Flare (Observed Frame): {Duration_days *(1+z_gw)} Days')
    print(f't_ram Time (observed Frame/Delay time): {tram} Days')
    print(f't_ram Time TESTE (observed Frame/Delay time): {(r_hotspot*R_g0.to(u.cm)/v_kick).to(u.day)} Days')
    time = np.arange(0, Duration_days*(1+z_gw), 1)
    lc_g = mag_g[0][0] # magnitude peak band g
    lc_r = mag_r[0][0] # magnitude peak band r
    lc_i = mag_i[0][0] # magnitude peak band i

    #tram ∼ tdelay Graham assumption 
    delay_time = tram
    lc_time = time + tram.value
    #The temperature of an unperturbed thin AGN disk ------------------------------------------
    T_agn  = temperature_unperturbed_agndisk(M_smbh =M_smbh , mdot_smbh=0.05, r_bh= r_bh)
    agn_base_spectral_radiance = plancks_law(wavelengths, T_agn)
    agn_base_r_em = r_bh*R_g0.to(u.cm)
    agn_base_area_emission = 4 * np.pi *(agn_base_r_em)**2
    agn_base_spectral_radiance_obs = (agn_base_spectral_radiance * agn_base_area_emission) / (4 * np.pi * (Dl_gw.to(u.cm))**2)
    agn_base_flux_density = agn_base_spectral_radiance_obs.to(u.erg / (u.s * u.cm**2 * u.AA))
    agn_base_flux_density_erg_obs = agn_base_flux_density / (1 + z_gw)
    #agn_base_flux_density_erg_obs = apply(extinction.fm07(wavelengths_obs, 1), agn_base_flux_density_erg_obs)
    agn_base_mag_g = filter_g.get_ab_magnitudes(agn_base_flux_density_erg_obs, wavelengths_obs).as_array()
    agn_base_mag_r = filter_r.get_ab_magnitudes(agn_base_flux_density_erg_obs, wavelengths_obs).as_array()
    agn_base_mag_i = filter_i.get_ab_magnitudes(agn_base_flux_density_erg_obs, wavelengths_obs).as_array()
    agn_base_emissiong = agn_base_mag_g[0][0]
    agn_base_emissionr = agn_base_mag_r[0][0]
    agn_base_emissioni = agn_base_mag_i[0][0]

    #IMPROVE THE AGN BASE EMISSION SYSTEM-09/12/24

    
    print('lc_g',lc_g)
    if lc_g>agn_base_mag_g[0][0]:
        agn_base_emissiong = 30.01
    if lc_r>agn_base_mag_r[0][0]:
        agn_base_emissionr = 30.01
    if lc_i>agn_base_mag_i[0][0]:
        agn_base_emissioni = 30.01


        
    print('AGN base magnitude:',agn_base_emissiong,agn_base_emissiong,agn_base_emissioni)
    # Assuming a sin**2(pi/2 t/tram) rising phase and a exp decay----------------------------------------
    print(f'Peak Magnitudes -- g-band->{lc_g} r-band->{lc_r}  i-band->{lc_i}')


    
    day = 60*60*24
    At_dec = Duration_days*(1+z_gw)*day #duration of the flare
    At_delay = tram.value* day #delay of the flare
    t_rise = np.arange(0, At_delay, day/100)
    riselc_final_g = agn_base_emissiong-(agn_base_emissiong-lc_g)*sin2rise(t_rise,At_delay)
    riselc_final_r = agn_base_emissionr-(agn_base_emissionr-lc_r)*sin2rise(t_rise,At_delay)
    riselc_final_i = agn_base_emissioni-(agn_base_emissioni-lc_i)*sin2rise(t_rise,At_delay)

    t_decay = np.arange(At_delay, (At_delay + 3*At_dec), day/100)
    decaylc_final_g = agn_base_emissiong-(agn_base_emissiong-lc_g)*Edec(t_decay, At_delay, At_dec)
    decaylc_final_r = agn_base_emissionr-(agn_base_emissionr-lc_r)*Edec(t_decay, At_delay, At_dec)
    decaylc_final_i = agn_base_emissioni-(agn_base_emissioni-lc_i)*Edec(t_decay, At_delay, At_dec)
    print('#-#'*60)
    
#     #tail of the lc
#     t_tail = np.array([At_delay/(day*2)-3,At_delay/(day*2)-2,At_delay/(day*2)-0.5])
    
#     lc_final_g = np.concatenate((np.array([agn_base_emissiong,agn_base_emissiong,agn_base_emissiong]),riselc_final_g,decaylc_final_g),axis=0)
#     lc_final_r = np.concatenate((np.array([agn_base_emissionr,agn_base_emissionr,agn_base_emissionr]),riselc_final_r,decaylc_final_r),axis=0)
#     lc_final_i = np.concatenate((np.array([agn_base_emissioni,agn_base_emissioni,agn_base_emissioni]),riselc_final_i,decaylc_final_i),axis=0)
#     time_final = np.concatenate((t_tail,t_rise/day,t_decay/day),axis=0)
#     #tail of the lc
#     t_tail = np.array([At_delay/(day*2)-3,At_delay/(day*2)-2,At_delay/(day*2)-0.5])
    if appmag==True:
        lc_final_g = np.concatenate((riselc_final_g,decaylc_final_g),axis=0)
        lc_final_r = np.concatenate((riselc_final_r,decaylc_final_r),axis=0)
        lc_final_i = np.concatenate((riselc_final_i,decaylc_final_i),axis=0)

    #Changing from apparent Magnitude to absolute magnitude
    else:
        lc_final_g = np.concatenate((riselc_final_g,decaylc_final_g),axis=0)
        lc_final_r = np.concatenate((riselc_final_r,decaylc_final_r),axis=0)
        lc_final_i = np.concatenate((riselc_final_i,decaylc_final_i),axis=0)
        lc_final_g =  lc_final_g - 5 * (np.log10(Dl_gw.to(u.pc).value) - 1)
        lc_final_r =  lc_final_r - 5 * (np.log10(Dl_gw.to(u.pc).value) - 1)
        lc_final_i =  lc_final_i - 5 * (np.log10(Dl_gw.to(u.pc).value) - 1)


    

    
    time_final = np.concatenate((t_rise/day,t_decay/day),axis=0)
        
    

    return lc_final_g, lc_final_r, lc_final_i, time_final

def sin2rise(t,t0):
    
    return np.sin((np.pi/2)*(t/t0))**2 

def Edec(t,t0, taue):
    
    return np.exp( - (t-t0)/ taue )

from astropy import units as u
from astropy.constants import b_wien

def blackbody_peak_band(T):
    """
    Calculate the peak emission wavelength and spectral band for a blackbody.
    
    Parameters:
    T : float or Quantity
        Temperature in Kelvin

    Returns:
    Tuple containing:
        - peak_wavelength in Angstrom
        - spectral band as a string
    """
    # Ensure T is in Kelvin
    T = T * u.K if not isinstance(T, u.Quantity) else T.to(u.K)
    
    # Wien's law: lambda_peak = b / T
    lambda_peak = (b_wien / T).to(u.AA)  # Convert to Angstroms

    # Spectral band classification
    wavelength_angstrom = lambda_peak.value
    if wavelength_angstrom < 10:
        band = "Gamma-ray"
    elif wavelength_angstrom < 100:
        band = "X-ray"
    elif wavelength_angstrom < 400:
        band = "Ultraviolet (UV)"
    elif wavelength_angstrom < 700:
        band = "Optical"
    elif wavelength_angstrom < 1e4:
        band = "Near-Infrared (NIR)"
    elif wavelength_angstrom < 1e5:
        band = "Mid-Infrared (MIR)"
    elif wavelength_angstrom < 1e6:
        band = "Far-Infrared (FIR)"
    else:
        band = "Microwave / Radio"

    return lambda_peak, band


#GRID START
velocity_grid = [100,150,200,250,300,350,400,500,600,700,800]* u.km/u.s
M_smbh_grid = [1e6,5e6,1e7,5e7,1e8,1e9]*u.solMass
M_bh_grid=[20,40,50,60,70,80,90,110,120,140,150,160]*u.solMass
r_bh_grid = [500,1000,2000,3000,4000,5000,6000,8000,9000,10000]
rho_grid=[1e-10]
import os
import shutil
import time
def run_grid(v_kick_grid, M_smbh_grid, M_bh_grid, r_bh_grid, rho_grid, Dl_gw, z_gw):
    start = time.time()
    shutil.rmtree('/tf/astrodados/phelipedata/Follow-UP/BBH/McKernan_Model/kernan_BBH')  # Deletes the directory and all its contents
    os.makedirs('/tf/astrodados/phelipedata/Follow-UP/BBH/McKernan_Model/kernan_BBH')   # Recreate the directory if needed
    Modeln= 0
    for v_kick in v_kick_grid:
        for M_smbh in M_smbh_grid:
            for M_bh in M_bh_grid:
                for r_bh in r_bh_grid:
                    for rho in rho_grid:
                        # calculating light curves:
                        print(f'COMPUTING MODEL {Modeln} -------------------------------------------')
                        Modeln = Modeln+1
                        lc_g, lc_r, lc_i, lc_time = light_curve_hotspot_McKernan_2019(v_kick, M_smbh, M_bh, r_bh,rho, Dl_gw, z_gw)
                        
                          # Create full time range from 0 to 400 days
                        full_time = np.arange(0, 401, 1)
                        
                        # Create an empty DataFrame indexed by full_time
                        df_full = pd.DataFrame(index=full_time)
                        df_partial = pd.DataFrame({
                            'time': lc_time,
                            'sdss_g': lc_g,
                            'sdss_r': lc_r,
                            'sdss_i': lc_i,
                            'Clear': lc_i,
                        }).set_index('time')
                        
                        # Reindex and merge with NaN padding where needed
                        df_full = df_full.join(df_partial, how='left')
                        
                        # Reset index to restore time as a column
                        df_full.reset_index(inplace=True)
                        df_full.rename(columns={'index': 'time'}, inplace=True)
                        
                        # Optional: enforce float dtype to preserve NaNs
                        for col in ['sdss_g', 'sdss_r', 'sdss_i', 'Clear']:
                            df_full[col] = df_full[col].astype(float)
                        
                        # Convert to astropy Table

                        # Convert pandas DataFrame to astropy Table
                        # data = pd.DataFrame(data)
                        # table = Table.from_pandas(data)
                        table = Table.from_pandas(df_full)
                        
                        
                        comments = f"[kick_velocity = {v_kick.value}, Mbh = {M_bh.value}, Msmbh = {M_smbh.value}, Rbh = {r_bh}, rho_agn = {rho}, mag_peak = {np.min(lc_g)}]"
                        print(comments)
                        table.meta['comment'] = comments
                        table.meta['MODEL'] =  f'Mckernan 2019 Model'
                        table.meta['kick_velocity'] =  f'{v_kick.value}'
                        table.meta['Mass_bh'] =  f'{M_bh.value}'
                        table.meta['Mass_smbh'] =  f'{M_smbh.value}'
                        table.meta['Rbh'] =  f'{float(r_bh)}'
                        table.meta['rho_agn'] =  f'{float(rho)}'

                        # Save the table in ECSV format
                        table.write(f'kernan_BBH/Kernan_{v_kick.value}_{M_smbh.value}_{M_bh.value}_{r_bh}_{rho}_output.dat', format='ascii.ecsv',overwrite=True)

    end = time.time()
    duration = (end - start)
    print("\n********* start DEBUG ***********")
    print("BBH `ComputeGRID` execution time: %s" % duration)
    print("********* end DEBUG ***********\n")

print('#'*90)
print('COMPUTE GRID CALCULATION')

run_grid(velocity_grid, M_smbh_grid, M_bh_grid, r_bh_grid, rho_grid, Dl_gw=1467*10**6 *u.pc, z_gw=0.2824626593813402)














