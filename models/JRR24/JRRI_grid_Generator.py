import pickle
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
import astropy.units as u
import astropy.cosmology.units as cu
import extinction
from astropy.table import Table
from astropy.visualization import quantity_support
from astropy.io import ascii
from extinction import ccm89, apply
from astropy.cosmology import WMAP9, z_at_value
import speclite.filters
import numpy as np
import os
from astropy.cosmology import Planck18
from constants import * 
ref_sed_01 = 'Ho_log-1-0.csv'
ref_sed_13 = 'Ho_log-3-1.csv'
from S231206cc_JUAN_onecocoon_model import *
from tqdm import tqdm

M_SMBH_test=[1e6,5e6,1e7,5e7,1e8,1e9]
M_BBHs_test=[20,40,50,60,70,80,90,110,120,140,150,160]
zrs_test = [0.2824626593813402]
fas_test=[300,600,1000,3000,6000,9000,12000,30000,60000] ## [300, 600, 1000, 3000, 6000,10000, 30000, 60000]
vks_test=[100,150,200,250,300,350,400,500,600,700,800,900,1000]
th_k_test= [1,3,5,7,12]
# M_SMBH_test=[1e7]
# M_BBHs_test=[40,60,80,110,160]
# zrs_test = [0.2824626593813402]
# fas_test=[5000,8000,10000]
# #vks_test=[100,150,200,250,300,350,400,500,600,700,800]
# vks_test=[200,250,300]
# th_k_test= [1,3,5,7,12]
#this function only works if extinction -- create another one for when I dont want to take the Dust_ext in account!! ---- I DELETED THE EXTINCTION BECAUSE TO BE USED IN TEGLON WE NEED ABSOLUTE MAGINITUDE!!!!!!
print('Number of Models:', len(M_SMBH_test)*len(M_BBHs_test)*len(fas_test)*len(vks_test)*len(th_k_test)*len(zrs_test))
data_lc_ext=teglon_light_curve_Juan_bbhmodel(M_SMBH_test,M_BBHs_test,zrs_test,fas_test,vks_test,th_k_test,th_0_jet=15,dust_ext=True)