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

from TGW24_Model import *

M_SMBHs_range=[1e6,5e6,1e7,5e7,1e8,5e8,1e9]
M_BBHs_range=[20,40,50,60,70,80,90,110,120,140,150,160]
zrs_range = [0.2824626593813402]
R_bh_range=[5e-4,1e-3,5e-3,0.01,0.05,0.1,0.5,1]
M_dot_SMBH_range = [0.05,0.1]
theta0_range = [0.2]  



print('Number of Models:', len(M_BBHs_range)*len(M_BBHs_range)*len(zrs_range)*len(R_bh_range)*len(M_dot_SMBH_range)*len(theta0_range))
print("\n********* start DEBUG ***********")
duration=teglon_light_curve_tgw24_bbhmodel(M_SMBHs_range,M_BBHs_range,zrs_range,R_bh_range,M_dot_SMBH_range,theta0_range)
print("BBH TGW24 `ComputeGRID` execution time: %s" % duration)
print("********* end DEBUG ***********\n")
