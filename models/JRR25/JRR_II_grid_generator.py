import h5py
import time
import shutil
import os
from tqdm import tqdm
from astropy.table import Table
from astropy.visualization import quantity_support
from astropy.io import ascii

from JRR_II_model_functions_darc import *
from input_bbhf import *
from constants import *  ## cgs units
from pagn import Sirko
import pagn.constants as ct

#M_SMBH_range=[1e6,5e6,1e7,5e7,1e8,5e8,1e9]
# M_SMBH_range=[1e9]
# M_BBHs_range=[20,40,60,80,100,120,140,150,160]
# zrs_range = [0.11212858982896126]
# fas_range=[500,1000,3000,6000,9000,12000,30000,50000] 
# vks_range=[100,150,200,250,300,350,400,500]
# th_k_range= [1,5,15]
#-----------------------------------------------------------------------------
# M_SMBH_range=[1e9]
# M_BBHs_range= [20,40,60,80,100,120,140,150,160]
# zrs_range = [0.11212858982896126]
# fas_range=[500,1000,3000]  
# vks_range=[100,150,200,250,300,350,400,500]
# th_k_range= [1,5,15]
#-----------------------------------------------------------------------------
# M_SMBH_range=[1e8]
# M_BBHs_range= [20,40,60,80,100,120,140,150,160]
# zrs_range = [0.11212858982896126]
# fas_range=[500,1000,3000,6000,10000]  
# vks_range=[100,150,200,250,300,350,400,500]
# th_k_range= [1,5,15]
#-----------------------------------------------------------------------------
# M_SMBH_range=[1e7]
# M_BBHs_range= [20,40,60,80,100,120,140,150,160]
# zrs_range = [0.11212858982896126]
# fas_range=[500,1000,3000,6000,10000,30000]  
# vks_range=[100,150,200,250,300,350,400,500]
# th_k_range= [1,5,15]
# print('Number of Models:', len(M_SMBH_range)*len(M_BBHs_range)*len(fas_range)*len(vks_range)*len(th_k_range)*len(zrs_range))
# lightcurve_JRRII(M_SMBH_range,M_BBHs_range,zrs_range,fas_range,vks_range,th_k_range,th_0_jet=45)




# Define mappings between M_SMBH and corresponding fas_range
fas_ranges_by_mass = {
    1e9:    [500, 1000, 3000],
    1e8:    [500, 1000, 3000, 6000, 9900],
    1e7:    [500, 1000, 3000, 6000, 10000, 30000],
    1e6:    [500, 1000, 3000, 6000, 10000, 30000],
}

# Define other shared parameters
M_SMBH_range = [1e7,1e8,1e6,1e9]
M_BBHs_range = [20, 40, 60, 80, 100, 120, 140, 150, 160]
zrs_range = [0.11212858982896126]
vks_range = [100, 150, 200, 250, 300, 350, 400, 500]
th_k_range = [1, 5, 15]


#----------------------------------------------------------------------------------------------------
# shutil.rmtree('/tf/astrodados/phelipedata/Follow-UP/BBH/JRR_II_25/JRR_II_data')  # Deletes the directory and all its contents
# os.makedirs('/tf/astrodados/phelipedata/Follow-UP/BBH/JRR_II_25/JRR_II_data')   # Recreate the directory if neededataFrame to store the results
# Loop over each SMBH mass and get the corresponding fas_range
#-----------------------------------------------------------------------------------------------------



total_models = 0
for M_SMBH in M_SMBH_range:
    fas_range = fas_ranges_by_mass[M_SMBH]
    num_models = (len([M_SMBH]) * len(M_BBHs_range) * len(fas_range) *
                  len(vks_range) * len(th_k_range) * len(zrs_range))
    total_models += num_models
    print(f"Running for M_SMBH = {M_SMBH}, total models: {num_models}")
    lightcurve_JRRII([M_SMBH], M_BBHs_range, zrs_range, fas_range,
                     vks_range, th_k_range, th_0_jet=45)

print("Total number of models across all M_SMBH:", total_models)






