import os
import time
import shutil
import argparse
from pathlib import Path
#/tf/astrodados/phelipedata/Follow-UP/BBH/McKernan_Model/batch_save_teglon.py
#/tf/dados4Tdock/teglon_alloveragain/teglon_O4/web/models/kernan_bbh/
#/tf/astrodados/phelipedata/Follow-UP/BBH/Juan_Model_published/JRR_I_data
def distribute_dat_files(source_dir: str, target_dir: str, bin_size: int):
    start_time = time.time()
    
    # Convert to Path objects for better handling
    source_path = Path(source_dir)
    target_path = Path(target_dir)
    
    # Ensure source directory exists
    if not source_path.exists() or not source_path.is_dir():
        print(f"Error: Source directory '{source_dir}' does not exist or is not a directory.")
        return
    
    # Remove and recreate the target directory
    for item in target_path.iterdir():
        if item.is_file():
            item.unlink()  # Remove file
        elif item.is_dir():
            shutil.rmtree(item)  # Remove subdirectory
    # Collect .dat files
    dat_files = sorted(source_path.glob("*.dat"))
    if not dat_files:
        print("No .dat files found in the source directory.")
        return
    
    # Distribute files into subdirectories
    for index, file in enumerate(dat_files):
        subdir_index = index // bin_size
        subdir = target_path / f"{subdir_index}"
        subdir.mkdir(exist_ok=True)
        print(f'Building subdirectory {subdir_index}')
        
        # Copy file
        shutil.copy(file, subdir / file.name)
    
    end_time = time.time()    

    print("\n********* start DEBUG ***********")
    print(f"Teglon group_BBH_files execution time: {end_time - start_time:.2f} seconds.")
    print("********* end DEBUG ***********\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Distribute .dat files into evenly sized subdirectories.")
    parser.add_argument("--source_dir", type=str,default= '/home/astrodados/phelipedata/Follow-UP/BBH/Juan_Model_published/JRR_I_data/' ,help="Path to the directory containing .dat files.")
    parser.add_argument("--target_dir", type=str,default= '/mnt/nvmeold1/teglon_alloveragain/teglon_O4/web/models/jrrI_bbh/' ,help="Path where subdirectories will be created.")
    parser.add_argument("--bin_size", type=int, default=200, help="Number of files per subdirectory (default: 200).")
    
    args = parser.parse_args()
    distribute_dat_files(args.source_dir, args.target_dir, args.bin_size)


