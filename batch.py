#!/usr/bin/env python
# coding: utf-8




from pathlib import Path
from pytecgg.parsing import read_rinex_nav, read_rinex_obs
from pathlib import Path, WindowsPath

import numpy as np

from sys import argv

prefix = argv[1]
station = prefix[:4]
country = prefix[6:9]

year = int(argv[2])
DOYstart, DOYend = int(argv[3]), int(argv[4])

NAV_PATH = Path(f"../RINEX3/BRDM/")
OBS_PATH = Path(f"../RINEX3/{prefix}/")


obs_files = np.sort(np.fromiter(OBS_PATH.glob(f"{prefix}*.crx.gz"),dtype=WindowsPath))
print(obs_files.shape[0], "OBS files found")
# f'ISPA00CHL_R_{year}{DOYstart:03d}0000_01D_30S_MO.crx.gz'
# f'CMUM00THA_R_{year}{DOYstart:03d}0000_01D_30S_MO.crx.gz'
if not Path(f'{prefix}_R_{year}{DOYstart:03d}0000_01D_30S_MO.crx.gz').is_file:
    raise FileNotFoundError(f"File {prefix}_R_{year}{DOYstart:03d}0000_01D_30S_MO.crx.gz not found in {OBS_PATH}")
argstart = np.argwhere(obs_files == OBS_PATH / Path(f'{prefix}_R_{year}{DOYstart:03d}0000_01D_30S_MO.crx.gz')).ravel()[0]
argend = np.argwhere(obs_files == OBS_PATH / Path(f'{prefix}_R_{year}{DOYend:03d}0000_01D_30S_MO.crx.gz')).ravel()[0]
obs_files = obs_files[argstart:argend+1]

print(obs_files, 'from indices', argstart, 'to', argend)



nav_files =  np.sort(np.fromiter(NAV_PATH.glob("BRDM*.rnx.gz"),dtype=WindowsPath))
argstart = np.argwhere(nav_files == NAV_PATH / Path(f'BRDM00DLR_S_{year}{DOYstart:03d}0000_01D_MN.rnx.gz')).ravel()[0]
argend = np.argwhere(nav_files == NAV_PATH / Path(f'BRDM00DLR_S_{year}{DOYend:03d}0000_01D_MN.rnx.gz')).ravel()[0]
nav_files = nav_files[argstart:argend+1]

print(nav_files, 'from indices', argstart, 'to', argend)


import polars as pl


# Collect and concatenate observations for station 'STAT'
all_obs = pl.concat([read_rinex_obs(f)[0] for f in obs_files])

# Consolidate navigation messages into a dictionary
full_nav = {}

for f_ in nav_files:
    day_nav = read_rinex_nav(f_)
    for system, df_nav in day_nav.items():
        full_nav[system] = pl.concat(
            [full_nav.get(system, pl.DataFrame()), df_nav]
        )

nav_dict = read_rinex_nav(nav_files[0]) # navigation data
df_obs, rec_pos, rinex_version = read_rinex_obs(obs_files[0]) # observations and metadata

rec_name = OBS_PATH.name[:4].lower()

from pytecgg import GNSSContext

ctx = GNSSContext(
    receiver_pos=rec_pos,
    receiver_name=rec_name,
    rinex_version=rinex_version,
    h_ipp=350_000,
    systems=['BEIDOU', 'GALILEO', 'GLONASS', 'GPS','QZSS'],
)

from pytecgg.satellites import prepare_ephemeris, satellite_coordinates, calculate_ipp
from pytecgg.linear_combinations import calculate_linear_combinations
from pytecgg.tec_calibration import (
    extract_arcs,
    calculate_tec,
    calculate_vertical_equivalent,
)

# Enrich context and compute coordinates
ephem_dict = prepare_ephemeris(full_nav, ctx)
# df_coords = satellite_coordinates(all_obs["sv"], all_obs["epoch"], ephem_dict)
sv_epoch = all_obs.select("sv", "epoch").unique()
df_coords = satellite_coordinates(sv_epoch["sv"], sv_epoch["epoch"], ephem_dict)

# Extract arcs and compute satellites' geometry
df_lc = calculate_linear_combinations(
    all_obs,
    ctx,
    selection_mode="availability",
)
del all_obs # delete to free memory

df_arcs = extract_arcs(df_lc, ctx, min_arc_length=120).join(
    df_coords, on=["sv", "epoch"], how="left"
)
df_geom = calculate_ipp(df_arcs, ctx, min_elevation=30)

# Final calibrated products
df_cal = calculate_tec(df_geom, ctx=ctx)
df_veq = calculate_vertical_equivalent(df_cal, ctx=ctx)


df_veq[
    'epoch', 'sv', 'lat_ipp', 'lon_ipp', 'stec', 'vtec', 'veq'
    ].sort('epoch').write_parquet(f'../RINEX3/TEC/{station}{year}{DOYstart}-{DOYend}.parquet', compression="zstd", compression_level=22)



# Import-Csv -Path ".\coordinate.txt" | ForEach-Object {
    # $prefix=$($row.station+"00"+$row.country)
    # Test-Path $(${prefix}+"\"+${prefix}+"_R_20251500000_01D_30S_MO.crx.gz") -PathType Leaf
    # Test-Path $(${prefix}+"\"+${prefix}+"_R_20251520000_01D_30S_MO.crx.gz") -PathType Leaf
    # python .\batch.py ${prefix} 2025 150 152
    # }

# # Requires PowerShell 7.0 or higher
# Import-Csv -Path ".\coordinate.txt" | ForEach-Object -Parallel {
#     echo $($_.station+"00"+$_.country)

#     python  .\batch.py $($_.station+"00"+$_.country) 2025 150 152
# } -ThrottleLimit 12

# # # Test if file exists
# Import-Csv -Path ".\coordinate.txt" | ForEach-Object {
#     $prefix=$($_.station+"00"+$_.country)
#     echo $prefix
#     $file1 = $(Test-Path $(${prefix}+"\"+${prefix}+"_R_20251500000_01D_30S_MO.crx.gz") -PathType Leaf)
# 	$file2 = $(Test-Path $(${prefix}+"\"+${prefix}+"_R_20251520000_01D_30S_MO.crx.gz") -PathType Leaf)
# 	if ($file1 -and $file2) { python .\batch.py ${prefix} 2025 150 152 }
# 	else {echo $file1 $file2}
# 	}