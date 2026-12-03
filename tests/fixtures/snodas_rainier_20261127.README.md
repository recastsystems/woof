# SNODAS around Mount Rainier, 2026-11-27 06Z

`snodas_rainier_20261127.npz` is what `tests/test_snow_analysis.py` needs to
replay, with no network, the one cell that refused every GFS start of the HRRR
recipe's US region (`gpuwm domain --recipe hrrr_v4_gsd41 --region US --source
gfs`, 1562 x 926 at 3 km, cycles 2026-11-27 and 2026-11-29 12Z):

- `snodas_swe_mm`, `snodas_depth_mm`: the raw signed 2-byte pixels (millimetres,
  -9999 no data) of the NOHRSC SNODAS masked CONUS rasters for 2026-11-27 06Z
  (products 1034 and 1036, NSIDC G02158), rows 690-751 and columns 311-398 of
  the 3351 x 6935 grid; `snodas_x0`, `snodas_y0`, `snodas_res_x`, `snodas_res_y`
  place that window (the header's benchmark coordinates moved to its corner).
  11 of its pixels sit at 32 767 mm, the store's maximum.
- `lat`, `lon`, `landmask`, `lu_index`, `hgt_m`: the 13 x 13 block of the
  region's mass points centred on row 896, column 173 (46.866 N, 121.774 W,
  3429 m; MODIS category 7 with 25 % glacier).
- `gfs_snow`, `gfs_snowh`: the GFS 0.25 degree snow water and depth mapped to
  that block (12.8 kg m-2 at the centre), and `run_snow`, `run_snowh` the
  values the region's run carried after the analysis replaced them (25 358.07
  kg m-2 at the centre). `footprint_spacing_m` is the whole region's spacing
  (3028.8 m); the block's own (3003.6 m) gives the same footprints.

SNODAS is a US government work (NOAA NWS NOHRSC), public domain. Cite: National
Operational Hydrologic Remote Sensing Center. 2004. Snow Data Assimilation
System (SNODAS) Data Products at NSIDC, Version 1. doi:10.7265/N5TB14TC.
