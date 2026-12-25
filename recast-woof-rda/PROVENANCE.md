# Provenance

Where every file of recast-woof-rda comes from, and on what terms. "Written for this project" means
the file was written for WOOF-RDA and no outside code was found in it: its headers, comments,
imports and structure were read for licence words, copyright lines, port or transcription markers,
and the names and layouts of the outside libraries that could have been its source. It is not a
line-by-line comparison with every possible source.

The package came into WOOF from the project's own WOOF-RDA source; its engine imports are WOOF's
own (`woof.hex` and `woof`: one family, one engine copy), and its settings are spelled `WOOF_*`
where WOOF reads them under that name.

## Files

| File | Origin | Notes |
|---|---|---|
| `woof_rda/__init__.py`, `VERSION`, `cli.py`, `config.py`, `doctor.py`, `errors.py`, `receipt.py` | Written for this project | Front door, recipe locks, receipts, scoring helpers (FSS, CSI, FAR, frequency bias) |
| `woof_rda/configs/*.yaml`, `CONFIG_SHA256SUMS.json`, `configs/__init__.py` | Written for this project | Frozen recipes, SHA-256 locked in `CONFIG_SHA256SUMS.json` |
| `woof_rda/engines/__init__.py`, `engines/*/__init__.py` | Written for this project | |
| `woof_rda/engines/fast/cycle_driver.py`, `cycle_loop.py` | Written for this project | Finds WOOF's Rust programs through `woof.hex.engines` and draws with WOOF's renderer environment |
| `woof_rda/engines/fast/mpas_4dvar_dyn_gpu.py` | Written for this project | Simplified inner dynamics, square-root background error and balance operators with their adjoints |
| `woof_rda/engines/fast/nl4dvar_solver_gpu.py` | Written for this project | L-BFGS solver; saturation formula and gas constants are standard values |
| `woof_rda/engines/fast/multi_radar_obs_gpu.py` | Written for this project | Radar, humidity and surface operators and their adjoints |
| `woof_rda/engines/fast/tempo_refl_gpu.py` | Written for this project | Follows the TEMPO v3.2.5 reflectivity of WOOF-HEX-A (`woof.hex`, Apache-2.0); snow moment coefficients from Field et al. (2005) |
| `woof_rda/engines/fourdvar/*.py` | Written for this project | Build on WOOF-HEX-A's compiled adjoint engine through its public modules. `pbl_sfclay_lsm_rad_ad.py`: simplified boundary layer (Monin-Obukhov similarity, K-diffusion), two-layer force-restore land and broadband two-stream radiation, each with its adjoint; where it follows MYNN or RUC conventions those are NOAA-GSL physics, which WOOF ships as US government code. `all7_obs_operators_gpu.py`: the GOES water-vapour operator is a three-band empirical proxy (layer-mean temperature less a tuned multiple of ln RH, plus a bias), not a radiative-transfer code |
| `woof_rda/engines/fourdvar/uf_zero_atomic_gather_ad.cu` | Written for this project | CUDA source of the 57 reverse-mode (adjoint) kernels of the MPAS-A v8.4.1 dynamical core that `tuned_dycore_ad.py` compiles at run time (gather form, single precision). Written for WOOF-RDA from the equations of WOOF-HEX-A's own compiled adjoint (Apache-2.0); no third-party code; its comments name no outside source, licence or copyright. Missing from 1.2.3's files; carried from 1.2.4 |
| `woof_rda/engines/fourdvar/fast_tempo_ad.py` | Written for this project | Reverse of semi-Lagrangian sedimentation after Juang and Hong (2010); builds on `woof.ad.tempo_gfs` |
| `woof_rda/engines/global_4dvar/*.py` | Written for this project | Global `gfs_v17` 4D-Var. `obs_ingest.py` carries its own C bitstream reader for NCEP DX-table BUFR (WMO FM-94 BUFR, with the tables read from the files through ecCodes, Apache-2.0); no NCEPLIBS-bufr routine, name or layout is in it |
| `woof_rda/obs/level2_decoder.py` | Written for this layer | From NOAA ROC ICDs 2620002 and 2620010 (named in its header); replaces a reader whose origin was not recorded (below) |
| `woof_rda/obs/radar_3d_obs_builder.py` | Written for this project | Quality control and superobbing; its dealiasing pass (`_dealias_sweep_vr`) was written for this layer from Gong, Wang and Xu (2003) and replaces one whose origin was not recorded (below) |
| `woof_rda/obs/build_cycle_obs.py`, `stream_nexrad_chunks.py`, `mesh_receipt.py` | Written for this project | Read the public Level II buckets, HRRR on AWS Open Data and the Iowa Environmental Mesonet ASOS archive |
| `woof_rda/obs/nexrad_sites.py` | Written for this project | Site coordinates are public NOAA/NWS data |
| `woof_rda/obs/wsr88d_horizon.npz`, `make_wsr88d_horizon.py` | Written for this project | The table is worked out from GMTED2010 (USGS and NGA, public domain) and the site coordinates |
| `woof_rda/obs/radar_birds.py` | Written for this project | From the published behaviour of night migrants on radar; no outside code or data |
| `woof_rda/obs/volume_wind.py` | Written for this project | The wind of a radar scan from the scan itself, for unfolding; worked out here from the geometry of the beam, no outside code or data |
| `woof_rda/obs/sharp_acars.py` | Written for this project | Reads the OU SHARP text soundings (`sharp.weather.ou.edu`); opt-in, the site states no terms |
| `woof_rda/obs/na_airports_ourairports.json` | OurAirports `airports.csv` (Public Domain), filtered | North American airport positions by code; rebuilt with `python -m woof_rda.obs.sharp_acars --build-airports airports.csv` |
| `tests/*.py` | Written for this project | `test_level2_decoder.py`, `test_dealias_pass.py` written for this layer |
| `README.md`, `PROVENANCE.md`, `THIRD-PARTY-LICENSES.md`, `NOTICE`, `MANIFEST.in`, `pyproject.toml` | Written for this layer | `LICENSE` is the Apache License 2.0 text |

## Left out of this distribution

| What | Why |
|---|---|
| WOOF-RDA's earlier Level II reader (`obs/nexrad_msg31.py`) | Its origin was not recorded. The reader written for this layer gives the same values on every sweep of a real volume (KNQA 2025-03-15 18:03Z, 23 sweeps, 12,600 radials) and on real-time chunks |
| WOOF-RDA's earlier dealiasing pass | Its origin was not recorded; replaced as above |
| Comparison figures and their tables | Their runs are not shipped with a record that can be rerun from this release |

## Papers named in the code

- Field, P. R., et al., 2005: Parametrization of ice-particle size distributions for mid-latitude
  stratiform cloud. *Q. J. R. Meteorol. Soc.*, 131, 1997-2017.
- Gong, J., L. Wang and Q. Xu, 2003: A three-step dealiasing method for Doppler velocity data quality
  control. *J. Atmos. Oceanic Technol.*, 20, 1738-1748.
- Juang, H.-M. H., and S.-Y. Hong, 2010: Forward semi-Lagrangian advection with mass conservation and
  positive definiteness for falling hydrometeors. *Mon. Wea. Rev.*, 138, 1778-1791.

## Format documents

- NOAA Radar Operations Center, Interface Control Document for the RDA/RPG, 2620002.
- NOAA Radar Operations Center, Interface Control Document for the Archive II/User, 2620010.
