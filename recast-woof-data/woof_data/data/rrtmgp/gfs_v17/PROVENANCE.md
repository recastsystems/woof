# GFS v17 radiation & photochemistry fix files (fetched tier, not packaged in wheels)

All 17 RRTMGP/CO2/solar/GOCART-optics files, 2 photochemistry `.f77` forcing files, and 12
monthly MERRA-2 aerosol climatology files come directly from NOAA's public GFS fix bucket
(`https://noaa-nws-global-pds.s3.amazonaws.com/`, version `20220805`, NODD open data; RRTMGP
tables BSD-3-Clause AER). None of these files are shipped inside the `gpuwm` or `gpuwm-data`
wheels (keeping both wheels below PyPI's 100 MB cap). They are staged on demand into
`~/.cache/gpuwm/gfs_v17/` by the `gfs_v17` start door or
`python -m gpuwm.core.gfs_radiation_fix --stage --months 5 6`.

Authoritative machine manifest: `gpuwm/data/gfs_v17/radiation_fix_manifest.v1.json`.

| Runtime file | NOAA S3 Key | Bytes | SHA-256 | Licence |
|---|---|---:|---|---|
| `rrtmgp-data-lw-g128-210809.nc` | `fix/am/20220805/rrtmgp-data-lw-g128-210809.nc` | 16333600 | `77c39fc74e5cddf3aef4c1cf1ccc73aba5008cdb32b22a56ad068fb517ecbebd` | RRTMGP k-distribution (AER), BSD-3-Clause |
| `rrtmgp-data-sw-g112-210809.nc` | `fix/am/20220805/rrtmgp-data-sw-g112-210809.nc` | 7537668 | `74f699d147cd5074eb495793a1fafd2924442d0350c06295f8e6a00b738cf932` | RRTMGP k-distribution (AER), BSD-3-Clause |
| `rrtmgp-cloud-optics-coeffs-lw.nc` | `fix/am/20220805/rrtmgp-cloud-optics-coeffs-lw.nc` | 32212 | `443eae499e46e871163eb379ea975cea01f65b8b45d5524bd79ee50ea5eb3773` | RRTMGP cloud optics (AER), BSD-3-Clause |
| `rrtmgp-cloud-optics-coeffs-sw.nc` | `fix/am/20220805/rrtmgp-cloud-optics-coeffs-sw.nc` | 28888 | `8b81cbf0795dd339daaa0ab72c869f1546e867867220fa8a4bd637b146238b5d` | RRTMGP cloud optics (AER), BSD-3-Clause |
| `solarconstant_noaa_an.txt` | `fix/am/20220805/global_solarconstant_noaa_an.txt` | 7973 | `d2177cf38b60ac4fca23524aa1d187bed58dfcd412e96a6a3c50c9cef9b71cb8` | NOAA/NCEP fix file, US government work |
| `co2monthlycyc.txt` | `fix/am/20220805/co2dat_4a/global_co2monthlycyc1976_2009.txt` | 27302 | `3b767fd31f0a1fc3d484c25915c45204d669f32b971225c6577538aad9bf8842` | NOAA/NCEP fix file, US government work |
| `co2historicaldata_2020.txt` | `fix/am/20220805/co2dat_4a/global_co2historicaldata_2020.txt` | 24484 | `2942cc424778f337dc334c3542d252e6e546b8b0cc4a36509b7ee07d5d22b381` | NOAA/NCEP fix file, US government work |
| `co2historicaldata_2021.txt` | `fix/am/20220805/co2dat_4a/global_co2historicaldata_2021.txt` | 24484 | `2cf2a15749734426013342bcb7193e0af928b81e6b409d25bd87b50322d930e3` | NOAA/NCEP fix file, US government work |
| `co2historicaldata_2022.txt` | `fix/am/20220805/co2dat_4a/global_co2historicaldata_2022.txt` | 24484 | `9a11cb216d5701036d3d3e1f3f3ac3511de82c3bbba7619c1c4b7c8df6d68f8a` | NOAA/NCEP fix file, US government work |
| `co2historicaldata_2023.txt` | `fix/am/20220805/co2dat_4a/global_co2historicaldata_2023.txt` | 24484 | `6f4e724048a1c0002c7081607550a8dd0c00675aa7b4657bd502edee5af2bf95` | NOAA/NCEP fix file, US government work |
| `co2historicaldata_2024.txt` | `fix/am/20220805/co2dat_4a/global_co2historicaldata_2024.txt` | 24484 | `9510667166403256072d82170869f2f1c4a6eb7fa4bb00428e8752e50fbbe3e7` | NOAA/NCEP fix file, US government work |
| `co2historicaldata_2025.txt` | `fix/am/20220805/co2dat_4a/global_co2historicaldata_2025.txt` | 24484 | `e162a59b28eb152e1738903c8bb86abe6a667f2fc4d8109674f152d5ff6158d8` | NOAA/NCEP fix file, US government work |
| `optics_BC.dat` | `fix/lut/20220805/optics_BC.v1_3.dat` | 202000 | `54c3050d0db8ce8fa238d235cb414cfd662258c5e04f9db4f0e24d0db5e575a9` | NOAA/NCEP GOCART optics LUT, US government work |
| `optics_DU.dat` | `fix/lut/20220805/optics_DU.v15_3.dat` | 461637 | `49cb1d7d92147711a8d9a19f49700aaf8890a0bdf5ccb31032af119b2e9a7450` | NOAA/NCEP GOCART optics LUT, US government work |
| `optics_OC.dat` | `fix/lut/20220805/optics_OC.v1_3.dat` | 202000 | `e1b465500cfb52a8a126d1369d547e57dc777c89c8cc6a5b029cc074b2d3e850` | NOAA/NCEP GOCART optics LUT, US government work |
| `optics_SS.dat` | `fix/lut/20220805/optics_SS.v3_3.dat` | 502753 | `32b1d728db069ed9157f6d6a1b425a2370d6ddd67136787cb402369ee52fb33a` | NOAA/NCEP GOCART optics LUT, US government work |
| `optics_SU.dat` | `fix/lut/20220805/optics_SU.v1_3.dat` | 101749 | `e116cae06300b957529514a0415cfc8f56dee319c041fdc52295c0b257a67ac9` | NOAA/NCEP GOCART optics LUT, US government work |
| `ozprdlos_2015_new_sbuvO3_tclm15_nuchem.f77` | `fix/am/20220805/ozprdlos_2015_new_sbuvO3_tclm15_nuchem.f77` | 1114844 | `41315c2c3ae49311a6e2ca36b0e08ace6242e1d15cf3ae08f2f90644094a5cc5` | NOAA/NCEP GFS ozone photochemistry forcing (NODD public fix set), US government work |
| `global_h2o_pltc.f77` | `fix/am/20220805/global_h2o_pltc.f77` | 778256 | `2d710cc6a58e077bcd4f0b8440dbe23397636d677aa442b311b6fec67a3e6f61` | NOAA/NCEP GFS stratospheric H2O photochemistry forcing (NODD public fix set), US government work |
