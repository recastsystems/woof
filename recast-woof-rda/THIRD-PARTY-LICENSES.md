# Third-party licences

The Python code of recast-woof-rda holds no third-party code. WOOF's native programs, in
`recast_woof_native/bridges` of the Linux wheel, do: the notices and licence texts are in the wheel's
`licenses/` folder. The packages below are installed by pip under the licences their projects publish.

## Required

| Package | Licence |
|---|---|
| recast-woof (WOOF-ArWen and WOOF-HEX-A, the `woof` and `woof.hex` packages) | Apache-2.0 |
| numpy | BSD-3-Clause |
| scipy | BSD-3-Clause |
| netCDF4 | MIT (bundles HDF5 and netCDF-C under their BSD-style licences) |
| PyYAML | MIT |
| Pillow | MIT-CMU (HPND) |
| requests | Apache-2.0 |
| eccodes, with the eccodeslib and eckitlib wheels it brings | Apache-2.0; eccodeslib also carries libaec (BSD-2-Clause), OpenJPEG (BSD-2-Clause) and libpng (libpng licence) |

## Optional extras

| Extra | Package | Licence |
|---|---|---|
| `gpu` | cupy-cuda12x (with `[ctk]`) | MIT; the NVIDIA CUDA runtime, NVRTC and headers it brings are under the NVIDIA CUDA Toolkit EULA |
| `dev` | pytest | MIT |

## Programs called at run time

`rw_mpas_convert` and `rw_wrfbatch`, WOOF's own Rust programs (Apache-2.0), found on WOOF's program
ladder (`woof.hex.engines`) and staged by `woof fetch-bridges` or on first use.

## Data read at run time

- WSR-88D Level II radar (NOAA), from the AWS Open Data buckets `unidata-nexrad-level2` and
  `unidata-nexrad-level2-chunks`: US government data.
- HRRR and RRFS (NOAA, AWS Open Data); GOES ABI and GLM (NOAA): US government data.
- ASOS/METAR surface reports through the Iowa Environmental Mesonet, fetched at a limited rate with
  an identifying User-Agent.
- GDAS aircraft dumps (`gdas.aircar`, `gdas.aircft`) from NCAR GDEX ds351.0, when a user puts them in the global
  ingest's raw folder: CC BY 4.0, cite https://doi.org/10.5065/39C5-Z211 (the manifest names it per file); posted
  after the airlines' 48-hour restriction.
- OU SHARP aircraft soundings, only through `woof rda sharp-acars` (opt-in): the site states no terms; airline data,
  for research and verification on cases older than 48 hours.
- Airport positions (`woof_rda/obs/na_airports_ourairports.json`): OurAirports, released to the Public Domain.

WOOF is not affiliated with or endorsed by NOAA.
