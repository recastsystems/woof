# Third-party licences

recast-woof-rda ships no third-party code. It depends on the packages below, installed by pip
under the licences their projects publish.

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

WOOF is not affiliated with or endorsed by NOAA.
