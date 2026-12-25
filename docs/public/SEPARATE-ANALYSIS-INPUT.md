# Separate initial analysis and lateral forcing

`woof prep --source rap-native` uses RAP's 13 km hybrid-level product for
the lateral sequence. The older `rap` source retains its 32 km pressure-level
product. Source names select packaged mappings and fetch-table rows.

`woof go` can acquire the separate analysis automatically from recipe metadata:

```toml
[fetch]
source = "rap-native"
initial_source = "hrrr-native"
cycle = "2026-10-21T00"
boundary_cycle_offset_hours = -3
boundary_lead_offset_hours = 3
hours = 48
cadence = 1
```

The nominal cycle starts the forecast. This example fetches HRRR f00 at 00Z
and RAP f03 through f51 from the previous day's 21Z cycle. The offsets must
cancel so both inventories start at the same valid time; `hours` remains the
forecast duration. `--cycle latest` resolves the analysis source's cycle.
The packaged `hrrr_v4_gsd41.toml` uses this pairing by default. To initialize
from the boundary head instead, remove `initial_source`; RAP also remains a
selectable initial-source row. Explicit `--initial-inputs` wins over automatic
analysis acquisition. All choices use the same mapped preparation operators.

An analysis source selects the input inventory; it does not bypass model
initialization. Declared native-grid identity pairing copies mass cells on an
aligned crop, with adjacent mass winds interpolated to staggered faces and
rotated into the target grid. Specific humidity becomes dry mixing ratio
`q/(1-q)`. Temperature becomes potential temperature on the configured hybrid
coordinate. The existing vertical interpolation and hydrostatic reconstruction
still apply. Static terrain differences adjust surface pressure and soil/skin
temperature; static land masks also select water-column and snow handling.
Consequently, source provenance alone is not proof of bitwise f00 equality.
Compare history against decoded source cells and record residuals, including
float32 rounding and these initialization changes.

Pass `--initial-inputs initial.json` to replace only the initial meteorological
and soil state with a separately decoded analysis. For example:

```json
{
  "schema": "gpuwm-initial-source-v1",
  "source": "hrrr-native",
  "input_files": ["hrrr.t18z.wrfnatf00.grib2"],
  "supplements": {
    "soil_surface_data": ["hrrr.t18z.wrfprsf00.grib2"],
    "vegetation_surface_data": ["hrrr.t18z.wrfsfcf00.grib2"]
  }
}
```

Paths are relative to this JSON file. The native file supplies the hybrid
atmosphere; the same-cycle pressure product supplies the full soil column and
terrain; the surface product supplies vegetation. These same-cycle companions
can post later than the native file, and automatic acquisition waits for them.
This analysis inventory must contain exactly the experiment's start
time. The boundary inventory still includes its own first frame and a closing
frame after the forecast ends. The first boundary coupling is rebased to the
analysis and its tendency still reaches the first subsequent RAP frame.

Use the ordinary `woof fetch --source rap-native` and
`woof fetch --source hrrr-native` commands to acquire these products. Their
generated preparation commands name the primary and supplemental files. Add
`--initial-inputs` to the boundary source's preparation command, then run the
result with `woof sim`.

The model-top interface and eta ladder belong to the experiment. Native HRRR's
interface is 1500 Pa; native RAP's is 1000 Pa. GRIB mass-level pressures have
float32 packing uncertainty, so the vertical operator recognizes a coincident
endpoint within four float32 relative epsilons. It does not extrapolate a
target outside that bound. This endpoint policy is a declared packing-roundoff
correction, not a claim of full-model bitwise agreement with WRF.

For aerosol-aware Thompson, a complete QNWFA/QNIFA pair in the initial analysis
takes priority. The native mapping reads PMTF/PMTC on hybrid levels as these
water-friendly and ice-friendly aerosol numbers. If either is absent,
`use_rap_aero_icbc = true` selects a complete pair from the boundary head,
interpolated on that donor's own pressure column. Otherwise the initializer
applies `aer_init_opt` and `wif_input_opt`, including the required climatology
checks. The initial atmosphere and land state remain the analysis's. Every
lateral frame carries the aerosol fields. The monthly dataset is still needed
for the operational two-dimensional surface emission, as described in
[analyzed aerosol input](ANALYZED-AEROSOL-INPUT.md).

The prepared bundle keeps both mappings, both input manifests and the analysis
composition receipt. Forecast preflight verifies their hashes, source names,
decoder bindings and valid time. Raw GRIB files can be archived after a sealed
bundle is prepared.

This separate-analysis interface prepares a single domain, including an
as-posted boundary window. The analysis evidence travels in its head and seal.
A tree still requires the separate analysis to be applied to every child's
initial state and is refused until that propagation is implemented.

## Low-level air of a GFS or ECMWF start (experimental, opt-in)

Off unless `WOOF_START_AIR=on`. With it on, a run started from GFS or from ECMWF (and the other mapped sources that are not HRRR's family) takes the water
vapour of its lowest 150 hPa from HRRR's analysis at the start time, wherever HRRR's grid reaches the domain,
tapered to none at 300 hPa above the ground and over 150 km inside HRRR's edge and the domain's relaxation rows.
The column is kept in balance at the same pressure, so a drier column is thinner. Temperature and wind stay the
source's. The run's log says it in one line (`note: start air: hrrr-f00-air ...`) with the 2 m mixing ratio
before and after. What it addresses: the global starts' 2 m dew point was a few degrees off at the stations under them. The evidence is two starts, and one of them is worse after its first hours, so it stays opt-in. On the Pensacola GFS start of 19 December 2026 06Z (3 km, 300 x 240) the start's 2 m dew point error
against ASOS went from 3.19 F to 1.61 F, and stayed lower for the next seven hours; on the Iowa ECMWF start of
28 July 2026 06Z it went from 1.63 F to 1.50 F, and in each of the next 15 hours it was 0.03 to 0.24 F larger, with the afternoon dry bias of 1 to 3 F that both runs have. The table is `woof/data/start-air.v1.json`. A domain outside HRRR's grid, a start from HRRR, RRFS, RAP or REFS, and strict numerics (`GPUWM_WRF_EXACT=1`) leave
the start as the source gives it. When it is asked for and HRRR's analysis cannot be fetched, or the date is before
HRRR's archive, the run says so in one line and keeps the source's vapour.

## From the domain wizard (experimental, opt-in)

`woof domain --initial-source SOURCE` writes `[fetch].initial_source`: the run starts from SOURCE's analysis while
`--source` gives the boundaries. `hrrr-native` is HRRR's own analysis. `hrrr-gfs` is a blended start: HRRR's analysis
where HRRR's grid reaches, the boundary source's own start everywhere else, tapered over 300 km (the rows are in
`woof/data/initial-blends.v1.json`). `--boundary-cycle YYYY-MM-DDTHH` names the boundary run, at or before
`--cycle`; a run that does not reach the end of the forecast is refused by name. `--source` must run the staged
(mapped) chain, for example `gfs-pressure` for GFS 0.25 degree. A blend over a domain outside HRRR's grid, and a plain
initial source whose grid does not hold the domain, are refused before any download.

```sh
woof domain --point 35.5,-97.5 --root-dx 3 --grid 518x380 --hours 3 --cycle 2026-11-18T06 \
  --source gfs-pressure --initial-source hrrr-gfs --boundary-cycle 2026-11-18T00
```
