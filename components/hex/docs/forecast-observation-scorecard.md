# Forecast observation scorecard

`woof hex score RUN/fc` compares every retained history frame with radiosondes, surface stations, MRMS rain and the GFS
and IFS forecasts of the same cycle, and writes `RUN/fc/observation-scorecard/scorecard.json` and `scorecard.md`. It
uses the CPU and no card.

A forecast is scored only when it is asked for, because the comparison downloads gigabytes that the forecast itself does
not need: 3.0 GB for a 24 h global run with hourly history. At most 1.7 GB of it lay on the disk at a time (120 km,
25 frames, two hours scored at once). Fetching the globe's station list alone takes 9 minutes, at the archive's pace. Three
ways to ask:

| command | what it does |
|---|---|
| `woof hex score RUN/fc` | scores a finished run, with the region and settings the run was made with |
| `woof hex global ... --score`, `woof hex country ... --score` | scores the run as the command's last stage |
| `woof hex global ... --stage score`, `woof hex country ... --stage score` | scores a finished run folder of that command |

Each says what it will download, how much of it is on the disk at a time and about how long it takes before it fetches
anything, works inside the command, and says each hour it has scored. Ctrl-C ends it and its downloads. A run that was
not scored ends with the line that scores it, and nothing is left running.

**Disk.** From each GFS and IFS file only the messages the score reads are fetched (55 of about 548 MB and 36 of 142 MB), and
each file is deleted once no later hour reads it. Scoring leaves 5 GB of the disk free: with less room it scores fewer
hours at once, and when even one does not fit it says so and fetches nothing. It stops when the disk fills meanwhile. The hours
scored before a stop stay in the scorecard; the others say why they are missing. A plain `kill` ends it the same way.

**Slow lines.** On a 16 Mbit/s line the radiosonde archive ran into its reader's time limit; the scorecard then says so and
the other sources are scored. `--timeout` gives each other download more than its 180 seconds. `--config` adds to the
settings the run was made with.

The native scorer must be built once against the engine's existing Rust
workspace. On a compute box:

```sh
python tools/build_obs_scorecard.py --engine ENGINE --out PRIVATE_BUILD --install
woof hex score RUN/fc
```

`--install` stages the binary under `woof/hex/libexec`, already included by the
package-data rule. Set `WOOF_HEX_OBS_SCORECARD` to an explicit native build
when running without staging it. No engine file is modified. No forecast is
started by scoring. Missing bridge binaries produce an explicit `NOT_MEASURED`
receipt. A score command returns 3 for incomplete coverage; forecast completion
retains its own return code.

Raw observations use `rw_obs::ncep_bufr` and `rw_obs::prepbufr`, the libraries
behind `rw_prepbufr`, plus `rw_asos` and `rw_mrms`.
Native netcrust and rustwx-io read forecast NetCDF and reference GRIB. Surface
wind is vector RMSE with speed bias. Station pressure comes from the native
ASOS altimeter inversion, never a comparison of station pressure with MSLP.
The station terrain difference must be at most 50 m before the hydrostatic
height adjustment is used. The 2 m temperature and dew point are moved from the
model's ground to the station's, for hex and for every reference that carries its terrain (each row's
`station_height` says which): 0.0065 K a metre for temperature, the rate of
WMO-No. 485, and 0.0012 for dew point, our choice (air lifted with its moisture
loses about 0.0018). A report farther than 50 hPa from hex and from every
reference is a mistyped one; it is left out and named under `gross_errors`.

Radiosonde QC, balloon drift coordinates, sensible-temperature conversion,
three-cell gnomonic weights and pressure interpolation are taken from
the observation referee's own script (obsref.py). Geometry is matched by spherical
position, so an ordered init can accompany an original-order history. All
sixteen mandatory levels have explicit rows. Height uses the original
referee's zgrid layer-midpoint operator. This remains an operator limitation.
The global GDAS dump needs a streaming native HTTP copy and the direct library
entry point because the old prepBUFR door has RAP-era transport/size bounds.
Reference levels absent from a public GRIB subset use log-pressure interpolation
between published bracketing pressure levels, with no extrapolation.

Precipitation intervals follow the common history/reference cadence. Six-hourly histories
are compared with six hourly MRMS QPE grids, not one hourly grid. The Rust
reader validates pack digests, units, masks and every interval endpoint. The
default is MRMS MultiSensor QPE Pass1; product selection is metadata.
The existing engine's paired FSS routine scores 1, 5 and 10 mm interval totals
at 30, 90 and 180 km full neighborhood widths, with complete common support.
Hourly histories use three-hour windows beside the default three-hourly IFS
archive. A configuration may set `precipitation_interval_hours` explicitly.
The fixed CONUS comparison lattice is 0.125 degrees, 125W to 66W and 22N to
50N. Widths use spacing at 36N and the receipt records actual rounded widths.
This latitude-dependent scale approximation and the point resampling do not
support a conservative precipitation-budget claim.

GFS and IFS forecasts use the forecast's initialization and lead. Secondary
analysis columns use step zero at the verifying time and can assimilate the
same reports. Missing reference fields stay visible and never erase hex's
available measurements. Every measured comparison uses common finite support
among the available arms. Station-block squared-error differences retain the
paired referee diagnostic. A single cycle does not establish independent-event
significance, even with many stations.

`--config metadata.json` can supply reference rows, public URL templates,
thresholds/scales, and decoded observation/reference paths by valid time.
Adding another model is a reference metadata row using the same native reader.
`--leads 12,24` selects an inspection window without changing its preceding
accumulation boundary. JSON carries every measured lead; the compact table
shows the latest measured lead per quantity, with counts.

Acquired inputs are private to the command and are deleted after the receipts
are extracted. The scorecard lists every deleted file and its bytes. Caller
histories, init files and decoded inputs are never deleted. Logs and native
receipts are retained. Failed sources are explicit missing rows, including
observations not yet posted for a future valid time.

**A live cycle.** Its observations arrive hours after the forecast ends. Score it later with `woof hex score`.
`WOOF_HEX_OBSERVATION_SCORING=background` leaves a CPU-only scorer at work after the forecast command has ended.
Nothing else does. The command then says so, with the process id, the size and how to stop it. That process scores each
hour as its reports arrive;
the default wait is seven hours after valid time for the global GDAS dump and
is configurable with `observation_delay_hours`. A `.keep` marker names the
required history frames, and a hardlink holds the init without a second prepared
copy. The worker releases its own link and marker after writing the receipt.
On different filesystems the original init remains a stated input dependency.
`WOOF_HEX_OBSERVATION_SCORING=off` (`--skip score` on a command) turns scoring off where a script asks for it.

Local parameter encodings and unit conversions are table rows in
`woof/hex/data/observation-grib-parameters.json`. ECMWF's local total-precipitation
encoding is in metres and is converted to mm using its
[parameter definition](https://codes.ecmwf.int/grib/param-db/228).
Reference terrain uses the forecast cycle's step-zero geopotential. Public
mirror URLs are reference metadata; the default IFS route uses Google's mirror
and falls back to the AWS mirror.
