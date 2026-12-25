# Soundings from a run

`woof soundings` draws the website sounding window from ordinary WRF history files or rw-store sounding volumes. It accepts a single run or an ensemble with `members/<member-id>/` directories. No cycling or assimilation directory structure is required.

```sh
woof soundings ./run --point point-a=35,-97 --point point-b=36,-98
```

A single forecast draws one sounding for each point and hour, on the model's own levels. An ensemble draws its mean and an all-member view every hour, and for a run folder that lists its members (`ensemble-run.json`) each member as well, which the page's picker shows. `--mode` draws exactly what it names. The all-member view includes thin temperature/dewpoint profiles and hodographs, a P10–P90 envelope, and the mean profile. Each window includes the original parcel, wind/shear, severe-weather, thermodynamic and other diagnostic panels.

The tables under an ensemble view are the indices of the members' averaged profile, and the picture says so. Averaging the profiles smooths the inversion and the wind shear, so these values can lie far below the members' own: 126 J/kg of mixed-layer CAPE against a member mean of 488 at 35.70N 98.11W, 23 December 2026 01Z. The small table beside the hodograph gives the members' own median and their 10th to 90th percentiles; the JSON beside each picture carries the same figures with mean, lowest and highest under `member_spread`.

```sh
woof soundings ./run --point 35,-97 --mode mean --mode all --mode member000 \
  --out ./render --setting theme=light
```

`--mode mean` is the mean alone, `--mode all` the all-member view, `--mode members` one picture for each member, and a member directory name that member. For a deterministic run the identifier is `det`. `--domain d01` selects one domain. `--interval-minutes 60` samples the available valid times hourly from the first time; it does not synthesize missing forecast times. An hour one member lacks is left out, and so is a point that lies off a domain; both are printed and listed in the manifest's `not_drawn` rows, and everything else is drawn.

A global forecast's run folder holds several grids: the globe, the continents and, on a zoom globe, its fine region. Each point is drawn from the finest grid that covers it, and the files go under that grid's name (`RUN/render/<grid>/soundings/<valid-day>/`). `--domain global` draws from one grid.

An airport or sounding site can be named by its code: an airport's ICAO or IATA code (`--station KOUN`, `--station OUN`) or a radiosonde site's WMO number (`--station 72357`). The codes come from a table built into woof from two public-domain lists, OurAirports (10,332 airports with an ICAO code) and NOAA's IGRA v2 station list (1,067 sounding sites that reported in or after 2015); `python -m tools.build_station_table` rebuilds it. A point can also be given directly as `--station NAME=LAT,LON`, or looked up in a JSON station catalogue given with `--stations`, whose IDs come first:

```json
{"TEST": [35.0, -97.0]}
```

```sh
woof soundings ./run --station TEST --stations ./stations.json
```

Files go to `RUN/render/<domain>/soundings/<valid-day>/`, or the same layout beneath `--out`. The daily `index.html` shows the sequence. Each PNG has JSON containing the profile, indices and the site's diagnostic tables; the all-member JSON also contains individual profiles and percentiles. `soundings-manifest.json` records pictures and render timings.

To request the product as part of an ensemble run, add this to its run configuration:

```toml
[ensemble]
members = 2
sounding_points = ["point-a=35,-97", "point-b=36,-98"]
```

The soundings are cut from each member's column store, which every ensemble writes, after the forecast completes; whole member history files are kept only with `keep_member_files = true` (or with `WOOF_COLUMNS=off`, which leaves no store to cut from). Points off every domain are named before the first member starts, and a sounding that cannot be drawn is a note in `ensemble-run.json`, never a failed run. Other source and ensemble options still apply.

The adapter reads NetCDF in Rust, rotates WRF grid-relative winds before bilinear sampling, converts WRF water-vapour mixing ratio to dewpoint, and includes surface anchors and pressure vertical velocity. Ensemble statistics use a common log-pressure ladder without extrapolating below ground or above the model. rw-store inputs use physical exact-time metadata or a recognizable UTC run origin for older whole-hour stores.

The renderer is the ported egui/wgpu website window, including sharprs/sharppyrs, rather than a separate chart implementation. Packages include `rw_soundings`. For a source build:

```sh
cd tools/rustwx
cargo build --offline --locked --release -p rw-soundings
```

A batch of up to 8 pictures per CPU thread (32 with the default 4 threads) draws on the built-in CPU rasteriser on those threads, without starting a GPU device. A larger batch renders on a high-performance GPU through Vulkan (Metal or DX12 on macOS and Windows), then GL, and otherwise on the CPU rasteriser, so a headless server with no graphics stack still draws every picture. On Linux, GPU rendering needs the Vulkan loader, which some server and cloud images leave out:

```sh
sudo apt-get install -y libvulkan1     # Debian/Ubuntu; dnf install vulkan-loader on RHEL/Fedora
```

`woof doctor` names the device large batches will use (`rw_soundings --probe-device` prints the same line). `GPUWM_SOUNDINGS_RENDERER=cpu` forces the CPU rasteriser for every batch and `GPUWM_SOUNDINGS_RENDERER=gpu` puts every batch on the GPU and refuses to run without a GPU device. Both dark (default) and light themes use contrasting diagnostic headers and map outlines.
