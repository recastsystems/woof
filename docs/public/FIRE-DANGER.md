# Fire-danger indices and maps from a forecast

`woof fire-danger RUN` works out fire-danger indices from a finished forecast and draws a map of each.

```
woof fire-danger runs/my-forecast
```

`RUN` is the folder `woof go` or `woof run` wrote, or any folder of `wrfout` files. The command needs no GPU, but
uses one when it finds one. Results go to `RUN/fire-danger/d01` (one folder per domain):

| file | what it holds |
| --- | --- |
| `maps/` | one picture for every index and day |
| `indices.nc` | every index on a latitude-longitude grid, one time per day |
| `state.json` | the dryness left at the end, for the next forecast |
| `receipt.json` | the inputs, settings and hashes |

## What it works out

One value a day, at noon local standard time:

- Canadian Fire Weather Index system: `fwi_ffmc`, `fwi_dmc`, `fwi_dc`, `fwi_isi`, `fwi_bui`, `fwi_fwi`.
- Keetch-Byram drought index: `kbdi`, 0 to 800 hundredths of an inch.
- US National Fire Danger Rating System, 2016: dead fuel moisture at 1, 10, 100 and 1000 hours (`nfdrs_mc1` to
  `nfdrs_mc1000`), live fuel moisture (`nfdrs_live_herb`, `nfdrs_live_wood`), the growing season index (`nfdrs_gsi`),
  energy release component (`nfdrs_erc`), burning index (`nfdrs_bi`) and spread component (`nfdrs_sc`).

The indices use the forecast's 2 m temperature and humidity, 10 m wind, rain and sunshine. Maps are blank over water.

## Which forecasts it can use

- The forecast must hold at least one local noon. Noon is taken at the centre of the domain, in whole hours from UTC.
- History at least every 6 hours. Between frames, values follow straight lines and rain is spread evenly, so hourly
  history is best: a 3-hour history can miss the hottest hour.
- Indices at noon look back a full day. When the forecast starts later than the noon before, the missing hours take the
  forecast's own weather at the same time of day, without rain. Rain that fell before the start is therefore not in the
  first day's value.
- A domain that moves with a storm cannot be used. By default the command takes the finest domain that stays in place;
  `--domain N` picks another.

## Drought carries from day to day

`fwi_dmc`, `fwi_dc`, `fwi_bui`, `kbdi` and the 100 and 1000-hour fuel moistures remember weeks of weather. A first run
has no such memory, and starts from the values used at the start of a season (FFMC 85, DMC 6, DC 15, KBDI 0, dead fuel
moisture 20 %). Live fuels need the last 28 days of rain, which a first run takes from the mean yearly rain. Its fast indices (`fwi_ffmc`, `fwi_isi`, the 1 and 10-hour moistures) mean something within a day or two;
its drought indices are low in a dry season until the record is long enough.

There are three ways to give it a memory:

1. Go on from an earlier run. The next forecast must begin at or before the time the earlier one ended:

   ```
   woof fire-danger runs/monday
   woof fire-danger runs/tuesday --state runs/monday/fire-danger/d01
   ```

   The second run keeps the first one's grid and clock, and takes only the hours after it.

2. Give the drought index you know: `--initial-kbdi 450`.

3. Build the record from ERA5 before the forecast, on the same area:
   `python -m woof.fire_danger_state spinup CONFIG.json`, then `--state` with the folder it wrote. The settings are in
   `tools/rustwx/crates/fire-indices/README.md`. ERA5 is CC-BY-4.0 and must be credited.

Two runs with the same settings give the same folder: the finished result is kept and only its maps are drawn again. For
different settings, give another `--out`.

## Settings

| option | meaning |
| --- | --- |
| `--domain N` | the domain to use |
| `--out DIR` | where to write |
| `--state STATE.json` | go on from an earlier result (the file, or its folder) |
| `--initial-kbdi 0..800` | drought index at the start of a new record |
| `--annual-rain-mm MM` | mean yearly rain, which KBDI needs, as one value for every point |
| `--fuel-model V, W, X, Y or Z` | grass, grass-shrub, brush, timber (the default) or slash, for the US indices |
| `--spacing DEGREES` | distance between points; the model's own by default |
| `--no-maps` | write the indices only |

Mean yearly rain is the 1991-2020 mean of GPCP v2.3 at 2.5 degrees (Adler et al. 2003; NOAA PSL). It does not see single
mountain ranges; where you know the yearly rain, `--annual-rain-mm` is better.

## Checks

The index equations are independent code from the published papers. The US energy release, burning and spread components
match vectors compiled from the USDA Forest Service's public-domain module for all five fuel models. The dead fuel
moisture is our own solver of Nelson's equations and is not the reference program's output digit for digit. Sources and
licences are in `tools/rustwx/crates/fire-indices/SOURCES.md`.
