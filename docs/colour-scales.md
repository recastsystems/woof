# Colour scales of a run's maps

## Units

A run in the United States or one of its territories is drawn in US units: temperature and dewpoint in F, rain and
liquid water in inches, snow in inches. A run anywhere else is drawn in metric units: C, mm of water, cm of snow. That
goes for every map, sounding, ensemble map and side-by-side comparison of the run, and all of a run's grids share
one system: the outermost grid's centre decides. A map of the whole globe is in US units. Wind is in knots everywhere.

`--units us` or `--units metric` sets it (`woof render`, `run`, `go`, `ensemble` and `downscale`); `--units auto` is the
default. `RUSTWX_UNITS` is the environment spelling. The numbers on this page are the US ones; a metric map has the
same colours for the same weather on a bar of its own round numbers: 2 m temperature from -50 to 50 C, 24 h rain
from 0.25 to 750 mm.

Before 3.1 every map was in US units.

An ensemble's chance, paintball and spaghetti maps name their limit in the units of the field's own maps: "2 m
temperature >= 86 °F" here and ">= 30 °C" elsewhere, "wind gust >= 48.6 kt (25 m/s)", "1 h precipitation >= 0.98 in
(25 mm)". A limit that is a round number in the units it was set in, and not in the map's, has the round one behind it.
Spread maps are in those units too: a spread of 1 K is 1.8 °F. Before 3.1 limits and spreads were in K, m/s and mm.

## Ensemble maps

- **Mean, minimum, maximum, matched mean, percentiles and members' stamps** have the colours and the colour bar the
  single run's map of the field has. Where every value is under the first class the map says so ("Under 0.01 in/h
  everywhere on this map").
- **Chances** have one flat colour for each 10 %: 30 % up to 40 % is one colour, on the map and on the bar, and 90 to
  100 % the last. Only 0 % is left clear, and each grid cell has its own chance, so a storm that one member of 16 has
  shows as 6 %. A chance map with nothing on it says that no member reaches the limit.
- **Spreads** have one flat colour a class, on classes that are the field's own on every hour and run. A spread of rain,
  snow or lightning has the classes of the amount.
- **Paintball maps** fill the area where each member reaches the limit, thinly, so that two members' areas show through
  each other, and outline it in the member's colour; where lines meet, the member lowest in the list beside the
  map is on top.
  **Spaghetti maps** draw each member's own line at the limit. The key beside the map has a piece of each member's line
  before its name. A map with no line says whether no member reaches the limit, every
  member does everywhere, or how many do.
- **Members that do not cover the map alike:** a value is drawn where all members have one, the line under the title
  says so, and a thin grey line marks the edge of that area.
- **Largest values over a time** (rotation, hail, lightning) name the time: "1 h max 2-5 km updraft helicity". Maps made
  from history files alone (`woof enprod`) say "since the last output".

## The colour bar

The bar beside a map shows the colours the map is drawn in. Where a map runs through many shades in one class (dewpoint,
humidity, CAPE), so does its bar, with a thin line at each class edge. Before 3.1 the bar of such a map showed each class in the
colour of its lower edge, and nearly half of the map looked one class too high.

## One scale for the whole run (the default)

Most maps are drawn on a fixed colour scale: the same colours mean the same
values on every map, frame, view and run. On a few the bar is cropped to the
field, or widened past it:

| product | when its bar follows the field |
| --- | --- |
| `2m_temperature` and every map filled with 2 m temperature | a grid of 250 km or less (a nest, a moving grid, a downscaled grid), or a larger grid whose field spans less than 12 F |
| `2m_temperature`, the heat, wet bulb and wind chill maps, `2m_dewpoint` | a field outside the standard scale (a whole globe, Antarctica, 125 F in Kuwait) |
| isobaric temperature fills (200 to 925 hPa) | a field outside the level's fixed ladder (tropical 300 hPa air) |

A cropped 2 m temperature bar shows fewer degrees, in finer bands where the
field is flat, and every temperature keeps the colour it has on the standard
-60 to 120 F scale: 70 F is the same colour on a 60 km nest, on a 3 km regional
map and on the globe. Before 3.1 the whole palette was squeezed into the
cropped range, so 70 F was icy white on one run and dark red on the next.

A bar that does not reach its field is widened, as far as -100 to 130 F for
2 m temperature and -100 F for dewpoint: the bands it has keep their values and
colours, and new colours are added beyond them. Before 3.1 the bar was moved
over the field with its colours: on one whole-globe map white was -14 F, where
a region has it at 10 F, and everything above 95 F was one purple.

The 10 m wind (`10m_wind_speed_and_direction`, the wind fill of
`mslp_10m_winds` and `gefs_avg_mslp_10m_winds`, the ensemble's 10 m wind maps
and postage stamps) is always on its fixed ladder, to 60 kt, on regional maps
and whole globes alike; a stronger wind takes the top colour under the bar's
arrow. For a hurricane, set the range: `--scale
10m_wind_speed_and_direction=0:140:10` (below). Before 3.0.16 a run whose first
frame held a wind over 60 kt stretched the ladder past it and resampled its
colours, so one hex globe run drew 0-60 kt and the same wind on another run
0-100 kt.

Each precipitation window has one scale on every map of that window, single
run and ensemble alike (the ensemble's mean, minimum, maximum, matched mean,
percentiles and postage stamps): the precipitation classes, one colour per
class, every class the same length on the bar, cut at the window's top.

| window | scale |
| --- | --- |
| 1 h (`qpf_1h`, `1h_qpf`) | 0.01 to 3 in |
| 3 h (`qpf_3h`, ensemble) | 0.01 to 6 in |
| 6 h (`qpf_6h`, `gefs_avg_6h_qpf`) | 0.01 to 8 in |
| 12 h (`qpf_12h`) | 0.01 to 15 in |
| 24 h, 48 h and the run total (`qpf_24h`, `qpf_48h`, `total_qpf`, `rain_total`) | 0.01 to 30 in |

An amount above a window's top takes the top class's colour under the bar's
arrow. Before 3.0.16 a single run's 1 h map ran to 15 in while the ensemble's
ran to 3 in.

For these, the renderer chooses the scale **once per run**, from the first
frame it draws, and draws every later frame of the run on the same scale:

- 2 m temperature on the small grids: the first frame's 2nd and 98th
  percentiles, 30 F beyond each, rounded out to whole 5 F (a first frame
  spanning 47 to 55 F gives 15 to 85 F, in 1 F bands). The 30 F is room for the run to
  cool or warm (17 C on a metric map), since nothing later is known when the first frame is drawn: a
  1 km nest of the 1 Feb 2026 Florida freeze started at 53 to 61 F and reached
  21 to 43 F by dawn, inside its 20 to 95 F scale. Every grid of 250 km or less
  in the run shares that one scale, so the nests' loops compare colour for
  colour. A larger grid keeps the standard -60 to 120 F scale unless its own
  first frame spans less than 12 F.
- When you know the range you want (a narrow-range nest, a loop you will
  compare with another run), set it: `--scale 2m_temperature=20:45:1` gives
  far more colour per degree than any range chosen before the run is over.
- Isobaric temperature: the fixed ladder, widened once past the first frame's
  field if that lies outside it.

A later frame whose field leaves the held range takes the end colours, under
the colour bar's arrows; the colour bar states the range. The first frame is
the only one the rule reads, so maps drawn as each hour lands need nothing from
the future.

The scales are kept in the run folder, `<run folder>/colour-scales/`, one small
JSON file per product and grid, so every renderer process of the run uses them:
the maps drawn as frames land, the first-frame render, the end-of-run batch, a
retry. Render the same frames into a new run folder and the scales are chosen
again from the first frame drawn there.

A run resumed from a checkpoint (`woof go --restart`, `woof run --met-em` or
`--wrfinput` with `--restart`, `woof sim --restart`) draws into a map folder of
its own, which starts with every scale the run that wrote the checkpoint held:
the run folder's first, then each earlier segment's. A resumed run's maps are
on the same scales as the hours before the checkpoint. The run that wrote the
checkpoint is found next to it, so a first leg drawn with `--render-dir`
somewhere else is not found, and the resumed run chooses its own scales from
its first frame. Before 3.0.16 every resumed run chose its own.

Before 3.0.8 each frame chose its own range. From 3.0.2 a 2 m temperature frame
whose field spanned less than 6 F switched to a shortened scale, so a loop of a
narrow-range nest switched between the standard scale and a shortened one from
frame to frame.

## Setting a scale yourself

`--scale PRODUCT=MIN:MAX[:STEP]` draws a product on a fixed range, in the units
its colour bar shows (2 m temperature in F in the United States and in C
elsewhere, winds in kt). The product's own
colours are spread over the range, cold end to warm end, with arrows at both
ends. Without a step the range is cut in about 20 bands on a 1, 2 or 5 step.

`--scale PRODUCT=standard` keeps a product's standard scale, with nothing
fitted to a field. `--scale all=standard` does that for every product.

Repeat the option for more products. A malformed value is refused by name
before anything is drawn; a product name no picture was drawn for is named in
a note at the end of the render. Product names are the folder names under each
domain (`2m_temperature`, `2m_dewpoint`, `10m_wind_speed_and_direction`, ...;
`woof render --list-products` lists them).

```text
# a freeze night on a coastal nest, the same 25-55 F scale in every frame
woof render run-folder/wrfout --scale 2m_temperature=25:55:1

# the same for every map of a forecast, as each frame lands and at the end
woof go florida.toml --scale 2m_temperature=25:55:1

# a downscaled child
woof downscale PARENT_RUN --out child --scale 2m_temperature=25:55:1 ...

# the standard -60..120 F scale on every frame, nothing fitted
woof render run-folder/wrfout --scale 2m_temperature=standard

# every product on its standard scale
woof go florida.toml --scale all=standard
```

`woof run` takes the same option. `RUSTWX_SCALES` is the environment spelling
(terms separated by `;`, for example
`RUSTWX_SCALES="2m_temperature=25:55:1;2m_dewpoint=standard"`), which every
render a process starts inherits. From Python:

```python
from pathlib import Path
from woof.render import render_wrfouts_rust

written, failures, skipped = render_wrfouts_rust(
    sorted(Path("run/wrfout").glob("wrfout_d03_*")),
    products="2m_temperature", timeidx=None, outdir=Path("maps"), size=None,
    scales=["2m_temperature=25:55:1"])
```

## Not held

These keep a range chosen from each frame. Generic `var:NAME` planes take
`--scale` like any other product (`--scale var:T2=270:300`). The fill of a vertical cross section (its
range is named in the render receipt) and difference maps under
`--diff-table auto` have their own controls and do not read `--scale`.
