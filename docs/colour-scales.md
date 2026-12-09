# Colour scales of a run's maps

## One scale for the whole run (the default)

Most maps are drawn on a fixed colour scale: the same colours mean the same
values on every map. A few follow their field, because on the fixed scale they
would draw one flat colour or saturate:

| product | when its scale follows the field |
| --- | --- |
| `2m_temperature` and every map filled with 2 m temperature | a grid of 250 km or less (a nest, a moving grid, a downscaled grid), or a larger grid whose field spans less than 12 F |
| isobaric temperature fills (200 to 925 hPa) | a field outside the level's fixed ladder (tropical 300 hPa air) |
| `10m_wind_speed_and_direction`, `mslp_10m_winds`, `gefs_avg_mslp_10m_winds` | a wind stronger than the ladder's top (60 kt) |

For these, the renderer chooses the scale **once per run**, from the first
frame it draws, and draws every later frame of the run on the same scale:

- 2 m temperature on the small grids: the first frame's 2nd and 98th
  percentiles, 30 F beyond each, rounded out to whole 5 F (a first frame
  spanning 47 to 55 F gives 15 to 85 F, in 1 F bands: about 2.4 times the
  colour per degree of the standard scale). The 30 F is room for the run to
  cool or warm, since nothing later is known when the first frame is drawn: a
  1 km nest of the 1 Feb 2026 Florida freeze started at 53 to 61 F and reached
  21 to 43 F by dawn, inside its 20 to 95 F scale. Every grid of 250 km or less
  in the run shares that one scale, so the nests' loops compare colour for
  colour. A larger grid keeps the standard -60 to 120 F scale unless its own
  first frame spans less than 12 F.
- When you know the range you want (a narrow-range nest, a loop you will
  compare with another run), set it: `--scale 2m_temperature=20:45:1` gives
  far more colour per degree than any range chosen before the run is over.
- Isobaric temperature: the fixed ladder, moved once onto the first frame's
  field if that lies outside it.
- Surface wind: the fixed ladder, or, when the first frame is already stronger
  than its top, a ladder past that wind with 20 kt to spare.

A later frame whose field leaves the held range takes the end colours, under
the colour bar's arrows; the colour bar states the range. The first frame is
the only one the rule reads, so maps drawn as each hour lands need nothing from
the future.

The scales are kept in the run folder, `<run folder>/colour-scales/`, one small
JSON file per product and grid, so every renderer process of the run uses them:
the maps drawn as frames land, the first-frame render, the end-of-run batch, a
retry. Render the same frames into a new run folder and the scales are chosen
again from the first frame drawn there.

Before 3.0.8 each frame chose its own range. From 3.0.2 a 2 m temperature frame
whose field spanned less than 6 F switched to a shortened scale, so a loop of a
narrow-range nest switched between the standard scale and a shortened one from
frame to frame.

## Setting a scale yourself

`--scale PRODUCT=MIN:MAX[:STEP]` draws a product on a fixed range, in the units
its colour bar shows (2 m temperature in F, winds in kt). The product's own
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

These keep a range chosen from each frame. Ensemble spread maps (each frame's
99th percentile) and generic `var:NAME` planes take `--scale` like any other
product (`--scale var:T2=270:300`). The fill of a vertical cross section (its
range is named in the render receipt) and difference maps under
`--diff-table auto` have their own controls and do not read `--scale`.
