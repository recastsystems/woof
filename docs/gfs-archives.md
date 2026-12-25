# Historical GFS acquisition

The GFS endpoint ladder reads dated archive layouts from
`woof/authorities/rw-wps-archive-layouts.v1.json`. The Rust fetcher embeds the
same document. New hosts, path eras, date bounds, products and lead spacing
belong in that table.

Available rows:

| Transport | Product | Layout begins | Terms |
| --- | --- | --- | --- |
| gdex | GFS 0.25 degree, RDA ds084.1 / GDEX d084001 | 2015-01-15 | CC BY 4.0, attribution required |
| ncei-0p5 | NCEI 0.5 degree forecast objects, three windows | 2019-08-01 | US government data |
| ncei-1p0 | NCEI 1.0 degree forecast objects, two windows | 2019-05-16 | US government data |
| s3 | AWS GFS 0.25 degree, two path eras | 2021-01-01 | US government data |

These dates describe published layouts. They do not promise continuous
holdings. NCEI's online forecast archive is sparse. Its trees were listed on
2026-12-18 and the rows hold what the listing showed:

| Transport | NCEI tree | Cycles |
| --- | --- | --- |
| ncei-0p5 | `historical/forecast/grid-004-0.5-degree` | 2019-08-01 00Z to 2020-05-15 06Z |
| ncei-0p5 | `grid-004-0.5-degree/forecast` | 2022-11-11 00Z to 2023-11-26 12Z |
| ncei-0p5 | `grid-004-0.5-degree/forecast` | 2025-12-13 00Z on, about a week behind |
| ncei-1p0 | `historical/forecast/grid-003-1.0-degree` | 2019-05-16 00Z to 2020-05-15 06Z |
| ncei-1p0 | `grid-003-1.0-degree/forecast` | 2022-11-11 00Z to 2023-11-29 18Z |

A start outside these windows is refused by name with the doors that hold it,
before any host is asked; GDEX holds 0.25 degree GFS from 2015-01-15 on, and
ERA5 reaches further back. An analysis-only holding does not supply future
lateral boundaries. GDEX has three-hourly leads through
240 hours and twelve-hourly leads thereafter through 384.

Use the normal GFS configuration with its historical cycle and boundary
cadence. `woof go CONFIG --readiness --whole-cycle` asks for every object in
that window. A dated archive `--dry-run` performs the same check before planning.
Missing objects return waiting (75); an unreachable host stays unknown rather
than being counted absent. `--no-probe` is explicitly a schedule-only answer.

The default ladder selects a dated archive for old cycles. Pin `--transport
gdex`, `ncei-0p5`, or `ncei-1p0` when a specific product is required. Pinning an
archive selects full-file acquisition automatically. Rust downloads and
validates the GRIB envelopes. The Rust ingest bridge checks actual geometry,
required pressure/surface fields, times and scan order. A manifest records the
served URL, product, terms, digests and message counts. Local series filenames
are stable identifiers; the manifest's archive product and actual grid describe
resolution.

GDEX attribution: National Centers for Environmental Prediction, NOAA,
* NCEP GFS 0.25 Degree Global Forecast Grids Historical Archive *,
Research Data Archive / Geoscience Data Exchange, DOI
[10.5065/D65D8PWK](https://doi.org/10.5065/D65D8PWK).
The [dataset terms](https://gdex.ucar.edu/datasets/d084001/) identify
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
NCEI metadata and AWS registry links are retained beside their layout rows.

An archive admission proves acquisition capability. A real forecast and visual
inspection are required before claiming an end-to-end case result.
