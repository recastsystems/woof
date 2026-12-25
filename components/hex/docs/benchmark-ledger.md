# GPU forecast benchmarks: the ledger

The measurements below were made on earlier releases, each with its receipt. The recipe for the current speed rows is [benchmarks.md](benchmarks.md).

The global benchmarks use the 21 May 2024 00 UTC cycle and hourly history output. The regional case covers southern California on 30 November 2026 at 12 UTC. Cold runs start with empty kernel caches. Warm runs repeat the forecast with those caches populated.

Experimental fast mode (`GPUWM_FWD_SPEED=1`) uses binary32 GFS physics state, faster physics and dynamics kernels, and a faster history writer. The binary32 pool can also run by itself with the speed switch off. In the experimental 60 km comparison the root-mean-square difference from default at hour 24 was 0.19 m/s in the eastward 10 m wind and 8.5 Pa in surface pressure. Accumulated convective rain differed by 0.26 mm at hour 6 and 1.32 mm at hour 24. On the 30 km two-card build at hour 6, the RMS differences were 0.070 m/s in eastward 10 m wind and 3.25 Pa in surface pressure. On the 3 km regional mesh with hex revision 07bbe6e98, the RMS potential-temperature difference at hour 1 was 0.0076 K. [Field comparison](https://github.com/recastsystems/gpuwm-hex/tree/v0.8.0/tree/benchmarks/receipts/field-differences.json)

Every timing in the tables comes from an untraced run on reserved cards. In the ledger, SHARED-CARD also covers submissions whose reservation could not be verified. Blank cells have no qualifying measurement. The default and fast columns report mean seconds per forecast hour over the stated window. The day projection multiplies the hourly statistic by 24 and converts to minutes. Step sums exclude startup and file writing. Hourly publication intervals include writing. Both output clocks start at command launch. Historical runs used final file modification times as a proxy for completion. New runs observe writer closes and atomic renames. If a file arrives from outside the watched directory or by a hard link, its publication time supplies the output clock and its close time stays empty. The regional runs include history, diagnostics and the vertical grid. Peak memory is sampled once per second on each card from launch to the last output; later samples are recorded but not required.

## gfs_v17 at 60 km

A ratio requires both modes on the same engine and hex revisions. The 127-level run has a finite-output receipt and no qualifying timing. The archived pool-only timings used shared allocations. [127-level release receipt](https://github.com/recastsystems/gpuwm-hex/tree/v0.8.0/tree/benchmarks/receipts/global-60-l127.json) · [Earlier 127-level run](https://github.com/recastsystems/gpuwm-hex/tree/v0.8.0/tree/benchmarks/receipts/submitted-60-l127.json) · [Binary32 pool receipt](https://github.com/recastsystems/gpuwm-hex/tree/v0.8.0/tree/benchmarks/receipts/global-60-pool-straight.json)

x1.163842, 163,842 cells, 55 levels, 360 s step. The runs used NVIDIA RTX PRO 6000 Blackwell Server Edition cards (96 GB each).

| Cache | Levels | Configuration | Cards | Forecast hours | Default s/h | Fast s/h | Default / fast | Hex revision | Receipts |
|---|---|---|---|---|---|---|---|---|---|
| cold | 55 | standard | 1 | 2–24 | 7.26 |  |  | 0037af998 | [default](https://github.com/recastsystems/gpuwm-hex/tree/v0.8.0/tree/benchmarks/receipts/global-60-cold.json) |
| warm | 55 | standard | 1 | 2–24 | 6.74 |  |  | 0037af998 | [default](https://github.com/recastsystems/gpuwm-hex/tree/v0.8.0/tree/benchmarks/receipts/global-60-warm.json) |
| cold | 55 | standard | 1 | 2–24 | 6.85 | 3.15 | 2.17× | 4aae3584d | [default](https://github.com/recastsystems/gpuwm-hex/tree/v0.8.0/tree/benchmarks/receipts/verification-60-b60-def-cold.json) / [fast](https://github.com/recastsystems/gpuwm-hex/tree/v0.8.0/tree/benchmarks/receipts/verification-60-b60-fwd-cold.json) |
| warm | 55 | standard | 1 | 2–24 | 6.67 | 3.13 | 2.13× | 4aae3584d | [default](https://github.com/recastsystems/gpuwm-hex/tree/v0.8.0/tree/benchmarks/receipts/verification-60-b60-def-warm.json) / [fast](https://github.com/recastsystems/gpuwm-hex/tree/v0.8.0/tree/benchmarks/receipts/verification-60-b60-fwd-warm.json) |
| cold | 55 | standard | 1 | 2–24 |  | 3.29 |  | d21609d25 | [fast](https://github.com/recastsystems/gpuwm-hex/tree/v0.8.0/tree/benchmarks/receipts/verification-60-on-cold.json) |
| warm | 55 | standard | 1 | 2–24 |  | 3.22 |  | d21609d25 | [fast](https://github.com/recastsystems/gpuwm-hex/tree/v0.8.0/tree/benchmarks/receipts/verification-60-on-warm.json) |

| Mode | Cache | Run length (h) | State | First output (s) | Last output (s) | Steady min/day | Peak MiB per card | Hex revision |
|---|---|---|---|---|---|---|---|---|
| [default](https://github.com/recastsystems/gpuwm-hex/tree/v0.8.0/tree/benchmarks/receipts/global-60-cold.json) | cold | 24 | binary64 | 494.5 | 673.1 | 2.9 | 43,165 | 0037af998 |
| [default](https://github.com/recastsystems/gpuwm-hex/tree/v0.8.0/tree/benchmarks/receipts/global-60-warm.json) | warm | 24 | binary64 | 183.5 | 347.6 | 2.7 | 38,921 | 0037af998 |
| [default](https://github.com/recastsystems/gpuwm-hex/tree/v0.8.0/tree/benchmarks/receipts/verification-60-b60-def-cold.json) | cold | 24 | binary64 | 456.8 | 623.8 | 2.74 | 40,209 | 4aae3584d |
| [fast](https://github.com/recastsystems/gpuwm-hex/tree/v0.8.0/tree/benchmarks/receipts/verification-60-b60-fwd-cold.json) | cold | 24 | binary32 | 433.1 | 510.8 | 1.26 | 43,831 | 4aae3584d |
| [default](https://github.com/recastsystems/gpuwm-hex/tree/v0.8.0/tree/benchmarks/receipts/verification-60-b60-def-warm.json) | warm | 24 | binary64 | 175.7 | 338.1 | 2.67 | 38,889 | 4aae3584d |
| [fast](https://github.com/recastsystems/gpuwm-hex/tree/v0.8.0/tree/benchmarks/receipts/verification-60-b60-fwd-warm.json) | warm | 24 | binary32 | 106.1 | 183.7 | 1.25 | 44,025 | 4aae3584d |
| [fast](https://github.com/recastsystems/gpuwm-hex/tree/v0.8.0/tree/benchmarks/receipts/verification-60-on-cold.json) | cold | 24 | binary32 | 449.9 | 531.9 | 1.32 | 44,025 | d21609d25 |
| [fast](https://github.com/recastsystems/gpuwm-hex/tree/v0.8.0/tree/benchmarks/receipts/verification-60-on-warm.json) | warm | 24 | binary32 | 110.1 | 190.2 | 1.29 | 44,025 | d21609d25 |

**Time to the first file and the first map.** The rates above leave out the start: at 60 km the first history file of
the fast warm run came 106 to 110 s after the command, longer than the 78 to 80 s the other 24 hours took. The global,
country and variable-resolution doors draw each hour's maps as the hour is written. In 0.7.13 `woof hex forecast` made
its maps only in a processor-only process started when the last hour was written, so its first map followed the whole
forecast; in 0.8.0 that process starts with the forecast and draws each hour as it is written. One run of the 0.7.13
order on a build before 0.8.0, not a reserved-card row: `woof hex forecast` with the plain 60 km default
(`convection_permitting`) from a start already made (GFS 5 May 2025 00 UTC), warm caches, 2 hours with maps, on a 96 GB
card whose other forecasts were held still from its first step, the machine's processors loaded about twice over. The first history file was
written 84.4 s after the command started (5.7 s before the door, 42.9 s building the forecast, then the first file's
write beside the first steps), the last at 96.4 s; the forecast ended at 103.8 s, the first map came at 152.2 s, and
the last of 923 maps and 24 point pictures at 445.9 s. One run of the order of 0.8.0, on a build before it and on a 32 GB card: `woof hex forecast`
with `hrrrv5` from a 60 km start already made (GFS 31 Mar 2023 12 UTC), 3 hours with maps. The first history file was
written 26.7 s after the command started and the first map came at 40.2 s, before the command ended at 46.5 s; the
whole-run pass made only the maps over all hours and the point pictures, and the last of 1,389 pictures came at 142.0 s.
A forecast whose start file lacks fields its physics needs no
longer copies the whole start file before completing it (1.74 GB at 60 km).

The partition proof includes checkpoint and boundary checks. A reused cache has an unknown warm-up history. Rates are medians of complete hourly step sums after the first integrated hour in each invocation.

| Hex revision | Ranks / cards | Run | Cache | Hours | Median s/h | Peak MiB per card |
|---|---|---|---|---|---|---|
| [793ae772a](https://github.com/recastsystems/gpuwm-hex/tree/v0.8.0/tree/benchmarks/receipts/partition-60-793ae77-p3o.json) | 3 / 1 | checkpoint proof | reused | 2 | 14.93 | 72,581 |
| [793ae772a](https://github.com/recastsystems/gpuwm-hex/tree/v0.8.0/tree/benchmarks/receipts/partition-60-793ae77-p4o.json) | 4 / 1 | checkpoint proof | reused | 2 | 16.18 | 83,067 |
| [0037af998](https://github.com/recastsystems/gpuwm-hex/tree/v0.8.0/tree/benchmarks/receipts/partition-60-0037af9-p2s.json) | 2 / 1 | checkpoint proof | reused | 2 | 15.71 | 60,772 |
| [0037af998](https://github.com/recastsystems/gpuwm-hex/tree/v0.8.0/tree/benchmarks/receipts/partition-60-0037af9-p3o.json) | 3 / 1 | checkpoint proof | reused | 2 | 16.85 | 72,791 |
| [0037af998](https://github.com/recastsystems/gpuwm-hex/tree/v0.8.0/tree/benchmarks/receipts/partition-60-0037af9-p4o.json) | 4 / 1 | checkpoint proof | reused | 2 | 16.68 | 82,885 |
| [793ae772a](https://github.com/recastsystems/gpuwm-hex/tree/v0.8.0/tree/benchmarks/receipts/partition-60-793ae77-p2s-repeat.json) | 2 / 1 | checkpoint proof | reused | 2 | 17.96 | 60,926 |
| [793ae772a](https://github.com/recastsystems/gpuwm-hex/tree/v0.8.0/tree/benchmarks/receipts/partition-60-793ae77-p3o-repeat.json) | 3 / 1 | checkpoint proof | reused | 2 | 13.68 | 72,737 |
| [793ae772a](https://github.com/recastsystems/gpuwm-hex/tree/v0.8.0/tree/benchmarks/receipts/partition-60-793ae77-p3s-repeat.json) | 3 / 3 | checkpoint proof | reused | 2 | 9.57 | 24,241 / 24,740 / 24,848 |
| [793ae772a](https://github.com/recastsystems/gpuwm-hex/tree/v0.8.0/tree/benchmarks/receipts/partition-60-793ae77-p4o-repeat.json) | 4 / 1 | checkpoint proof | reused | 2 | 16.36 | 83,277 |
| [793ae772a](https://github.com/recastsystems/gpuwm-hex/tree/v0.8.0/tree/benchmarks/receipts/partition-60-793ae77-p4s-repeat.json) | 4 / 4 | checkpoint proof | reused | 2 | 9.67 | 19,967 / 21,102 / 20,482 / 20,516 |

## gfs_v17 at 30 km

The two-card comparison uses the shape-enabled build recorded in both receipts. Each ratio divides the default mean hourly step sum by the fast mean over the same forecast hours.

x1.655362, 655,362 cells, 55 levels, 180 s step. The runs used NVIDIA RTX PRO 6000 Blackwell Server Edition cards (96 GB each).

| Cache | Levels | Configuration | Cards | Forecast hours | Default s/h | Fast s/h | Default / fast | Hex revision | Receipts |
|---|---|---|---|---|---|---|---|---|---|
| warm | 55 | standard | 2 | 2–6 | 26.24 | 16.48 | 1.59× | 4aae3584d | [default](https://github.com/recastsystems/gpuwm-hex/tree/v0.8.0/tree/benchmarks/receipts/verification-30-b30-def-warm.json) / [fast](https://github.com/recastsystems/gpuwm-hex/tree/v0.8.0/tree/benchmarks/receipts/verification-30-b30-fwd-warm.json) |
| cold | 55 | standard | 2 | 2 | 26.91 | 16.44 | 1.64× | 4aae3584d | [default](https://github.com/recastsystems/gpuwm-hex/tree/v0.8.0/tree/benchmarks/receipts/verification-30-m30-off.json) / [fast](https://github.com/recastsystems/gpuwm-hex/tree/v0.8.0/tree/benchmarks/receipts/verification-30-m30-on.json) |
| cold | 55 | standard | 2 | 2–6 | 26.82 | 16.42 | 1.63× | 4aae3584d | [default](https://github.com/recastsystems/gpuwm-hex/tree/v0.8.0/tree/benchmarks/receipts/verification-30-m30b-off.json) / [fast](https://github.com/recastsystems/gpuwm-hex/tree/v0.8.0/tree/benchmarks/receipts/verification-30-m30b-on.json) |

| Mode | Cache | Run length (h) | State | First output (s) | Last output (s) | Steady min/day | Peak MiB per card | Hex revision |
|---|---|---|---|---|---|---|---|---|
| [default](https://github.com/recastsystems/gpuwm-hex/tree/v0.8.0/tree/benchmarks/receipts/verification-30-b30-def-warm.json) | warm | 6 | binary64 | 242.9 | 429.2 | 10.5 | 71,521 / 82,670 | 4aae3584d |
| [fast](https://github.com/recastsystems/gpuwm-hex/tree/v0.8.0/tree/benchmarks/receipts/verification-30-b30-fwd-warm.json) | warm | 6 | binary32 | 203.1 | 324.5 | 6.59 | 63,879 / 64,474 | 4aae3584d |
| [default](https://github.com/recastsystems/gpuwm-hex/tree/v0.8.0/tree/benchmarks/receipts/verification-30-m30-off.json) | cold | 2 | binary64 | 579.3 | 663.3 | 10.77 | 83,479 / 83,472 | 4aae3584d |
| [fast](https://github.com/recastsystems/gpuwm-hex/tree/v0.8.0/tree/benchmarks/receipts/verification-30-m30-on.json) | cold | 2 | binary32 | 556.9 | 610.5 | 6.58 | 64,231 / 64,826 | 4aae3584d |
| [default](https://github.com/recastsystems/gpuwm-hex/tree/v0.8.0/tree/benchmarks/receipts/verification-30-m30b-off.json) | cold | 6 | binary64 | 597.3 | 791.3 | 10.73 | 83,183 / 82,798 | 4aae3584d |
| [fast](https://github.com/recastsystems/gpuwm-hex/tree/v0.8.0/tree/benchmarks/receipts/verification-30-m30b-on.json) | cold | 6 | binary32 | 593.6 | 715.5 | 6.57 | 64,231 / 64,476 | 4aae3584d |

The partition proof includes checkpoint and boundary checks. A reused cache has an unknown warm-up history. Rates are medians of complete hourly step sums after the first integrated hour in each invocation.

| Hex revision | Ranks / cards | Run | Cache | Hours | Median s/h | Peak MiB per card |
|---|---|---|---|---|---|---|
| [0037af998](https://github.com/recastsystems/gpuwm-hex/tree/v0.8.0/tree/benchmarks/receipts/partition-30-0037af9-q2s.json) | 2 / 2 | checkpoint proof | reused | 2–6 | 29.61 | 83,481 / 82,712 |
| [0037af998](https://github.com/recastsystems/gpuwm-hex/tree/v0.8.0/tree/benchmarks/receipts/partition-30-0037af9-q3n.json) | 3 / 3 | checkpoint proof | reused | 2–6 | 19.64 | 59,813 / 61,464 / 59,742 |
| [0037af998](https://github.com/recastsystems/gpuwm-hex/tree/v0.8.0/tree/benchmarks/receipts/partition-30-0037af9-q3nr.json) | 3 / 3 | checkpoint resume | reused | 5–6 | 19.96 | 60,483 / 61,530 / 60,246 |
| [0037af998](https://github.com/recastsystems/gpuwm-hex/tree/v0.8.0/tree/benchmarks/receipts/partition-30-0037af9-q4h.json) | 4 / 2 | checkpoint proof | reused | 2–6 | 30.68 | 90,680 / 90,477 |
| [793ae772a](https://github.com/recastsystems/gpuwm-hex/tree/v0.8.0/tree/benchmarks/receipts/partition-30-793ae77-q2r-repeat.json) | 2 / 2 | checkpoint resume | reused | 5–6 | 28.76 | 84,067 / 83,922 |
| [793ae772a](https://github.com/recastsystems/gpuwm-hex/tree/v0.8.0/tree/benchmarks/receipts/partition-30-793ae77-q2s-repeat.json) | 2 / 2 | checkpoint proof | reused | 2–6 | 28.74 | 83,137 / 83,324 |
| [793ae772a](https://github.com/recastsystems/gpuwm-hex/tree/v0.8.0/tree/benchmarks/receipts/partition-30-793ae77-q3n-repeat.json) | 3 / 3 | checkpoint proof | reused | 2–6 | 19.58 | 60,005 / 60,222 / 59,824 |
| [793ae772a](https://github.com/recastsystems/gpuwm-hex/tree/v0.8.0/tree/benchmarks/receipts/partition-30-793ae77-q3nr-repeat.json) | 3 / 3 | checkpoint resume | reused | 5–6 | 19.93 | 60,107 / 61,722 / 60,126 |

## gfs_v17 at 15 km

The runs in the tables use the binary32 pool (`WOOF_GFS_V17_FP32_POOL=1`) with the speed switch off. Their forecast files were not kept, so they have no non-finite count.

The requested four-card mesh has 2,621,442 cells, 55 levels and a 90 s step. The submitted warm runs used the binary32 pool on four 96 GB cards. Their run receipts omit the allocation grant and installed revisions. The binary64 default arm exited before writing a forecast. Fast mode at 15 km is not part of 0.7.0. [Pool only](https://github.com/recastsystems/gpuwm-hex/tree/v0.8.0/tree/benchmarks/receipts/m15-base-fp32pool-warm.json) · [Fast](https://github.com/recastsystems/gpuwm-hex/tree/v0.8.0/tree/benchmarks/receipts/m15-cand-fast-warm.json) · [Default refusal](https://github.com/recastsystems/gpuwm-hex/tree/v0.8.0/tree/benchmarks/receipts/m15-cand-off-refusal.json)

x1.2621442, 2,621,442 cells, 55 levels, 90 s step. The runs used NVIDIA RTX PRO 6000 Blackwell Server Edition cards (102.64 GB each).

| Cache | Levels | Configuration | Cards | Forecast hours | Default s/h | Fast s/h | Default / fast | Hex revision | Receipts |
|---|---|---|---|---|---|---|---|---|---|
| cold | 55 | pool only | 4 | 2–3 | 103.78 |  |  | e652bf183 | [default](https://github.com/recastsystems/gpuwm-hex/tree/v0.8.0/tree/benchmarks/receipts/release-15-pool-1-cold.json) |
| cold | 55 | pool only | 4 | 2–3 | 103.49 |  |  | e652bf183 | [default](https://github.com/recastsystems/gpuwm-hex/tree/v0.8.0/tree/benchmarks/receipts/release-15-pool-2-cold.json) |

| Mode | Cache | Run length (h) | State | First output (s) | Last output (s) | Steady min/day | Peak MiB per card | Hex revision |
|---|---|---|---|---|---|---|---|---|
| [default](https://github.com/recastsystems/gpuwm-hex/tree/v0.8.0/tree/benchmarks/receipts/release-15-pool-1-cold.json) | cold | 3 | binary32 | 950.23 | 1,299.46 | 41.51 | 96,713 / 96,666 / 95,262 / 95,886 | e652bf183 |
| [default](https://github.com/recastsystems/gpuwm-hex/tree/v0.8.0/tree/benchmarks/receipts/release-15-pool-2-cold.json) | cold | 3 | binary32 | 915.7 | 1,276.11 | 41.4 | 96,905 / 96,658 / 96,218 / 96,552 | e652bf183 |

## hrrrv5 at 3 km

The runs of hex revisions 07bbe6e98 and 4aae3584d are one-hour forecasts. They give output clocks and peak memory. A steady rate requires a second forecast hour. The runs of hex revision e652bf183 are 3-hour forecasts. Their rates are mean hourly history publication intervals, so they include writing. Their inputs were prepared from the same GFS cycle with `woof hex regional --point 34.0,-118.3 --fine-dx-m 3000 --background-km 96 --radius-km 324 --source gfs --cycle 2026-11-30T12 --hours 3 --forecast-arg=--physics-suite=hrrrv5 --skip forecast --skip products`. Fast mode admits this mesh on one card from hex revision 07bbe6e98. During the 07bbe6e98 runs, the host processors also served a four-card job on other cards.

q3.96.59419.n34.00w118.30, 59,419 cells, 59 levels, 15 s step. Card models are listed in the individual receipts.

| Cache | Levels | Configuration | Cards | Forecast hours | Default s/h | Fast s/h | Default / fast | Hex revision | Receipts |
|---|---|---|---|---|---|---|---|---|---|
| cold | 59 | standard | 1 | 2–3 | 33.43 | 24.45 | 1.37× | e652bf183 | [default](https://github.com/recastsystems/gpuwm-hex/tree/v0.8.0/tree/benchmarks/receipts/release-3-def-cold.json) / [fast](https://github.com/recastsystems/gpuwm-hex/tree/v0.8.0/tree/benchmarks/receipts/release-3-fwd-cold.json) |
| warm | 59 | standard | 1 | 2–3 | 33.17 | 24.39 | 1.36× | e652bf183 | [default](https://github.com/recastsystems/gpuwm-hex/tree/v0.8.0/tree/benchmarks/receipts/release-3-def-warm.json) / [fast](https://github.com/recastsystems/gpuwm-hex/tree/v0.8.0/tree/benchmarks/receipts/release-3-fwd-warm.json) |

| Mode | Cache | Run length (h) | State | First output (s) | Last output (s) | Steady min/day | Peak MiB per card | Hex revision |
|---|---|---|---|---|---|---|---|---|
| [default](https://github.com/recastsystems/gpuwm-hex/tree/v0.8.0/tree/benchmarks/receipts/verification-3-b3-def-cold.json) | cold | 1 | suite default (fast numerics) | 92.5 | 143.2 |  | 16,527 | 4aae3584d |
| [default](https://github.com/recastsystems/gpuwm-hex/tree/v0.8.0/tree/benchmarks/receipts/verification-3-b3-def-warm.json) | warm | 1 | suite default (fast numerics) | 14.9 | 49.2 |  | 16,521 | 4aae3584d |
| [default](https://github.com/recastsystems/gpuwm-hex/tree/v0.8.0/tree/benchmarks/receipts/verification-3-v2-def-cold.json) | cold | 1 | suite default (fast numerics) | 133.9 | 174.6 |  | 16,521 | 07bbe6e98 |
| [fast](https://github.com/recastsystems/gpuwm-hex/tree/v0.8.0/tree/benchmarks/receipts/verification-3-v2-fwd-cold.json) | cold | 1 | fast mode (fast numerics) | 80.2 | 104.5 |  | 22,723 | 07bbe6e98 |
| [default](https://github.com/recastsystems/gpuwm-hex/tree/v0.8.0/tree/benchmarks/receipts/verification-3-v2-def-warm.json) | warm | 1 | suite default (fast numerics) | 24 | 66.6 |  | 16,527 | 07bbe6e98 |
| [fast](https://github.com/recastsystems/gpuwm-hex/tree/v0.8.0/tree/benchmarks/receipts/verification-3-v2-fwd-warm.json) | warm | 1 | fast mode (fast numerics) | 15.2 | 41.1 |  | 22,723 | 07bbe6e98 |
| [default](https://github.com/recastsystems/gpuwm-hex/tree/v0.8.0/tree/benchmarks/receipts/release-3-def-cold.json) | cold | 3 | suite default (fast numerics) | 74.34 | 174.94 | 13.37 | 17,767 | e652bf183 |
| [fast](https://github.com/recastsystems/gpuwm-hex/tree/v0.8.0/tree/benchmarks/receipts/release-3-fwd-cold.json) | cold | 3 | fast mode (fast numerics) | 79.36 | 152.74 | 9.78 | 22,795 | e652bf183 |
| [default](https://github.com/recastsystems/gpuwm-hex/tree/v0.8.0/tree/benchmarks/receipts/release-3-def-warm.json) | warm | 3 | suite default (fast numerics) | 13.79 | 113.86 | 13.27 | 17,989 | e652bf183 |
| [fast](https://github.com/recastsystems/gpuwm-hex/tree/v0.8.0/tree/benchmarks/receipts/release-3-fwd-warm.json) | warm | 3 | fast mode (fast numerics) | 14.18 | 87.63 | 9.76 | 22,791 | e652bf183 |

## Kentucky regional scaling and capacity

See the [regional walkthrough](hex-point-hrrr.md#run-one-regional-domain-across-cards-on-one-host-experimental)
for inputs and the forecast command. Speed rows use reserved cards. Capacity
rows give the fitted domain and sampled peak for each card. Peaks are for
the whole device unless the row specifies forecast processes.

| Case | Suite and numerics | Cards | Forecast window | Speed and scope | Peak MiB by card | Revision and receipt |
|---|---|---|---|---|---|---|
| Kentucky, 1 km core, 250 km radius, 272,669 cells, 59 levels, HRRR 2026-12-03T06 | HRRRv5, fast | Two H100s | 1 simulated hour | The regional walkthrough reused prepared inputs, completed 600 steps over NCCL on shared cards, and wrote both 07 UTC maps. | 28,974 / 29,182 (forecast processes) | `861881a3`, [walkthrough receipt](https://github.com/recastsystems/gpuwm-hex/tree/v0.8.0/tree/benchmarks/receipts/kentucky-regional-walkthrough.json) |
| Same 250 km core, 59 levels | HRRRv5, fast | One H100 | 1 simulated hour | The published wheel completed 600 steps. All 146 terminal array hashes matched both split doors. | 44,022 (forecast process) | Published wheel, [three-way terminal comparison](https://github.com/recastsystems/gpuwm-hex/tree/v0.8.0/tree/benchmarks/receipts/kentucky-regional-r250-1h-fast.json) |
| Same 250 km core, 59 levels | HRRRv5, fast | Two H100s | 1 simulated hour | The forecast door built layouts in a fresh cache and completed 600 steps over NCCL on shared cards. All 146 terminal array hashes matched the regional reference run. | 29,240 / 29,260 (forecast processes) | `861881a3`, [forecast admission and samples](https://github.com/recastsystems/gpuwm-hex/tree/v0.8.0/tree/benchmarks/receipts/kentucky-regional-r250-current-direct.json) |
| Same 250 km core, 59 levels | HRRRv5, strict | One and two H100s | 30 simulated minutes | Both runs completed 300 steps. All 292 history and 330 diagnostic arrays matched across the initial and terminal frames. | - | `1cc13155`, [strict comparison](https://github.com/recastsystems/gpuwm-hex/tree/v0.8.0/tree/benchmarks/receipts/kentucky-regional-r250-30m-strict.json) |
| Same 250 km core, 55 levels | MPAS convection_permitting with LES off, fast | Two H100s | 1 simulated hour | The forecast door completed 600 steps over NCCL on shared cards. | 17,010 / 17,330 (forecast processes) | `45be2c5b`, [forecast and samples](https://github.com/recastsystems/gpuwm-hex/tree/v0.8.0/tree/benchmarks/receipts/kentucky-regional-r250-mpas.json) |
| Same 250 km core, 55 levels | MPAS prognostic LES, strict | One and two H100s | 5 simulated minutes | Both runs completed 50 steps. All 496 history and diagnostic arrays across the two saved times matched. | - | `17e506dd`, [LES comparison](https://github.com/recastsystems/gpuwm-hex/tree/v0.8.0/tree/benchmarks/receipts/kentucky-regional-r250-les-strict.json) |
| Same 250 km core, 55 levels | MPAS Smagorinsky LES, strict | One and two H100s | 5 simulated minutes | Both runs completed 50 steps. All 496 history and diagnostic arrays matched. The split passed the NCCL peer test. | - | `17e506dd`, [LES comparison](https://github.com/recastsystems/gpuwm-hex/tree/v0.8.0/tree/benchmarks/receipts/kentucky-regional-r250-smag-strict.json) |
| Kentucky, 1 km core, 381 km radius, 599,987 cells, 59 levels, HRRR 2026-12-03T06 | HRRRv5, fast | One H100 | 6 simulated minutes | Median 1.032 s over 51 steady steps without radiation. | 81,045 | `1cc13155`, [matched runs](https://github.com/recastsystems/gpuwm-hex/tree/v0.8.0/tree/benchmarks/receipts/kentucky-regional-r381.json) |
| Same 381 km core | HRRRv5, fast | Two H100s | 6 simulated minutes | Median 0.510 s over 51 steady steps without radiation, 2.02× as fast as one card. Auto transport used NCCL P2P/CUMEM. | 55,239 / 55,769 | `1cc13155`, [matched runs](https://github.com/recastsystems/gpuwm-hex/tree/v0.8.0/tree/benchmarks/receipts/kentucky-regional-r381.json) |
| Kentucky, 1 km core, 382 km radius, 603,529 cells, 59 levels, HRRR 2026-12-03T06 | HRRRv5, fast | One H100 | Admission | Refused at zero margin. Required 80,624.3 MiB free and found 80,543.2 MiB. | - | `1cc13155`, [gate and samples](https://github.com/recastsystems/gpuwm-hex/tree/v0.8.0/tree/benchmarks/receipts/kentucky-regional-r382.json) |
| Same 382 km core | HRRRv5, fast | Two H100s | 6 simulated minutes | Completed 60 steps. Median 0.517 s over 51 steady steps without radiation. Other GPU processes left before that interval. | 56,545 / 56,181 | `1cc13155`, [timing and memory samples](https://github.com/recastsystems/gpuwm-hex/tree/v0.8.0/tree/benchmarks/receipts/kentucky-regional-r382.json) |
| Kentucky, 250 m core, 105 km radius, 737,580 cells, 59 levels, HRRR 2026-12-03T06 | HRRRv5, fast | Two H100s | Admission | Refused with default margin. Largest rank required 87,740 MiB free for an 81,559 MiB card. | - | `45be2c5b`, [admission receipt](https://github.com/recastsystems/gpuwm-hex/tree/v0.8.0/tree/benchmarks/receipts/kentucky-regional-default-refusal.json) |
| Same 250 m Kentucky core | HRRRv5, fast | One H100 | Admission | Refused before integration. The CLI asked for 106,352.2 MiB free and found 80,543.2 MiB. | - | `fcfffb4f`, [live gate](https://github.com/recastsystems/gpuwm-hex/tree/v0.8.0/tree/benchmarks/receipts/kentucky-regional-r105-admission.json) |
| Same 250 m Kentucky core | HRRRv5, fast | Two H100s | First integration step | Admission passed with an explicit 0.5% margin. A RUC land-surface error stopped the run in step one. | - | `fcfffb4f`, [launch and error](https://github.com/recastsystems/gpuwm-hex/tree/v0.8.0/tree/benchmarks/receipts/kentucky-regional-r105-ruc-failure.json) |

The 250 m two-card run in the table stopped in step one. It used the 0.7.0
wheel with overlay `fcfffb4f`. Since 0.7.4, `woof hex regional` with `hrrrv5`
samples land use more densely on meshes finer than the data, which the 0.7.4
changelog gives as the cause of that stop. With that 0.7.4 work, the same
737,580-cell, 59-level 250 m domain ran on two 96 GB cards of one host on
3 December 2026 at 0.7073 s per 1 s step by default and 0.5326 s with fast
numerics ([same-host manual](manual/12-same-host-ranks.md), *Measured on four
cards*); its receipt is not among the receipts on this page.

In the one-card wheel and direct split comparison on the 250 km disk,
all 165 terminal diagnostic arrays also matched. All 306 numeric
history and diagnostic fields had zero maximum absolute and RMS error.
Surface pressure, 2 m temperature, 10 m wind speed and maximum
reflectivity also had zero error within two cells of the cut, including
the lateral boundary. [Terminal comparison by field and region](https://github.com/recastsystems/gpuwm-hex/tree/v0.8.0/tree/benchmarks/receipts/kentucky-regional-r250-1h-fast.json)

The matched 381 km runs used an explicit zero memory margin. Both completed
60 steps at a 6 s model timestep. The timing excludes startup, the first
radiation call, and terminal output. The dycore median was 0.829 s on one
card and 0.478 s on two. With the card close to capacity, the single-card
run returned cached GPU memory blocks 156 times. Neither split rank
returned blocks. The run receipt includes the step-stage breakdown.

A separate profile of the two-card 381 km run measured median exposed halo
waits of 6.17 and 28.08 ms per step by rank. Packing and unpacking took
6.05 and 6.04 ms. TEMPO microphysics kernels took 39.53 and 21.86 ms even
though the owned cell counts differed by seven. The boundary updates made
two blocking mask readbacks per step. The host calls took about 178 ms per
rank including work already queued on the GPU. The trace accounts for
almost all of that time inside a semaphore wait. The device-to-host
transfers took about 5.5 µs per step. The event and profiler measurements
use separate step samples and can overlap.
In the post-dycore NCCL exchange, rank 0 entered the GPU kernel 17.68 ms
later, close to its extra TEMPO time. The median finish skew was 5.85 µs.
[Two-card profile](https://github.com/recastsystems/gpuwm-hex/tree/v0.8.0/tree/benchmarks/receipts/kentucky-regional-r381-nccl-losses.json)

### Kentucky partition comparison

These layout receipts compare two ranks on each prepared grid. Halos count
cells stored by a rank whose owner is the other rank. The graded mesh
balances fine cells and an initialized column-work estimate as well as
the number of owned cells.

| Case | Partition | Cut edges | Halo cells by rank | Steady seconds per step |
|---|---|---:|---|---:|
| Kentucky disk, 272,669 cells | Published METIS | 1,276 | 1,939 / 1,918 | 0.225272 |
| Kentucky disk, 272,669 cells | Experimental balanced halo | 1,222 | 1,862 / 1,840 | 0.224669 |
| Graded Kentucky storm, 67,416 cells | Published METIS | 737 | 1,114 / 1,131 | 0.104403 |
| Graded Kentucky storm, 67,416 cells | Experimental balanced halo | 778 | 1,164 / 1,196 | 0.101782 |

Each arm ran 30 steps at a 6 s timestep on two reserved H100s with HRRRv5
and fast numerics. Times are medians over 24 steady group-step intervals.
Both arms on each grid passed the NCCL peer test. The experimental cut
reduced the Kentucky disk's step time by 0.27% and the graded mesh's by
2.51%. On the graded mesh it reduced the estimated column-work imbalance
while increasing total halo cells. Each cut had one trial.
[Partition layout receipts](https://github.com/recastsystems/gpuwm-hex/tree/v0.8.0/tree/benchmarks/receipts/kentucky-regional-partition-layouts.json)
[Partition timing receipts](https://github.com/recastsystems/gpuwm-hex/tree/v0.8.0/tree/benchmarks/receipts/kentucky-regional-partition-timing.json)

On the 381 km Kentucky disk, the experimental partition used initialized
condensate and supersaturation to estimate TEMPO work per column. It cut
1,799 edges with 2,699 and 2,721 halo cells. The default cut had 1,889
edges with 2,859 and 2,836 halo cells. In the initial state, the two default
ranks owned 74,280 and 3,273 columns with hydrometeors above 10⁻⁹ kg/kg.
The weighted ranks owned 30,142 and 47,411 such columns.
[Measured layouts](https://github.com/recastsystems/gpuwm-hex/tree/v0.8.0/tree/benchmarks/receipts/kentucky-regional-r381-weighted-layouts.json)

The weighted 381 km cut has no two-card timing on record. Its step time,
TEMPO time per rank and exposed halo wait were not measured.

## Repeat a run

`tools/bench/run_row.py` is a repository tool: it needs source checkouts of both trees. From the hex repository, use the forecast environment built from the two revisions in the receipt. Set `BENCH_LEASE` to the allocation name, `BENCH_POOL` to the exclusive GPU pool runner, `BENCH_GEOG` to the staged geography directory, and `BENCH_ENGINE_SOURCE` and `BENCH_HEX_SOURCE` to the matching source checkouts. Point `WOOF_HEX_GLOBAL_CACHE` at the populated mesh and static cache. This example measures two forecast days of computation in two separate 24-hour invocations, one cold and one warm.

```sh
python3 tools/bench/run_row.py --km 60 --hours 24 --mode fast --host-mib 48000 --out results/60-fast
```

The runner writes a command log, file events, per-card telemetry, receipts and run rows. Use a fresh output directory per pair. Copy the emitted receipts into `benchmarks/receipts/` and append the entries from `rows.json` to the ledger’s `runs` array. For the regional deck, set `BENCH_REGIONAL` to its input directory. Run `python3 tools/bench/run_row.py --help` for the deck layout and rank options. Regenerate this page with `python3 tools/bench/render_benchmarks.py`; `--check` compares it with the committed page. The Kentucky section comes from `benchmarks/kentucky-regional.md.in`, and the renderer refuses that file while it holds an unfilled measurement slot. [Machine-readable measurements](https://github.com/recastsystems/gpuwm-hex/tree/v0.8.0/tree/benchmarks/gfs-v17-and-hrrrv5.v1.json)
