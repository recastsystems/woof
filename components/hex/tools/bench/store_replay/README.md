# Store replay bench (no card)

Times how one real forecast hour of a hex run is kept into its store and drawn into globe tiles, on processors and
the disk only, every tool call timed from its own output; then hashes every store hour file and tile file, so two
builds can be compared byte for byte. Runs on a compute node, never the desktop. Nothing is rented.

## One command

```
tools/bench/store_replay/run.sh --engine-bin DIR --hex-tree DIR [--work DIR] [--rows g60,mesh,l127]
     [--threads 16 | 4,8,16,24] [--label NAME] [--reference LABEL] [--route frame|views-all|keep]
     [--follow] [--hex-args "--record-all"] [--stage tiles [--hours 3] [--store DIR]] [--python PY]
```

- `--engine-bin`: a folder with `rw_mpas_convert`, `rw_wrfbatch` (it carries the tile writer), `rw_wxtiles`, and
  `rw_mpas_keepplan` once it exists. Each is called through `wrap.sh`, which records its arguments, its stamped
  output lines (`RUSTWX_IMPORT_TIMINGS=1`) and `/usr/bin/time`.
- `--hex-tree`: a hex worktree's `tree/`; its `src/` is the hexcore measured.
- `--reference LABEL`: every row is compared, file by file, with LABEL's run of the same row, mode and threads.
- Rows (`rows.json`): `g60` (60 km global, F003, 1 view), `mesh` (the variable mesh, F003, 10 views), `l127` (15 km
  L127, F000, 2 views). Frames are used in place; their paths start at `$GPUWM_HEX_BENCH_DATA` and `$GPUWM_HEX_BENCH_DATA2`, and the basemap is `$WOOF_HEX_BENCH_BASEMAP` (or `--basemap`).

## What a run does

A finished run (default): a forecast folder of links to the row's one hour is taken to a tile folder by
`woof hex globe` (keep, then tiles). `--follow` drops the row's frames and durable marks at the model's own spacing
(`step_seconds`) and follows them with `woof hex globe --follow`; the lag of each hour is the time from its mark to
its tile marker. `--stage tiles` draws and packs hours of a store kept earlier (read only) with `woof hex tiles`.

Stages per hour (`results.jsonl`, schema `store-replay.v1`): start-up (run start to the first keep tool call),
convert, import, keep (first convert start to last import end, or `keep-hour`), draw, pack, hour (keep + draw +
pack), with wall, CPU, peak memory of the largest call and bytes written. **ECAPE is its own row**: the seconds of
every ECAPE-family diagnostic the importer stamped, and whether any call was given `--heavy`; a default run must read
0 and no. The host's load is beside each row.

Each run writes `hashes.json`: sha256 of every `fNNN.rws` (the store's planes) and `cells.wcc`, of every tile file the
page reads (`planes/`, `marks/`, `style/`, `products/`, `cells.wcc`), and of the manifest's `planes` and `products`
rows; and the tile folder's bytes as listed and as on disk (hard links count once). `compare.py A B` prints the
byte table (equal, different, missing, by kind); `--exclude REGEX` names a value change apart (the 1 km reflectivity
fix).

## Budgets

`budgets.json` holds PLAN.md section 1's targets per shape. `summarize.py` judges each row: PASS only when the hour
is inside wall, CPU and memory, ECAPE reads 0 with no `--heavy`, no call failed and, with `--reference`, every file
is equal. A `--stage tiles` row is shown, not judged (the budget is keep plus tiles). The 15 km rented target is
judged only from a real run's receipts.

## Memory

The run is ended (its own process group) when the host's free memory falls under `--guard-gib` (8 GiB). Stores and
tile folders are deleted once their hashes are written (`--keep` keeps them); the calls and hashes stay.
