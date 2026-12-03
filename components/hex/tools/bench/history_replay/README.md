# History replay bench (no card)

Times the engine-column route's history writer (the route `tempo_edmf` and the other WOOF-physics suites run on,
`cuda-history.*.nc`) on a real frame, on processors and the disk only, and checks that what it writes equals what it
was given, word for word.

## One command

```
tools/bench/history_replay/run.sh FRAME.nc GRID.nc WORK [PYTHON]
```

- `FRAME`: a `cuda-history.*.nc` frame a forecast wrote.
- `GRID`: its mesh (`x1.N.grid.nc`); the rank layouts are built from it with the forecast's own builder
  (`samehost_layouts_v841.build_assets`: the bundled METIS, the same options, 3 halo rings) and cached in `WORK/parts`.
- `WORK`: a folder on the disk to measure. The frame's words are cached once in `WORK/cache` (raw `.npy`, about
  2.8 times the compressed file).
- `PYTHON`: an interpreter whose `woof.hex` is the code to measure. To measure a branch, put its `src` first:
  `PYTHONPATH=<worktree>/tree/src`.

It runs 1 rank, 8 ranks on one host and 16 ranks on two hosts (`CASES="1:1 8:1 16:2"`), three repeats each
(`REPEATS=3`), then the ceilings, then prints a table. Rows: `WORK/results.jsonl`, `WORK/ceilings.jsonl`.

## What a repeat does

1. Loads the frame's words into owned arrays, in the layout the forecast holds them (`(levels, cells)`; the writer
   writes `array.T`). Not timed: that is the card's part.
2. With several ranks: each rank's local slab of each field (owned cells, then halo, in the layout's order). Rank 0's
   is cut in process; ranks 1.. are rank processes that send theirs with the forecast's `rank_processes.Link`, over
   AF_UNIX (memfd) for the same host and over TCP for the second host (`--hosts 2`: the second half of the ranks, each
   on its own connection, tuned with `multihost._tune`). One message per field, so a host that can hold the frame
   once can run it; the sender cuts each slab just before sending it (`transfer_sender_cut_seconds_max_rank`).
   This is the capture's part in a forecast, reported beside the writer.
3. Hands the frame to the forecast's own `_AsyncHistoryWriter` (`drivers/samehost_forecast_v841`) with the
   forecast's own `write_snapshot_netcdf` and the module constants bound for the mesh (cells, levels, the WOOF-ArWen
   commit in the frame, and the species row the forecast had bound, read from the frame's own units;
   `--scalar-names` overrides). Its `build` runs the real `assemble_owned_arrays`; the class
   hashes every array, spools the frame (`history_spool`, `WOOF_HEX_HISTORY_SPOOL`, default `/dev/shm`) and runs
   its writer child. The child is the class's own child script with timers around the steps it already takes:
   map the spool, imports and `history_deflate.prepare`, the deflate setup, `write_snapshot_netcdf` (netCDF-4 with
   HDF5, chunks deflated ahead on worker threads by `libhex_history_deflate`), the file's SHA-256 and its fsync
   (concurrent), the rename and durability markers.
4. Checks: the first repeat's file, every variable value for value against the input words (bits, so NaN payloads
   count), `refl10cm_max` against the max of `refl10cm`, `xtime`, and whether the file is the source frame byte for
   byte; later repeats by SHA-256 against the first. Written frames are then deleted (`--keep` keeps them).

`writer_span_seconds` is the span the forecast logs as `forecast.output.history`.

## Ceilings (`ceilings.py`)

- Sequential write of the frame's raw words, and of as many bytes as the history file holds, to `WORK`'s disk,
  64 MiB writes then fsync.
- The codec alone: the file's own chunks (`history_deflate._layout`, what netCDF-C picks), byte-shuffled and
  deflated at level 1 with zlib, on 1, 8 and every core, one process per core.

## A frame without its run

`replay.py --stand-in-from CACHE --grid OTHER.grid.nc --cache NEW` builds a frame of the same variables and levels
on another mesh, each cell and edge taking the source's words at the nearest source point (real values at real
places, so the codec meets real structure). Used for 60 km while no real 60 km `cuda-history` frame was at home.

## Shared hosts

- `--max-load N` starts each repeat only once the 1-minute load average is at or below N, and every row carries
  the load before and after it: on a host other jobs share, a repeat under a saturated machine measures them.
- `--mapped` (1 rank) hands the writer read-only maps of the cached words instead of owned copies, so the kernel
  can take the pages back; the spool then reads the words from the page cache (or the disk).
- `--batch-gib G` (several ranks) moves and assembles every field and every byte, G GiB of fields at a time, and
  checks the assembled words equal the input; the writer is not run (its input is then the 1-rank case's). The
  halo tables `assemble_owned_arrays` plans on each call are timed once and the extra batches' share taken off.

## Memory

The forecast's rank 0 holds the frame's words and, by default, the spool in `/dev/shm` (RAM): twice the words. The
bench refuses a case the host cannot hold and says so; `WOOF_HEX_HISTORY_SPOOL=<folder on the disk>` spools on the
disk instead (the page cache can then give the memory back).
