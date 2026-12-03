# Gather replay bench (no card)

Measures how a hex history frame gets from the rank processes to rank 0 and into global order, on processors and
links alone, with the real 15 km L127 frame (or the 60 km stand-in) cut into the forecast's own rank layouts.

- `gather_bench.py prepare` cuts a frame cache (`../history_replay/frame_cache.py`) into every rank's local words
  (bundled METIS through `samehost_layouts_v841.build_assets`, 3 halo rings) and records each field's
  `array_sha256`, the identity reference.
- `gather_bench.py run --path new` drives the forecast's own `ProcessRankGroup.call("capture", deferred=True)` over
  real links (AF_UNIX for same-host ranks, TCP for `--tcp-ranks`), one process per rank, then assembles every field
  with `assemble_owned_field` in sorted order on `--threads` threads, as the history pipeline does.
  `--path old` replays the code before the change: whole-rank replies read one rank after another, then
  `assemble_owned_arrays(consume=True)`, in `--batch-gib` field batches.
- `lan.sh` runs the TCP ranks on a second host (the RTX 5070 Ti host here), `linksink`/`linksend` measure the raw parallel-TCP rate.
- `boundary_bench.py` replays a boundary of the 16-card run's own shapes (its `boundary-fingerprints.jsonl`) and
  times `reconstruct_boundary` on the whole-array and streamed paths; the records must be byte-equal.

What is and is not measured: a rank's "download" is its slab files read into its frame lease (`download_s`), standing
in for the card's copy; the forecast thread's own transport cost is `transport_on_forecast_thread_s`. The card part
(pinned registration and the copy itself) is read at the fold's card run.

Example (the RTX 5090 host):

```
M=<scratch>; S=<bench venv dir>; export PYTHONPATH=<worktree>/tree/src
python gather_bench.py prepare --cache $S/cache/real15-l127 --grid .../x1.2621442.grid.nc --ranks 16 --work $M/work
python gather_bench.py run --slabs $M/work/slabs-x1.2621442.grid-r16 --tcp-ranks 8 --path new --threads 8 --out g.jsonl
```
