# Restarts: what a checkpoint keeps, and what may change

A run with `restart_interval_s` set writes a checkpoint
(`gpuwmrst_d<NN>_<time>__<id>.npz`) for every domain at that interval.
`woof run CONFIG --restart <d01 checkpoint>` (or `woof resume CONFIG`)
continues from it. A downscaled child continues from its own checkpoint
with `woof downscale ... --out CHILD --restart latest` (DOWNSCALE.md,
"Continuing a stopped child"), under the same rules. This page says what
may change at that point and what may not.

A checkpoint is written compressed, on every core: most condensate
fields are zero nearly everywhere. The arrays read back bit for bit, and
any version reads either form. `WOOF_RESTART_COMPRESS=0` writes it
uncompressed, as an exact-physics run always does.

A checkpoint of version 3.0.19 or earlier resumes too. Those versions
computed radiation on the step that begins each radiation interval and
newer ones on the step that ends it (`ra_call_offset`, CONFIGURATION.md),
so the resumed run says so and computes radiation on its first step.
That holds for a forecast of one domain. A forecast with nests started by
`woof go` goes on only under the version that wrote the checkpoint.

## May change at a restart

| Setting | Where | Effect |
|---|---|---|
| `run_seconds` | `[experiment]`, or `woof resume CONFIG --hours N` | the run goes on to the new end |
| `history_interval_s` | each `[[domain]]` | history frames are written at the new cadence from the restart on |
| `history_begin_s`, `history_end_s` | each `[[domain]]` | the window of time that reaches the history files |
| `output = { ... }` (preset, `history_vars`, `history_drop`) | each `[[domain]]` | which fields the history files hold; a full run may continue trimmed and back |
| `restart_interval_s` | `[shared]` or a domain | checkpoints keep being written, at the new cadence |
| `time_step`, `time_step_sound` | the outermost `[[domain]]`, `[shared]` | a fixed-step run goes on at the new step (see below) |
| output-only diagnostics (`nwp_diagnostics`, `uh_layers`, HAILCAST and the others named in the refusal) | run settings | diagnostics on or off; the model state is not touched |
| `[tiles]` | `[tiles]` | a domain may continue resident or streamed |

So a run that writes 5-minute output and hourly checkpoints keeps doing
both after a restart with the same configuration, and a restart may ask
for more fields (for example `output = { preset = "severe" }` for a full
3-D frame) or a different cadence.

These rules are in the engine: `CONFIG_RUN_LENGTH_FIELDS` in
`woof/io/restart.py`, and `RESTART_TOLERATED_RUN_FIELDS`,
`RESTART_TOLERATED_DOMAIN_FIELDS`, `RESTART_STEP_RUN_FIELDS` and the dropped
`output` table in `woof/core/model.py`. `tests/test_restart_time_step_rule.py` holds them.

The same changes are free on a finished preparation: after
`woof go CONFIG --prepare-only`, edit the output or the run length and
launch with `woof go CONFIG --prepared-root RUN/prepared`.

## REFD_MAX after a restart at a history frame

A checkpoint carries the reflectivity of the last history frame
(`scratch/refl_10cm`), which REFD_MAX reads on every step until the next
frame, so a run resumed at a history frame writes the same REFD_MAX as its
uninterrupted run. Native WRF 4.7.1 does not keep this field in its restart
file (its Registry entry for `refl_10cm` has no restart flag), so in the
first REFD_MAX after a restart at a history frame a resumed run equals its
own uninterrupted run, not a natively restarted `wrf.exe` run.

## The time step

A run with a fixed step may go on from a checkpoint at another one, shorter
for a forecast its step made unstable, or longer once the weather that
needed the short step is over. Set `time_step` of the outermost `[[domain]]`
in the configuration and restart as above, or make the change on the command
line, in a folder of its own:

    woof branch CONFIG --from-run RUN --outdir NEW --set time_step=10

The run folder keeps the configuration as the run read it (`run-config.toml`),
so the file itself may be edited. A run folder without that copy is an older
run's: put its file back as it was and use `woof branch`.

The nests follow by their `parent_time_step_ratio`. The checkpoint's time
must be a whole number of the new steps; the refusal names steps that fit.
Radiation, cumulus and the other schemes called every so many minutes keep
their times, because their calls are counted from model time. The change is
reported in the log, and `time_step_sound` may change with it.

From the change on it is another numerical run: its forecast is the new
step's, not a continuation of the old one bit for bit.

A run on the adaptive clock (`use_adaptive_time_step = true`) chooses its own
step. Its checkpoints store the step it had reached and its step count, and
its controller settings (target CFL, step limits) may be changed at a
restart; the change is reported in the log.

## May not change

Geometry, physics, nesting and the prepared inputs must be those of the run
that wrote the checkpoint. A changed setting is refused before anything is
restored, and the refusal names each one. The release may differ
(PREPARED-RESTART.md, "After an upgrade"); a setting whose default moved
between two releases is named with both values, and writing the earlier value
into the configuration resumes the run. For another physics scheme or grid
start a new run, or run a nest alone from its parent's saved history or
checkpoint with `woof downscale` (DOWNSCALE.md).

## Disk

Each checkpoint holds the whole state of its domain, so a large domain
writes large checkpoints. A run keeps the newest complete set, which is
what a resume reads: once a new set is whole on disk the older ones in the
run's folder are removed, and the log says so. `--keep-checkpoints N` on
the command that starts or continues the run (`woof go`, `ensemble`,
`run`, `resume`, `branch`, `sim`, `downscale`) keeps the newest N, and `0`
keeps every one. Ask for more than one before the run if you will want to
branch, restart or downscale from an earlier hour.
