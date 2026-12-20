# Restarts: what a checkpoint keeps, and what may change

A run with `restart_interval_s` set writes a checkpoint
(`gpuwmrst_d<NN>_<time>__<id>.npz`) for every domain at that interval.
`woof run CONFIG --restart <d01 checkpoint>` (or `woof resume CONFIG`)
continues from it. A downscaled child continues from its own checkpoint
with `woof downscale ... --out CHILD --restart latest` (DOWNSCALE.md,
"Continuing a stopped child"), under the same rules. This page says what
may change at that point and what may not.

## May change at a restart

| Setting | Where | Effect |
|---|---|---|
| `run_seconds` | `[experiment]` | the run goes on to the new end |
| `history_interval_s` | each `[[domain]]` | history frames are written at the new cadence from the restart on |
| `history_begin_s`, `history_end_s` | each `[[domain]]` | the window of time that reaches the history files |
| `output = { ... }` (preset, `history_vars`, `history_drop`) | each `[[domain]]` | which fields the history files hold; a full run may continue trimmed and back |
| `restart_interval_s` | `[shared]` or a domain | checkpoints keep being written, at the new cadence |
| output-only diagnostics (`nwp_diagnostics`, `uh_layers`, HAILCAST and the others named in the refusal) | run settings | diagnostics on or off; the model state is not touched |
| `[tiles]` | `[tiles]` | a domain may continue resident or streamed |

So a run that writes 5-minute output and hourly checkpoints keeps doing
both after a restart with the same configuration, and a restart may ask
for more fields (for example `output = { preset = "severe" }` for a full
3-D frame) or a different cadence.

These rules are in the engine: `CONFIG_RUN_LENGTH_FIELDS` in
`woof/io/restart.py`, and `RESTART_TOLERATED_RUN_FIELDS`,
`RESTART_TOLERATED_DOMAIN_FIELDS` and the dropped `output` table in
`woof/core/model.py`. `tests/test_restart_time_step_rule.py` holds them.

## REFD_MAX after a restart at a history frame

A checkpoint carries the reflectivity of the last history frame
(`scratch/refl_10cm`), which REFD_MAX reads on every step until the next
frame, so a run resumed at a history frame writes the same REFD_MAX as its
uninterrupted run. Native WRF 4.7.1 does not keep this field in its restart
file (its Registry entry for `refl_10cm` has no restart flag), so in the
first REFD_MAX after a restart at a history frame a resumed run equals its
own uninterrupted run, not a natively restarted `wrf.exe` run.

## May not change: everything else, the time step included

Geometry, physics, nesting, the prepared inputs and the time step (`dt`)
must be those of the run that wrote the checkpoint. A changed setting is
refused before anything is restored, and the refusal names each one.

**Why the time step is pinned.** On a fixed step, the resumed run counts
the steps already taken as (time since start) / (step). That count drives
the physics schedule (radiation, cumulus and the other every-N-steps
calls), so with a different step it would count steps that were never
taken. The saved state was also made by the old step's acoustic substeps
and boundary timing. No continued run with a changed step has been checked
for stability and correctness, so the engine refuses it and says why.

**What to do instead:**

1. Keep the checkpoint's step, and change only what the table above
   allows.
2. Start a new run from the beginning with the new step.
3. For a nest, run it alone from its parent's saved history or checkpoint
   with the step you want: `woof downscale` (DOWNSCALE.md).
4. If a run should be free to change its step, choose the adaptive clock
   when the run starts (`use_adaptive_time_step = true`). Its checkpoints
   store the real step count and the step it had reached, and its
   controller settings (target CFL, step limits) may be changed at a
   restart; the change is reported in the log.

## Disk

Each checkpoint holds the whole state of its domain, so a large domain
writes large checkpoints. Delete older checkpoints you will not resume
from while the run goes on; the engine never deletes them for you.
