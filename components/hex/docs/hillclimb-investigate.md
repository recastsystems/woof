# Asking a forecast why: `woof hex ask` and `hillclimb investigate`

Experimental, off by default. Nothing here runs unless `ask` or `hillclimb investigate` is typed. It composes doors
that already exist (`global`, `sensitivity`, `param-grad`, `forecast --restart-from`, `hillclimb edit` and
`hillclimb bench`) and adds no numerics of its own. A plain forecast does not load it: a test holds the forecast and
global doors to that.

A question is asked in plain words about something seen in a forecast:

```sh
woof hex ask "why did the 60 km run deepen this low 8 hPa too much by day 3?" --cycle 2026-12-15T00
woof hex ask "would an IFS start have caught this?"          # the same session: "this" is the last question's low
woof hex ask "what caused the rain near 62.2N 5.9W at 72 h?"   # reusing the session's runs
```

Every report draws its own maps. `--products` also draws the run's standard product set: thousands of maps, about
23 minutes for a 72 h 60 km run on the processors.

`ask` picks the experiment that best answers that kind of question. It shows the plan: the steps, the exact
commands, a quote from measured rates, and the result that would confirm or reject the idea. It then runs the plan
under a hard budget and writes an evidence report.

The report gives:

- the result against the test stated before the run;
- a confidence and its caveats;
- maps from the Rust renderer;
- a numbers table;
- every command, so anyone can run it again.

A conclusion never says more than the experiment showed.

## What can be asked

A question can be asked when one like it has run from start to finish and its report answered it. Any other is refused by name while it is planned, before any
card time.

<!-- offered: begin -->
| question | `--kind` | about |
|---|---|---|
| what caused this | `cause` | a low, rain |
| would another start have caught it | `start` | a low |
| a forecast | `forecast` | a low |
<!-- offered: end -->

Refused:

<!-- not run: begin -->
| question | why | what works instead |
|---|---|---|
| would another start have caught the rain | no question of this kind has been run from start to finish yet | What caused the rain there can be asked: its amount is measured (`--measure rain_box`) |
| what caused the temperature | the 3 h gradient it needs missed its check (the model answered 0.66 of what it predicts, and 0.7 to 1.3 is needed) | none |
| what caused the strongest wind | the one that was run (20 Dec 2026) was judged by the strongest wind in the circle, which is one point of the map, and its answer did not say what the edits did to the wind around it | About a low it can be asked |
| what caused the wind | it is judged by the mean 10 m wind speed in the circle, and no such question has been run from start to finish yet | About a low it can be asked |
| would another start have caught the wind | no question of this kind has been run from start to finish yet | About a low it can be asked |
| would another start have caught the temperature | no question of this kind has been run from start to finish yet | About a low it can be asked |
| any question about a high | no question of this kind has been run from start to finish yet | `woof hex sensitivity --suite gfs_v17` takes the gradient of the surface pressure in a named circle |
| any question about where the rain fell | no question of this kind has been run from start to finish yet | What caused the rain there can be asked: its amount is measured (`--measure rain_box`) |
| any question about a box's mean surface pressure | no question of this kind has been run from start to finish yet | About a low it can be asked |
| was it the physics | no question of this kind has been run from start to finish yet | `woof hex param-grad --suite gfs_v17` gives the gradient of the physics multipliers by itself |
| how uncertain is it | no question of this kind has been run from start to finish yet | `woof hex global --source gefs --members 1-5` runs an ensemble, and `woof hex products --ensemble RUN` draws its spread |
| is it a bias | no question of this kind has been run from start to finish yet | `woof hex hillclimb bench run default --cases dev --out RUN` and `hillclimb bench score` score the bench's cases |
| what if | no question of this kind has been run from start to finish yet | `woof hex hillclimb edit --spec edits.json --out RUN` runs edited starts beside a control |
| zoom in | no question of this kind has been run from start to finish yet | `woof hex mesh-plan --global-mesh --point LAT,LON --generate --run` runs a zoom globe about a place (docs/global-vr.md) |
| a forecast's rain, 10 m wind or 2 m temperature | no question of this kind has been run from start to finish yet | `woof hex global --row global-60km --hours 72` runs the forecast and draws its maps |
<!-- not run: end -->

`woof hex hillclimb investigate templates` prints both lists from the same table.

## The playbook

The playbook is data: `woof/hex/data/hillclimb/investigate-playbook.v1.json`. It has four parts.

- **Kinds of question.** Each kind is a list of word patterns. The first kind that matches the question wins.
- **Templates.** A template is the experiment for a kind: its steps, the stated test, cheaper alternatives and a
  follow-up rule.
- **Measures.** Which quantity a question is about, read from its words.
- **What is offered.** The two tables above.

No language model is involved. What the planner read from the question's words is in the plan's `question.parsed`, and what it
assumed is in `question.assumed`. Correct either with a flag (`--at LAT,LON`, `--lead-h H`, `--measure M`, `--kind K`)
before approving.

A place in the question is looked up in a table of states, provinces, countries, seas and larger cities; the smallest one
named wins, a city before its state. A place that is not in the table is not guessed: nothing is planned, and the command asks
for `--at LAT,LON`. A question about a storm's track, a front or the timing of something is refused too, since no measure
describes those yet.

A question about a low or a high that names no place takes the one whose pressure at the lead differs most from the
analysis. With "deepest low" or "strongest high" it takes the deepest or strongest one of the forecast.

| kind | template | experiment | the test stated before it runs |
|---|---|---|---|
| what caused X at hour N | `cause` | the gfs_v17 adjoint of the measure over the 3 h window ending at N, from the run's own state at N - 3 h; then three members resumed at N - 3 h at 60 km: +1 K where the gradient is strongest, -1 K there, and +1 K at a decoy where it is near zero; beside a restart of the control | confirmed if the signed members move the measure the way the gradient says and the targeted change moves it at least 3 times as much as the decoy |
| was it the start / would another start have caught it | `starts` | the same model from other centres' starts (IFS, AIFS; ICON while its open data still holds the cycle), judged against the GFS and the IFS analyses at the lead | another start caught it if its error is at most half of this run's against every truth; the start explains the error if the starts differ by at least the error |
| a forecast | `forecast` | a forecast from the asked start, measured against the analysis when that hour has been analysed | none: it reports |

A confirmed `cause` question says what the measure responds to over the window. Its first line gives the share of the
run's error that the 1 K edits moved. It names no cause of the error: no step tests whether an edit of a size the analysis
supports would take away most of it. On the first case asked, a low 10.9 hPa too deep on 18 Dec 2026, the share was 8 %.

A question that needs something else (storm-scale radar, a 3 km run, data assimilation, a season) is answered with the
reason, and with the nearest question that can be asked where there is one.

## Supervised and autonomous

- **Supervised.** `hillclimb investigate plan "QUESTION"` writes `plan.json` and runs nothing. The plan's status is
  "proposed".
  - A person, or the calling agent's supervisor, approves it as shown:
    `hillclimb investigate approve QDIR --by NAME [--budget-min M]`.
  - Or picks a cheaper alternative: `--choose no-decoy`, `--choose one-truth`.
  - Or edits a value: `--set window_h=2`. The plan is made again with the value, and its quote and test follow.
  - Then `hillclimb investigate run QDIR`. A plan that is not approved is refused before any card is used.
- **Autonomous.** `hillclimb investigate run QDIR --autonomous --budget-min M`, or `ask`, which does it in one
  command. The budget is the approval.
  - A step whose quote would pass the budget is not started. A running step that reaches it is stopped.
  - The budget is wall time. On a shared card queue the wait counts, so give a budget that covers it. `ask`'s
    default is twice the quote, or the quote and 20 minutes, whichever is longer: a fresh machine's first forecast
    fetches and compiles its kernels.
  - At most `--follow-ups N` follow-up questions are chained (default 1). Each follow-up is the playbook's rule for
    the result. Example: after `cause`, "would another start have caught it?", because the adjoint covers only the
    last 3 hours. It keeps the question's own quantity, and is not asked where it is refused.
  - Every step's start, end, refusal and stop is a line in `events.jsonl`.
  - A run that failed or met its budget continues with `run QDIR --resume`. The steps it finished are not run again;
    their results come back from `work/results.json`.
  - `run QDIR --resume --redo KIND` runs the steps of one kind again (`maps`, `measure`), on a finished question too.

A plan whose gradient needs more card or host memory than this machine has is refused before its first forecast. Plan
again on the machine that runs it.

## Where the gradient is taken

`investigate`, `sensitivity` and `param-grad` offer a gfs_v17 gradient window where one was run: on that mesh, for that
quantity, in no more card memory than this card has. Any other is refused before any card time, with the longest that was run.

<!-- gradient windows: begin (tools/build_gradient_windows.py) -->
| command | mesh | quantity | longest window | card memory free | run |
|---|---|---|---|---|---|
| `sensitivity` | 120 km | `ps` | 3 h | 30,000 MiB | 15 steps at 120 km on a 32 GB card, 19 Dec 2026 |
| `sensitivity` | 120 km | `ps` | 36 minutes | 24,100 MiB | 3 steps at 120 km on a 32 GB card held to a 24 GB card's memory, 19 Dec 2026 |
| `sensitivity` | 120 km | `ps` | 36 minutes | 23,800 MiB | 3 steps at 120 km on a 32 GB card held to a 24 GB card's memory, 19 Dec 2026 |
| `sensitivity` | 120 km | `theta_m` | 24 minutes | 30,000 MiB | 2 steps at 120 km on a 32 GB card, 20 Dec 2026 |
| `sensitivity` | 120 km | `qv` | 3 h | 30,000 MiB | 15 steps at 120 km on a 32 GB card, 20 Dec 2026 |
| `param-grad` | 120 km | `ps` | 1 h | 30,000 MiB | 5 steps at 120 km on a 32 GB card, 20 Dec 2026 |
| `param-grad` | 120 km | `theta_m` | 24 minutes | 30,000 MiB | 2 steps at 120 km on a 32 GB card, 20 Dec 2026 |
| `param-grad` | 120 km | `theta` | 24 minutes | 30,000 MiB | 2 steps at 120 km on a 32 GB card, 20 Dec 2026 |
| `param-grad` | 120 km | `qv` | 24 minutes | 30,000 MiB | 2 steps at 120 km on a 32 GB card, 20 Dec 2026 |
| `sensitivity` | 240 km | `ps` | 3 h | 15,000 MiB | 9 steps at 240 km on a 16 GB card, 20 Dec 2026 |
<!-- gradient windows: end -->

A question takes its gradient on the 120 km mesh. One about a low asks the gradient of `ps`, one about
rain that of `qv`. The gradient of a rain question is therefore not of the rain. It only chooses where the edits go. The plan
and the report say so, the rain itself is measured in the 60 km forecasts, and that measure decides: warming and cooling have to move it in opposite directions, and at least three times
as much as the same change at the decoy. A question whose quantity is not in this table is refused while
planning. Rain is counted over the 24 hours to the hour asked about, or from the start for an hour before 24; the edits act in the
last 3 of them, and the report gives the run's own rain in those. The 3 h window of `theta` was run and is not in it: the model answered 0.66 of what that gradient predicts for a
change of 1 K, and 0.7 to 1.3 is needed to place an edit. Asking whether another start would have caught it takes no gradient.
No card takes the gradient on the 60 km mesh: no window has finished its check there. The gradient's own forecast starts from the same start
and runs to the same hour. The plan, the maps and the report label it "coarse-mesh gradient, direction only". It decides where
the confirming edits go. Their effect is measured in the 60 km model.

Each of these windows ran with host offload, the dynamics' reverse in parts on the card. No card of more than 32 GB has run one:
it takes the 32 GB card's route, and so needs the same host memory, 54,359 MiB free for 3 h at 120 km. The plan states the figure. A
machine with less is refused while planning. On a 32 GB card held to a 24 GB card's memory, a window of 2 steps at 120 km read
19,990 MiB at most and gave the whole card's numbers. Its reverse took 267 s a step where the whole card took 110 s.

What it costs on a 32 GB card at 120 km, measured on windows of 2 and 3 steps:

- 125 s to start and to write the result, then 19 to 28 s a step forward and 57 to 70 s a step for the reverse sweep. A
  step of the dynamics whose tape does not fit the card is reversed in parts on it (2 to 6 s a step; through files it
  took 186 s).
- The check runs the window forward again and keeps nothing: 5.0 to 6.1 s a step in binary64 and 3.9 to 5.6 s in binary32.

The quote gives the gradient, the check and the confirming edits apart. For the 15 steps of a 3 h window it says about 25 minutes, 19 for
the gradient and 5 for the check. A wait for the card in a queue is not in the quote; the report gives it beside the time spent. One such window took 1,708 s in all on a 32 GB card in a machine with other work: 224 s
forward, 859 s in reverse and the rest for the start, the check and the maps. It held 29,646 MiB of the card and 44,621 MiB
of host memory at the peak. The short check is the default; `--full-check` checks each field on its own and runs the
window forward about 36 times.

## The adjoint's window

How the gradient is taken depends on the window's length. `investigate`, `sensitivity` and `param-grad` follow the same rule:

| window | reverse | what the gradient gives |
|---|---|---|
| up to 1 h | exact | every field the check passes |
| over 1 h, up to 3 h (`sensitivity`) | damped | temperature (`dJ_dtheta_m`) only; the other fields go to `sensitivity.UNCHECKED.nc` |
| longer (`param-grad`: over 1 h), or not in the table above | refused before any card time | nothing |

A damped gradient is not the model's exact derivative. It leaves out what a change of cloud, ice or snow particle size does to
the radiation, and part of the steepest response of the microphysics, the convection and the boundary layer. The receipt says
which reverse was used and what is left out. `WOOF_AD_STABILIZE=1` or `0` sets the reverse, and the commands then run any window. The receipt says
beside the check's verdict (`window_not_run_before`) when no window like it was run.
`tangent` and `adjoint-test` have no limit; they were run for 1 and 2 steps at 120 and 240 km.

The window of a "what caused this" question is 3 hours. That is about how long a linear model was measured to follow the
`hrrrv5` physics at 60 and 120 km (docs/differentiable/README.md, "How far the gradient can be trusted"); it has not been measured for `gfs_v17`. For a
question about hour N, the window therefore ends at N and starts at N - 3 h. Its start
is the run's own state at N - 3 h: the history frame's dycore state, scalars, turbulence energy, ozone, soil, snow and
land and sea-ice skin, written as a start beside a copy of the run's plan with its start time moved. When a frame does not
hold one of these, the start's receipt and the report name it and what stands in for it (without turbulence energy, the
cold start's 0.2 m2 s-2 at every level). A frame does not hold the ocean's warm layer and cool skin, Noah-MP's canopy,
snow layers and water table, the convective cloud radiation first reads, or the last step's precipitation and microphysics
heating: those open as a cold start has them.

The gradient is checked against the model itself, with two questions:

- Is the derivative right? The window runs forward in double precision with changes of 1e-5 K and below. A gradient that
  misses there places no edit: the question ends without a cause, runs no member, and the report names the failed check.
- How far does it hold? The window runs forward with the temperature changed by 1 K at the gradient's peak, the size of
  the edits. The report gives the share of the prediction that change gets. Between 0.7 and 1.3, for the change up and
  for the change down, the gradient places the edits; outside that range it places none.

A damped gradient is asked only the second question, because it is known not to be the exact derivative. The report says so
and names what it leaves out.

When a few columns of the first step's physics carry most of what is missing at 1 K, the report names how many, gives the
share without them, and the edits are placed with those columns left out. That share then decides.

A gradient those small changes cannot judge places the edits when the model followed it at 1 K and at 0.3 K inside the
range. The report then says that it could not be judged. In every case the 60 km members are the test.

What the model gave of the prediction at 120 km, each from hour 69 of one GFS start (19 and 20 Dec 2026, one case):

| window | reverse | 1 K | 0.316 K |
|---|---|---|---|
| 3 h, 15 steps | damped | 0.90 | 0.90 |
| 36 minutes, 3 steps | damped | 0.92 | 0.92 |
| 24 minutes, 2 steps | damped | 0.93 | 0.93 |
| 1 h, 5 steps | exact | 0.88 | 0.88 |
| 24 minutes, 2 steps | exact | 0.93 | 0.94 |

With the exact reverse the 3 h window was refused: 1 K got 0.003 of the prediction, and three of the 40,962 columns carried
over 90 % of the gradient's square. In a 24 minute window the exact derivative was right: in double precision the model gave
0.9999 of the prediction at 1e-5 and at 1e-6 K, along one direction over every field. In the 1 h window it gave 0.9994 and 1.0016.

The window names what in the state 3 hours before drives the measure. It does not name what started an error days
before. That is the follow-up's question.

The confirming edits change theta at fixed density, the variable the gradient is taken with respect to. They apply to
the control's state at N - 3 h through `hillclimb edit`'s own edit code, and the members resume from the control's
checkpoint with the edited state as their analysis. A restart of the unedited state is run beside them,
so a member's change is its edit's and not the restart's.

## Sessions

A session is a folder: `--session DIR`, `$WOOF_HEX_ASK_SESSION`, or `./hex-session`. It holds:

- the case;
- the runs (`runs/<source>-<mesh>/`, ordinary `woof hex global` folders);
- the analyses used as truth (`truths/`);
- every question (`q/qNNN-…/`);
- the measured rates.

A later question reuses a run that covers it: same start, mesh and cycle, at least the hours, and the checkpoint and
state file it needs. So "try an ICON start" runs only the ICON forecast. The mesh, static and kernel caches are the
engine's own.

`hillclimb investigate session --adopt RUN_DIR` takes an existing global run into a session.

## No future data

Every forecast an investigation runs starts from data valid at or before the case's start. An analysis valid later
is used only as truth: it is read after the forecasts, never given to one.

The plan lists every input with its valid time and role (`no_future_data`). A plan that would break the rule is
refused.

## Truth

A question judged by an analysis is refused while planning when the hour it ends at has none yet; the refusal names the
newest `--cycle` that can be judged. A forecast question runs for an hour ahead, and compares nothing.

The truth for a low's depth is the GFS analysis, and for a start comparison also the IFS analysis, both valid at the
lead. Each is built on the same 60 km mesh through the same init stage. Its mean sea-level pressure is diagnosed
exactly as a forecast frame's (woof.hex.storm_tracker's reduction), so forecast and truth are compared alike.

A GFS analysis is closer to a GFS start than to another centre's, and the report says so.

An analysis carries no rain. The truth for a question about rain and other starts is the rain that fell: NOAA's MRMS
hourly radar and gauge rain at 0.01 degree, over the contiguous United States. Its hours are summed and averaged over
the mesh's cells, so a forecast's rain and the rain that fell are means over the same cells. Where no radar sees, MRMS
fills in from gauges and from a short model forecast; those pixels are left out. A place of which radars saw less than
95 % in every hour is refused before any forecast runs.

## Agent tools

The `TOOLS` in `woof.hex.hillclimb.investigate` are investigate_ask, investigate_plan, investigate_approve,
investigate_run, investigate_report, investigate_propose and investigate_session. `hillclimb tools` prints them with
the family's other tools, and `hillclimb mcp` serves them over stdio. The same calls are in Python:
`Session`, `plan_question`, `approve`, `run_plan`, `propose`, and `ask`.

## Quickstart from a clean machine

```sh
bash examples/investigate/quickstart.sh DIR
```

The script makes a virtual environment, runs `pip install "recast-woof[gpu]"`, `woof hex doctor`,
`woof fetch-geog`, and one `woof hex ask`. It writes each stage's seconds to `DIR/quickstart-times.log`.

One 32 GB card runs every question that can be asked. The 60 km forecast asks for 28,900 MiB of it. A smaller card with 20,500 MiB free takes the
120 km forecast, and the plan says so; a smaller one still is refused. "What caused this" about a low takes its gradient on the
240 km mesh there, for direction only; about rain it is refused, because the rain's window has run in 30,000 MiB and no less.
A 30 km case needs two cards. The measured times are in the record of the
release that ships this.
