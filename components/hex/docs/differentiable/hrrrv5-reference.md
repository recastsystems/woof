# hrrrv5 sensitivity reference

## The differentiable engine (tangent-linear and adjoint)

> **In WOOF 1.2.12** recording a plan from a start of your own (`--init FILE`, `--init example`) is not supported: the derivative commands run on the example rows' own plans (`--row`).

Scope: the tangent-linear and adjoint model of the exact-mode hrrrv5 forecast step, dynamics and physics, reached through four
commands on one card of the newest NVIDIA family (compute capability 12.0). Three examples ship. The first is a 12 km
cut of the storm box (2,890 cells, a 15-minute window of 15 steps), the one that runs on a 32 GB card of compute
capability 12.0: start there. The second is the 3 km storm box (38,278 cells, a 15-minute window of 59 steps), the size of
mesh the engine is built for, on a 96 GB card. The third is a 120 km global example of three steps (36 minutes), on
a card with 73,156 MiB free. The checks the commands
print are consistency checks: they show that the adjoint is the transpose of the tangent-linear model. They do not
show how well the gradient predicts the forecast; that was measured separately and is summed up below. A measure
built on composite radar reflectivity does not pass the gradient check, and the commands refuse it by name.

**New to it?** [The first hour](https://github.com/recastsystems/gpuwm-hex/blob/v0.8.0/tree/docs/differentiable/FIRST-HOUR.md) says which cards run it, what each example
needs, and how to read the first command's output line by line; [the guide](https://github.com/recastsystems/gpuwm-hex/blob/v0.8.0/tree/docs/differentiable/GUIDE.md) covers a gradient of your own measure, the checks, recordings and their cost,
the C library for a variational system's linear model, exact against fast mode and the bit-for-bit claims; [the limits](https://github.com/recastsystems/gpuwm-hex/blob/v0.8.0/tree/docs/differentiable/LIMITS.md)
lists every measured limit in one place. Runnable scripts with the numbers to expect travel in the wheel: `woof hex examples` prints their folder and `woof hex examples --copy DIR` copies them (the source archive and the repository hold the same files as `examples/differentiable/`).

**Which forecast the linear model is of.** The tangent and adjoint are of the exact-mode forecast
(`--physics-mode exact`): every plan is recorded in that mode, and the derivative rows are of its arithmetic.
`woof hex forecast` runs correct mode unless that word is given. Each of the four commands says so in one line and
names the mode in its receipt (`physics_mode`). `--physics-mode correct` is refused before anything is downloaded,
and a plan recorded in correct mode is refused by the recorder and by the commands, because this build has no
derivative rows of the corrected arithmetic: the gradient would not be that forecast's, and the
tangent-against-adjoint check could not tell.

**Cumulus at 12 km.** The 12 km row's derivative holds the cumulus scheme (New Tiedtke) by name: in a 12 km plan recorded with it on, its 26 launch kinds run as identity in the tangent and the adjoint, and `window.json` names them in its refuse list. The forecast is unchanged, and the 12 km example's recorded forecast runs no cumulus scheme. The cumulus derivative is not in this release: with it live, the 12 km window check misses by tens to hundreds of single-precision roundings, growing with the window.

**Species outputs at 12 km.** On the 12 km row the default route holds seven outputs of the boundary layer in both sweeps: its tendencies of cloud water, cloud ice and snow and of cloud-droplet, ice and the two aerosol numbers (`rqcblten`, `rqiblten`, `rqsblten`, `rncblten`, `rniblten`, `rnwfablten`, `rnifablten`); `window.json` names them. Live, a few of their derivative words are very large, and single precision scattered the window check. On the row as shipped (the transport limiter held) the README's direction read 8.6e-08 (-0.72 roundings) before the hold and 7.5e-08 (+0.63) with it; with the limiter's derivative live it read 2.0e-07 (+1.72) without the hold, and with the hold twelve seeded directions read within 4 roundings, worst 3.38, mean -0.15, standard error 0.38 (no one-signed lean). The 3 km and 120 km rows run without this hold: at 3 km it added scatter.

**The 12 km example: first, on a 32 GB card.** The release's own gradient test on a 12 km cut of the storm box
(2,890 cells of 12 km around 40.6N 91.3W, 59 levels), over a 15-minute window of 15 steps of a recorded forecast from
the HRRR 2024-05-21 15Z start, with a 1 K temperature bump over 150 km at 40.6N 91.3W. Use a fresh Python 3.14 environment.

```bash
python -m pip install "recast-woof[ad-example]"
woof hex adjoint-test --row hrrrv5-q12.96.2890.n40.60w91.30 --steps 15 --at 40.6,-91.3 --radius-km 150 --out cut12
```

It needs one card of compute capability 12.0 with 28,700 MiB free and 47,104 MiB of host memory, and Python 3.14
with the `ad-example` extra as above. Before it downloads anything it stops and says what to do on another card family,
in another Python or without the extra; a bump or region off the cut is refused after the 2 MB mesh file alone. It
tests the linear model a plain `sensitivity` on this row runs: the default boundary-layer route (`tape-free`, the 3 km storm row's
default, *The default route* below), and it says so in a `linear model` line; on this row the boundary layer's
seven species outputs are held in both sweeps (*Species outputs at 12 km*, above). Measured on 0.6.0's release builds, from fresh
installs: 320 to 645 s on a first run, which also fetches and unpacks its 1.20 GB of downloads (458 s, about 7.5 minutes,
on one 32 GB card of compute capability 12.0 with the downloads fetched from GitHub; 320 s on one 96 GB card of compute capability 12.0; 588 and 645 s on hosts with a 32 GB card of compute capability 12.0
shared with other work); card peak 24,766 to 25,360 MiB, host peak 41,190 to 44,109 MiB. On builds of
0.6.1, from fresh installs with the downloads fetched from GitHub, one 32 GB card of compute capability 12.0: 418 to 708 s, card peak
24,766 MiB, host peak 40,990 to 42,989 MiB, with the same printed readings. On 0.6.2's, the same way, on a host whose
processors a package build shared: 769 s, card peak 24,766 MiB, host peak 43,491 MiB, the same readings; on another
build of 0.6.2, on one 96 GB card of compute capability 12.0: 466 s, card peak 25,360 MiB, host peak 42,690 MiB, the same readings. What it prints: the bump's dot,
finite-difference, Taylor and zero checks pass (dot 1.1e-08, finite-difference and Taylor 9.9e-04), the whole-state dot passes (7.5e-08, +0.63 single-precision roundings of the dot against a bar of 4), and
the command ends **PASS** (exit status 0) on two directions inside the 0.01 bar: the bump (9.9e-04 from 1) and the
gradient's own steepest descent (5.0e-04 from 1). The other two read UNRESOLVED, which a PASS does not count
(near-ground moisture 7.2e-03 and the smooth draw 1.5e-02 from 1), and the PASS says nothing about them. Near-ground moisture is not inside the
bar: read before the species hold at ten step sizes of both signs on the same window, the real change is 1.010 to 1.049 of the gradient's
prediction at every one of them (centred, 1.021 to 1.036), so near the ground the gradient is about 2 to 4 per cent
short; the forecast's own roughness along that direction (up to 3.7 per cent between neighbouring step sizes) is why
the command's five step sizes cannot resolve it. The term behind it is the boundary-layer plume's own speed and
condensation, which this route holds: with them live (a form not in this release) the centred readings are 0.998 to
1.013. `--boundary-layer guarded` (an option on this row from 0.6.1) holds nothing of the boundary layer: a low-level
temperature measure on the storm cell, 2.2 per cent short on the default route, reads 0.996 to 1.000 with it (centred,
at steps 0.1 to 0.01, measured on a 0.6.0 build with this row added), and this
command ends NOT PASSED (UNRESOLVED) on it (466 s, card peak 23,610 MiB, on a pre-release build of 0.6.1), which is why it is not the default
([the limits](https://github.com/recastsystems/gpuwm-hex/blob/v0.8.0/tree/docs/differentiable/LIMITS.md), *Storm measures*).
`--boundary-layer taped` tests the exact route's held boundary layer instead, and that ends **FAIL** (the
gradient's steepest descent 0.955 and near-ground moisture 0.88 of the real change). A `sensitivity` on this row runs
the same default route: after the test, `woof hex sensitivity --row hrrrv5-q12.96.2890.n40.60w91.30 --steps 15
--circle 40.6,-91.3,150 --levels 1-10 --out cut12s` took 55 to 119 s in the shell over the runs of 0.6.0's release builds (74.6 s on one 32 GB card of compute capability 12.0 from the PyPI
install; its answer check is taken from the test's kept verdict), card peak 27,048 MiB, host peak 36,904 MiB, and 108.8 s
(card peak 27,048 MiB, host peak 37,116 MiB) on the pre-release build of 0.6.1 above; its map is one positive disc over the circle. `--steps` takes 1 to 15 here.

Under its directions the command prints the measured limits of the linear model it tests (`known limits`), each
with what this run read along that direction, and its last line names any direction the verdict does not cover
because of one (here: near-ground moisture). A known limit never changes the verdict or the exit status; the
receipt carries them as `known_limits`.

**What the last line and the exit status mean.** `PASS` (exit status 0): the first window's dot, finite-difference,
Taylor and zero checks and the whole-state dot are inside their bars, every direction ran, no direction read OUTSIDE
the 0.01 bar, and at least two independent directions read INSIDE. A PASS is of the directions printed INSIDE and of
nothing else: an UNRESOLVED direction is not covered, and the line says so when a known limit lies along one. `FAIL`
(exit status 1): a check missed its bar, or a direction read OUTSIDE; the line names it. `NOT PASSED (UNRESOLVED)`
(exit status 1): nothing failed, but fewer than two directions could be resolved. A command that stops before it
runs exits 2, or 3 when the host's memory or the run folder's disk is short. What each example reads today, per
direction against the 0.01 bar: at 12 km on the default route the bump and the descent are INSIDE and near-ground
moisture and the smooth draw UNRESOLVED (PASS); read with centred differences of both signs, a reading this
release's command does not make, near-ground moisture is OUTSIDE (2.6e-02 from 1), so that PASS does not stand for
it. At 3 km the default route's bump and descent are both inside the bar, so the command ends PASS (exit status
0); the exact route ends FAIL (*The default route*, below).

**The 3 km storm example.** The sensitivity of low-level temperature in a 150 km circle (model levels 1 to 10, around
40.6N 91.3W) at the end of a 15-minute window to the state at its start, on a recorded forecast from the HRRR
2023-03-31 18Z start. It needs a card with 96,600 MiB free (93,000 MiB on the exact route): a first call with its
answer check held 96,214 MiB by its own count on each of two 96 GB cards of compute capability 12.0, and the card was
sampled at 96,571 MiB (95,666 and 96,023 MiB on the build before):

```bash
woof hex sensitivity --row hrrrv5-q3.96.38278.n40.60w91.30 --steps 59 --circle 40.6,-91.3,150 --levels 1-10 --out storm
```

What it needs and what it costs, on one 96 GB card of compute capability 12.0. Each figure was read from a single run
of this command unless it says otherwise, on builds of 0.6.0: the 3 km example was not run on a 0.6.1 build, and
0.6.1 changes none of its downloads. "The build before" and "earlier build" are earlier builds of 0.6.0; the build
before runs the 3 km routes 0.6.0 shipped: the forward kept between gradients, the refined cloud derivative as the
default, and the window end read where the plan's own map puts it. The window-end read moved
every 3 km answer by one step, so the build before's answers are compared with earlier builds' as readings only, not
byte for byte:

- **Card memory:** 96,600 MiB free on the default route, 93,000 MiB on the exact one. At peak, by the command's own
  count, the default route held 89,966 MiB and 91,648 MiB over two targets and 95,666 MiB on a first call with its
  answer check (the card itself was sampled at 96,023 MiB during that call); the exact route held 89,040 MiB, and
  90,014 MiB with its check (measured, the build before).
- **Host memory, three figures.** After the mesh file and before the rest of the example the command states what it will hold and which case
  it judged, and stops on a machine with less. On a machine with 400 GB of memory: 158,617 MiB for a gradient that
  runs no check and keeps no forward; **249,661 MiB for a gradient whose program keeps its forward for the next
  gradient of the same forecast**, which is this route's default (91,044 MiB more: nine stored states of
  10,116 MiB; the loaded program's own count of what it kept read 91,042 MiB); 258,057 MiB for a call
  that runs the answer check (the first call on a plan, or `--strict`). On a machine with room for the gradient
  and not for the kept forward the command runs without it and says so; `--keep-forward off` asks for that.
  Measured (the build before): a two-target command with the forward kept was admitted on 249,661 MiB and peaked
  at 233,301 MiB; the same command on the exact route, which keeps no forward, on 158,617 MiB and 151,835 MiB; a
  call with its answer check, admitted on 258,057 MiB, peaked at 241,895 MiB on the default route and 243,477 MiB
  on the exact one. A refusal names the case it judged, and says so when the gradient alone
  would fit. The command keeps ten states of the window in host memory, about 10 GiB each; on a machine with less
  memory to spare it writes some of them to the output folder instead (and then keeps no forward), and states that
  disk before it runs.
- **Host memory of `adjoint-test`, `tangent` and `param-grad` on this row.** Their windows keep every step
  boundary (60 of 10,116 MiB at 59 steps). The runner keeps them in host memory up to 0.4 of what is available
  when a window starts and writes the rest to the run folder, so the need follows the host, and the command
  states it for this host before it downloads the example: 1.05 x (the runner's own memory, 87,805 MiB at 59
  steps, plus the boundaries kept in memory). Measured, `adjoint-test --steps 59`, each once on a 512 GiB host:
  262,306 MiB on the exact route and 254,885 MiB on the default route, with at most 19 boundaries in memory and
  41 to 48 in the run folder (435 to 509 GB there). On a host too small for the runner's share the command gives
  it a smaller store in memory (`--bstore-ram-gib`, said in the output: the same numbers, more in the run folder):
  with 120,000 MiB available it runs on 119,076 MiB with 25 GiB of boundaries in memory and states 585,456 MiB of
  disk. A host with less than 102,948 MiB available is refused in one sentence; one with 180,000 MiB available is
  admitted on 167,796 MiB. On a 499 GiB host (2026-11-16, a 0.6.0 pre-release build) it stated 303,410 MiB and held
  278,824 MiB with 19 of 60 boundaries in memory, PASS with the same digits. Not measured: any host smaller than
  499 GiB, and the time the extra files cost.
  The candidate before this change stated 110,592 MiB for this command, a 3-step figure.
- **Disk:** about 2.7 GB of downloads, once, each checked by SHA-256 (the mesh, a one-hour plan in two parts, the
  operator files, the kernel set and three small files of compiled images). The output folder peaked at 1,043 MiB
  (measured); the command states 4,096 MiB.
- **Seconds, the first call:** 12.3 minutes (737.6 s in the shell, 698.6 s counted by the command) for one target on
  the default route: 243.0 s for the gradient, 416.7 s for the answer check, which runs once per plan, is kept, and
  read 2.78e-08 against the 1e-07 bar that build's runner used (pass), and the rest for fetching and checking the files
  (here from a local disk), the answer files and the map (measured, the build before). On 0.6.0's final wheel (one 96 GB card of compute capability 12.0) the same first call took 630.4 s and its answer check read 1.786e-07, which is -1.50 single-precision
  roundings against the bar of 4 (4.77e-07): the bar is counted in roundings, not at 1e-07. On the exact route a call with its check took
  707.8 s (11.8 minutes) on a program already loaded: 259.7 s for the gradient and 428.5 s for the check, which read
  1.75e-08 (measured, the build before).
- **Seconds, a later command on the same plan: the program stays loaded.** A `sensitivity` command on this row
  leaves its program loaded on the card, and the next command attaches to it instead of starting one: its first
  line reads `ATTACHED` or `STARTED FRESH`, with the reason. Measured (the build before): a later command that
  attached took 181.1 s in the shell (180.3 s counted, 176.9 s of it the gradient, which took the kept forward), and
  its answer was byte-equal to a fresh program's. Earlier builds read 205.3 s for it with no forward kept, and
  305.9 s where a later command started its own program. The first
  call on a plan leaves no program loaded (its answer check needs the card); the second command starts one and the
  third attaches. A command that attached and then runs a check of its own (`--strict`) ends the loaded program and
  waits up to 120 s for the card that program is giving back. A command that finds a program loaded with other
  words (another route, cloud option or window length) stops it and waits for the card and the host memory it
  gives back before it reads either. On the exact route a later command took 357 s, 339 s
  of it the gradient (measured, earlier build).
- **The forward is kept between gradients of one forecast.** On the default route a further target in the same
  command, and a later command that attaches, start from the same forecast start as the gradient before. The
  loaded program then does not run the forward again: it takes the forward it kept and goes straight to the
  backward sweep. The command prints which happened for every gradient (`forward: KEPT` or `forward: ran its own`).
  The program compares a fingerprint of its start with the kept forward's and runs the forward itself when they
  differ; through this command another plan, window length or route is another program, which runs its own
  forward. Measured through this command on the build before this one (59 steps, one 96 GB card, once each): a
  further target in the same command 180.5 s (24.4 s of forward steps not run), and a later command that attached
  176.9 s (181.1 s in the shell), with the same answer bytes as a fresh program. Earlier builds read 184.4 s for a
  further target with the forward kept, and 195.7 s and 198.2 s without it. A program's first gradient, which also
  fills the kept forward, took 239.5 s: the kept checkpoints' buffers are page-locked on a helper thread while the
  forward runs (`AD_KF_PREFILL=1` in the runner's words). An earlier build page-locked them inline in its sweep and
  read 247.3 s, against 236.3 s with `--keep-forward off`. It holds nine more states in host memory between
  gradients (91,042 MiB by the loaded program's own count; the command counts 91,044 MiB, and on a short window,
  where a later gradient holds them twice, twice that: a 12-step window states 219,313 MiB and held 182,610 MiB,
  measured).
  `--keep-forward off` runs without it. It is off on the exact route: with it the exact route gave the exact bytes
  over 12 steps, and no 59-step exact run with it has read.
- **Stopping a loaded program.** It ends by itself after 600 s without a request (`--session-idle-s N` changes
  that) and frees the card and the host memory it holds (213,931 MiB after two gradients with the forward kept, and
  142,632 MiB after two on the exact route, which keeps none; measured, the build before). `woof hex sensitivity --session-stop` ends it now, `--session-list` shows what is loaded, and
  `--session off` keeps none. A command attaches only to a program of the same plan, build, route, window length
  and words; anything else is stopped and started fresh, and the first line says what differed. In a batch job none
  is kept unless `--session on` is given. From Python, `woof.hex.ad_session.SensitivitySession` holds one program
  for a loop of targets.
- **Seconds, more targets: pass them in one command.** With `--objectives` every target after the first runs on the
  program already loaded. Measured (the build before, default route, two targets in one command, the second taking
  the first one's forward): the first gradient took 239.5 s and the second 180.5 s (243.0 s and 183.7 s with each
  target's answer files and map; 427.7 s for the whole command in the shell). On the exact route the first took
  289.6 s and the second 260.8 s (576.2 s in the shell; measured once, the build before). Earlier builds read
  247.3 s and 184.4 s with the forward kept, 239.5 s and 195.7 s without it, and 282.3 s and 254.8 s on the exact
  route.
  Those seconds were measured with the boundary-layer images of the builds before this one. With this build's default
  route, through this command on one 96 GB card (16 Nov): a first gradient 231.7 s, a further target in the same
  command 179.8 s, a later command that attached 178.1 s, and a first call with its answer check 617.6 s and 630.4 s
  (two runs). On the 12 km cut its gradient took 22.6 s and 14.7 s (first and later)
  against 23.4 s and 15.0 s with the images before, in one session on one card.

**The default route is fast, and differentiates more of the boundary layer than the exact route.** On this row
the boundary layer's backward runs without its tape, and from this build its linear model differentiates the
boundary layer's turbulence closure (the stability functions and the turbulence-energy terms), the plume's
transport of heat, moisture and momentum (with the plume's own coefficients held) and the boundary-layer height the
column hands to the surface layer, under a weak-shear rule: an interface whose forecast squared wind shear is under
1e-5 s-2 keeps its stability functions' value. The mixing length and the plume's own speed, area and condensation
stay held. The exact route holds all of these at the forecast's values, as the default route did before this
build, so the two routes' answers differ by design and not by rounding, and the command prints no
fast-against-exact figure: the figures the earlier builds printed were of the held form and are not true of this
one. On the 12 km cut of this storm box over 15 steps (one 32 GB card of compute capability 12.0; `adjoint-test` on the 12 km example row,
which runs this route by default, above) the test along its four directions read PASS with this build's default
route, read on 0.6.0's release build: bump inside (9.91e-04 from 1); descent inside (5.00e-04 from 1); near-ground moisture and the smooth draw unresolved (7.2e-03 and 1.5e-02 from 1). With the held
form the same test read FAIL on the exact route (the gradient's own descent direction 4.4 per cent and near-ground
moisture 12 per cent off the real model's change) and FAIL (bump inside, 0.0086 per cent off; descent OUTSIDE, 4.4 per cent off; near-ground-moisture OUTSIDE, 12 per cent off; smooth-draw unresolved (the real change read 0.899 to 0.956 of the gradient's prediction over the step sizes that count)) on the default route of the builds before.
Near-ground moisture's UNRESOLVED is not a pass: at ten step sizes of both signs the real change read 1.010 to 1.049
of the gradient's prediction (about 2 to 4 per cent short; the held plume speed and condensation, above). The
window's consistency check on this build read +0.63, +0.33, -0.87, -0.25, +0.96, -0.34, +0.11 and +2.26
single-precision roundings of the dot on seeded directions 1 to 8 (`adjoint-test --dot-directions 8`, one window,
one 32 GB card of compute capability 12.0, exit status 0): each within the bar of 4, and no one-signed drift (5 of 8 positive, mean +0.35,
standard error 0.34, within 2 standard errors of zero). With the transport limiter's derivative live (not this row's default), twelve seeded directions read within 4 roundings: worst 3.38, mean -0.15, standard error 0.38, no one-signed lean.
Through this command on the 3 km example both routes have
been read, each once on one 96 GB card of compute capability 12.0, and `adjoint-test --row hrrrv5-q3.96.38278.n40.60w91.30
--steps 59` ended **PASS** on the default route (exit status 0) and **FAIL** on the exact route.
The default route (the number cloud route, the live transport limiter and the three double-arithmetic dynamics
images): window dot 1.317e-08 (bar 2e-05) and whole-state dot 1.786e-07 relative (-1.50 roundings; bar 4; the 12
model fields), both PASS; the first window's finite-difference and Taylor checks 3.653e-04 against the 1e-02 bar,
PASS; at the row's own step sizes 0.3, 0.2, 0.1, 0.06 and 0.03 the bump 0.9996 / 0.9993 / 0.9989 / 0.9987 /
0.9996 of the real change, INSIDE (3.65e-04 from 1), and the gradient's steepest descent 0.9842 / 0.9894 / 0.9947
/ 0.9951 / 0.9981, INSIDE (1.92e-03 from 1); 2,751 s, card peak 94,162 MiB, host peak 420,360 MiB (the command
asked for 450,866 MiB of host on this machine). The row's step sizes stop at 0.03 because at 0.01 the descent
moves the measure (a mean temperature near 348 K) by only about 5 single-precision spacings of it, so that size
reads rounding, not the derivative; at sizes 1 to 0.01 the same direction read 0.9332 to 1.0044, UNRESOLVED. The exact route (the held boundary layer, now `--boundary-layer taped`), through the build
before this one: its window dot read 2.825e-08 (bar
2e-05) and its whole-state dot 1.313e-08 (0.11 roundings; bar 4), both PASS; its first window's finite-difference and Taylor
checks read 1.017e-02 against the 1e-02 bar, FAIL; the bump read 1.0102 to 1.0133 of the real change, UNRESOLVED
(1.02e-02 from 1); the gradient's steepest descent read 0.873 to 0.971, OUTSIDE (2.86e-02 from 1). It took 2,642 s,
a card peak of 84,942 MiB and a host peak of 262,306 MiB by its own count. Two directions (the bump and the descent) are shown inside the bar
at 3 km on the default route, none on the exact route.
`--boundary-layer taped` runs the exact route of the held boundary layer, the one to use for byte-for-byte
comparisons. Against the default route of the build before this one it cost 50 s more on a first gradient and 80 s
more on a further target (289.6 s against 239.5 s, and 260.8 s
against 180.5 s, where the default route takes the forward kept from the first target and the exact route runs its
own; measured once through this command on the build before this one, both routes on the same card, kernel set and
radiation kernels). A call with its answer check and one without gave the same exact answer bytes; against earlier
builds its answers moved with the window-end read, as the default route's did.
**The exact route is for windows up to about 30 minutes at 3 km, measured on this example.** An exact derivative of
the transport limiter grows where the forecast itself oscillates from step to step, so a longer window needs the
limiter's coefficients held; windows past that are for the default route. Asked for a longer window, the exact
route prints a one-line warning and still runs. The default route's compiled images are built for this card
family only, and on another the command stops and says so.

**What the answer check shows, and in which direction.** The check is the whole-state dot test over the window asked
for: every value of the start state moved at once, in a random direction. In that direction the 3 km check read,
through this command, 2.78e-08 on the default route and 1.75e-08 on the exact one over the 15-minute window (59
steps; 0.23 and 0.15 single-precision roundings of the dot against a bar of 4, pass; measured on the build before, with the refined cloud derivative). Those readings are of the boundary-layer images of the builds before this one; with this build's default route the check read 1.786e-07 on the 3 km example (-1.50 roundings against the bar of 4, pass; through `adjoint-test` and through a first `sensitivity`, each on one 96 GB card) and 7.49e-08 on the 12 km example (+0.63 roundings). Earlier builds, with the
cloud derivative of the builds before, read 9.1e-09 and 1.3e-08. In the direction
of a storm sensitivity (a 1 K warm bump low under an updraft, against the mean upward wind above it; measured on a
3 km recording of another storm day, with this kernel set) it reads 1.7e-06 on the default route and 2.2e-06 on the
exact one over the same window (14 and 18 roundings): over the bar on both. Over 12 steps it reads 1.6e-07 at the
storm (1.3 roundings) and 6.3e-08 a hundred km from it (0.5): both within the bar (the bar before this build, 1e-07,
failed the first). The command prints this beside its own verdict, and the verdict it prints is the random
direction's only.

**The answer check's bar, and why it is in roundings.** The check compares two numbers the engine computes from the same window: the tangent-linear model's `<y, M x>` and the adjoint's `<M^T y, x>`. If the adjoint is the transpose of the tangent-linear model they are equal, except for rounding. The model and its derivative run in single precision, so the two cannot agree to better than about one single-precision rounding of the dot (2^-23 of its size, 1.2e-07 relative). The bar is therefore stated in those roundings: the two sides must agree within 4 roundings (4.8e-07 relative) on every direction tested, and over 8 or more directions (`adjoint-test --dot-directions 8`, what the release check runs) their signed differences must not lean one way (the mean within 2 standard errors of zero). A missing or wrong derivative term reads tens to hundreds of roundings, or leans one way over many directions; rounding does neither. The bar before this build, 1e-07, was below one rounding, so a correct build passed or failed it by luck; `--dot-bar strict` still applies it. The check shows that the adjoint is the transpose of the tangent-linear model within 4 single-precision roundings; it is not a claim of exactness, and it says nothing about how well the gradient predicts the forecast. That is the separate gradient test against the real model (the `fd`, `taylor` and direction lines), with its own 1 per cent bar.

**Open accuracy items at 3 km.** For moisture and vertical-wind targets, the linear model's response has not been
shown to follow the real model. In the storm test above, the linear answer for the mean upward wind was 0.00023 m/s
per K of warm bump, and the real model gave 0.00069, 0.00077 and 0.00044 m/s per K for bumps of 1, 0.5 and 0.25 K.
Moisture after a low-level warm bump is not predicted at any window tried. Read 3 km sensitivities of moisture and
vertical wind as not yet validated. The wind part of a one-card gradient now carries the first step's surface-layer
path, which every earlier build left out. **Near-ground wind on the exact route, and on the default route before this build, is not right.** Along a low-level
wind nudge over the whole box the 12-step gradient of the held boundary layer read 1.37 times the real model's change
with the gated cloud derivative (not yet run along it with the number-following default), about a third too large; with `--cloud-derivative shipped` its
terms cancelled to about zero (the last row of the table below; measured on a 3 km recording of another storm day).
The cause of the 1.37 is the boundary layer's mixing, which the held linear model keeps at the forecast's values while
the real model moves it with the wind. From this build the default route differentiates the turbulence closure
(above); it has not been run along that nudge through this command. With the mixing differentiated and nothing of the boundary layer held
the same test read 1.006 over 12 steps, and over 59 steps that form ran away in one calm column. The command prints
this caution on every 3 km sensitivity.

`--boundary-layer guarded` (on the 3 km storm row; from 0.6.1 the 12 km example row takes it too, as above; not the default) runs the exact route with the boundary layer's
mixing differentiated instead of held, under one rule: where the forecast's own squared wind shear between two
model levels is under 1e-4 s-2, that interface's stability functions keep their value and carry no slope. Where
the rule binds it also removes the slope of the scheme's plume and cloud floors and of the turbulence energy
through those functions. Shown: over 12 steps on a 3 km recording of another storm day the gradient read 1.003 of
the real model's change along the box-wide low-level wind nudge that reads 1.37 on the other routes; on a 12 km
cut over 15 steps its consistency check passes with three cloud image sets and three seeds where the unguarded
form fails. Through the command on one 96 GB card, 59 steps with the default cloud derivative (one target with its
answer check): on 0.6.0's final wheel the whole-state check read 1.304e-07, +1.09 single-precision roundings against
the bar of 4 (4.77e-07), in 1,487.7 s with a host peak of 241,845 MiB. On the build before (the same digits on two
builds) it read 5.34e-08, no start field had a one-value spike (the largest value's share of the temperature field
4.0e-03), and it took 1,478 s and 243,432 MiB of host memory. Not shown: the gradient against the real model at 59 steps, the storm-direction
consistency check with the default cloud images, and other
directions (a near-surface measure's own descent direction read 0.67 to 0.71 of the real change for surface wind
and 0.35 to 0.44 for surface temperature on the 12 km cut over 15 minutes). The rule holds 43 per cent of the ten
lowest interfaces at 12 km; at a weak-shear place the cross-wind response reads about 0.13 under the unguarded
form. It is slower than the exact route and keeps no forward between gradients.

At 3 km the gradient of a cloud or rain target can be wrong in size and in
sign at single columns, because the cloud scheme's derivative mishandles a ratio of two rates that are both near zero
there. Measured over a 12-step window on a 3 km recording of another storm day: in the worst column tested, a
moisture bump's predicted change had the wrong sign and a temperature bump's was 5.6 times too large, while at three
healthy test points in the storm (a wind patch, a warm bump and a moist bump) the gradient agreed with the real model
to within 3 per cent. Such columns held a map's largest single-cell values. **The fix is in the 3 km storm row's
default from 0.6.0 (`--cloud-derivative number`, which keeps it; `--cloud-derivative gated` runs it alone; `--cloud-derivative shipped` runs the derivative of the builds
before).** It holds that one ratio (snow riming over snow deposition) at its forecast value where riming is too slow
to add the snow's own mass in an hour, and the riming fall-speed boost where a trace of cloud water would carry it to
its cap, and keeps the true derivative elsewhere; the forecast is unchanged, and the gradient's bytes change wherever
snow rimes a trace of cloud water. Measured over the same 12-step window, the gradient's prediction over the real
model's change, the builds before then the fix:

| test direction | `--cloud-derivative shipped` | `gated` |
|---|---:|---:|
| vapour at the one worst word | -538 | 0.999 |
| +1 K at the worst column | 5.62 | 0.973 |
| +1 g/kg at the worst column | -2.10 | 0.999 |
| +1 K, a healthy point | 1.001 | 1.001 |
| +1 g/kg, a healthy point | 1.019 | 1.019 |
| a storm-scale wind patch | 0.975 | 0.970 |
| low-level wind over the whole box | 0 | 1.367 |

Six of the seven directions are within 0.1 to 3 per cent with the fix. The last, near-ground wind, is still 37
per cent high: that is the boundary layer's held mixing (above), not the cloud scheme. Over the whole 59-step window
(engine's own route, one 96 GB card) the largest single moisture word holds 0.4 per cent of the squared moisture
sensitivity, where it held about 40 per cent before; the consistency check in a random direction reads 9.2e-08 on
the default route and 7.8e-08 on the exact route (against the 1e-07 bar that build's runner used, pass), and in a storm direction 2.06e-06 against
1.67e-06 before (both over the bar). Those readings ran images whose tangent and taped forms held two process rates in
single precision; this release ships the repaired images (the default route's gradient runs the block reverse, which
is the same bytes). Through this command, as the default, over the whole window they read 2.78e-08 on the default
route and 1.75e-08 on the exact one (measured, the build before). On the first day's recording the repaired
images read 3.9e-08 over 12 steps and 6.9e-08 and 4.9e-08 over 59 steps (default and exact route; pass), and in
the storm direction 2.14e-06 over 59 steps, over the bar as before the repair.

**Reflectivity: rain and droplet number follow the forecast (`--cloud-derivative number`, the 3 km storm row's
default from 0.6.0).** The gated form above holds rain drop number and cloud droplet number at their forecast
values. That makes the gradient of reflectivity wrong in size where it rains. Measured with both numbers held (an earlier form of the derivative,
which gates deposition at 200 s where gated holds it; gated itself was not read on this measure)
on this row's example over 59 steps,
along a nudge of the rain mixing ratio read on both sides, the predicted change of reflectivity summed over the
volume was 1.251 / 1.392 / 1.461 times the real model's change at nudges of 50 / 15 / 5 per cent of the rain, and on
a 12 km storm cut over 15 steps the predicted change of echo over 35 dBZ was 0.37 to 0.46 of it. The default now
lets both numbers follow, gives the rain-snow and rain-graupel collection tables their own slope between bins, and
holds snow and cloud-ice deposition only where it would add the species' own mass within 200 s. Measured the same
way:

| along the rain nudge, 59 steps | nudge 50 % | 15 % | 5 % |
|---|---:|---:|---:|
| summed reflectivity, numbers held (the earlier form) | 1.251 | 1.392 | 1.461 |
| summed reflectivity, `number` (default) | 0.930 | 1.035 | 1.086 |
| snow mass, earlier form / `number` | 1.490 / 0.953 | 1.449 / 0.926 | 1.504 / 0.961 |
| vapour mass, earlier form / `number` | 0.849 / 0.930 | 0.864 / 0.947 | 0.862 / 0.945 |

What a reflectivity gradient can be compared with: below a 5 per cent nudge of the rain the real model's own change
of summed reflectivity is not steady (echo appears and vanishes word by word, and the collection tables step
between bins), so no gradient can be judged against it there; echo over 35 dBZ alone and the column maximum are not
steady at any nudge size on this example, which is why no composite-reflectivity measure is offered. These
readings ran the bare engine line's runner with this row's kernel set and only the cloud images changed, one 96 GB
card, 15 Nov 2026; they have not yet been run through this command. The window consistency check of these images on a 12 km storm cut over 14 steps reads within
four single-precision roundings of the dot on all twelve directions read, with no one-signed drift (mean
+0.18, standard error 0.54); holding both numbers read 0.04 to 0.36 on two of them, so the numbers' derivative widens the
single-precision scatter, inside the bar. The forecast is the same under every
`--cloud-derivative` word.
The number route needs the transport limiter's live derivative (`--fct-frozen 0`, which this row runs on windows up
to 30 minutes): with the limiter's coefficients held, rain number's tangent grew until it was not finite, and this row's
adjoint-test stopped at step 28 of 59 on rain mass, rain number and reflectivity. On a longer window the command runs
`gated` and says so in one line; `--cloud-derivative number` there is refused. With the limiter live, through this
command on one 96 GB card of compute capability 12.0 (15 Nov 2026, once, on the line's build with this route and the live
limiter), `adjoint-test --row hrrrv5-q3.96.38278.n40.60w91.30 --steps 59` read: window dot 1.758e-08 (bar 2e-05);
finite-difference and Taylor checks 3.20e-04 (bar 1e-02); the bump 1.0020 / 0.9996 / 0.9989 / 0.9996 / 1.0003 of the
real change at step sizes 1 / 0.3 / 0.1 / 0.03 / 0.01, INSIDE (3.20e-04 from 1); the gradient's steepest descent
0.933 / 0.984 / 0.994 / 1.000 / 0.992, INSIDE (1.50e-04 from 1); the whole-state dot 1.903e-07, 1.60 single-precision
roundings of the dot, over the 1e-07 bar that build's runner judged by and inside the four roundings this release's
check judges by; 2,977 s, card peak 94,198 MiB, host peak 218,404 MiB. One direction of the whole-state dot was read,
so the check's no-drift half is not shown at 3 km.

**A second storm day.** The same 12-step comparison was run on the example's own day (the 2023-03-31 18Z start)
with the repaired images, for the mean upward wind on levels 27 to 38 within 150 km of the box centre, one run
each on a 96 GB card. A row is counted where the real model's two sides agree within 25 per cent. Along the seven
such storm directions drawn on that day (temperature and moisture at low, middle and upper levels, wind aloft) the
gradient reads 0.995 to 1.004 of the real model's change; along seven more inside or within 20 km of the target,
0.986 to 1.025. Over 170 km from the centre, where the target barely moves, five of seven are within 10 per cent
and two read -0.105 and 1.255. Eighteen of the 39 rows are not counted: the real model's own two sides disagree
there. With `--cloud-derivative shipped` every counted row reads the same to three digits. So the second day shows that
the fix leaves healthy directions as they were. It does not show a bad column repaired a second time: none of
these directions meets one, and a cloud or rain target has not been measured on that day.

**Which rows run which cloud files.**

| row | cloud derivative files | why |
|---|---|---|
| the 3 km storm box | `number` (default): the three `cloud-number/*-0x06-rd3600n100-nfr-nfc-ts-dg200.cubin` images of `ad-aux-cloud-number-sm120-v1.tar.gz`; `--cloud-derivative gated`: the three `cloud-gated/*-0xc6-rd3600n100.cubin` images of `ad-aux-cloud-gated-sm120-v2.tar.gz`; `--cloud-derivative shipped`: the kernel set's own cloud images | the fix above, with rain and droplet number following (reflectivity, above): the bad columns and the held-number error were both found at 3 km |
| the 12 km cut of the storm box | the kernel set's own cloud images; no `--cloud-derivative` option | the gated form has been compared with the real model at 3 km only |
| the 120 km global row and any row made with `--mesh` | the kernel set's own cloud images; no `--cloud-derivative` option | measured on a 96 km globe, below |

On a 96 km globe (one seeded direction, one run each, one 96 GB card) the gated images, before that repair, failed
the window check over 8 steps: 5.2e-05, with 141,698 of the tangent's forward values differing from the
forecast's. That was the single-precision fault named above: the repaired images read 1.5e-08 over the
same 8 steps with every forward value equal, beside 9.8e-09 for the globe's own images. Over 16 steps (2 hours)
the repaired images read 1.6e-07, over the 1e-07 bar that build's runner used, where the globe's own images read 2.9e-09; with the
double-precision tangent of the same rule, which is packed but which no command runs, 2.7e-08. So no global row
runs the gated form in this release.

Not yet measured: windows of 30 and 60 minutes, and a cloud or rain target on a second storm day. Separately, the gradient
damps a near-ground wind nudge about twice as fast as the real model does in its first physics step (measured).

**Which boundary layer the derivative is of.** The tangent and the adjoint of the boundary layer are generated from
MYNN-EDMF at commit c6d08709, the code NOAA's RRFS 44c0849 runs, and those of the surface layer from the MYNN
surface layer v6.0.0. A plain hrrrv5 forecast of this release runs MYNN-EDMF v6.1.1 and the MYNN surface layer
v6.1.0 by default. c6d08709 leaves the latent heat of the scheme's own cloud mixing out of the boundary layer's temperature
tendency, so where the boundary layer mixes cloud (stratocumulus, low stratus under an inversion) a sensitivity is
that of the older boundary layer, not of the one a plain forecast runs. The two surface layers differ only at the
first step of a run. The default route's form (above) is of the same c6d08709 code: it differentiates more of that
boundary layer, not a newer one. The derivatives of v6.1.1 and v6.1.0 are not in this release (the derivative of
v6.1.1 is planned for the next build); `docs/differentiable/README.md` gives the size of the difference.

**Who it is for, and what card it needs today.** It is built for labs and agencies with large NVIDIA cards, 48 to
96 GB. This release runs on **one card**, on the newest card family (compute capability 12.0) and, for the one row and the window lengths in the card-family table below, on compute capability 9.0. The 12 km
example needs **28,700 MiB free** on its default route (25,000 MiB with `--boundary-layer taped`) and has run on a
32 GB card of compute capability 12.0; the 120 km example needs **73,156 MiB free**
(80,000 MiB for the full-physics row) and the 3 km storm box 96,600 MiB, and those have run on a 96 GB card of compute capability 12.0. Before it downloads anything, a command stops and says why on a card of an older family (compute capability 8.0, 8.6 or 8.9, or 9.0 on a row with no 9.0 images) and on a card whose whole memory is smaller than its row needs (a 32 or 48 GB card for
the 120 km and 3 km examples, an 80 GB card for the 3 km box). Free card memory is checked after the row's mesh file
(2 MB for the 12 km cut) and before the rest of the example, and a card with less free memory than its row needs is
refused there. Splitting one gradient over several cards (`--cards 0,1` on `adjoint-test` and `sensitivity`) is experimental and claimed for nothing: a split gradient has not yet been shown equal to the one-card gradient, and the command says so before it runs and in its receipt. Measured on an earlier build of the release: on the 3 km storm box a 59-step gradient on two cards took 436 s against 489 s on one card of the same machine, with the wind part of the split answer 7.6 per cent off the one-card answer. On 0.6.0's final wheel the one-card gradient takes 180 to 232 s, so a split gradient is not shown faster either.

**Card families, and what was measured on each.**

| Card family (compute capability) | Card memory run | The forecast | The derivative commands |
| --- | --- | --- | --- |
| Blackwell (12.0) | 32 GB and 96 GB | Runs. One hour of the 12 km cut's forecast on NOAA's hrrrv5 deck, in exact mode with strict numerics, matches the patched native RRFS-MPAS reference in every value of its 27 history, diagnostic and restart files, one 32 GB card of compute capability 12.0: 85,508,314 values without the cumulus scheme (as the 12 km example runs), 86,751,014 values with NOAA's 12 km cumulus on (as the deck runs it). | Run. Every derivative figure in this README outside the 9.0 row was read on a 32 GB or a 96 GB card of this family. |
| Ada Lovelace (8.9) | 24 GB | Runs. The same two hours match the same references in every value of the same 27 files (one 24 GB card of compute capability 8.9, 2026-11-16). | Refused before any download. No derivative command has been run on this family. |
| Hopper (9.0) | 140 GB (the derivative commands only) | Not run for this release. The forecast admits any card of compute capability 7.5 or newer by the same rule (*Requirements*, above). Not compared with the native reference on these families. | Run for one row, experimental; the images compiled for this family are a separate pinned download the command fetches. Read from one run of each on one 140 GB card of compute capability 9.0, single precision, each from a plan recorded on such a card (`--init`, with `--case` on a limited-area row, or `--plan` naming one): `adjoint-test`, `tangent`, `sensitivity` and `param-grad` on the 3 km storm box (`--row hrrrv5-q3.96.38278.n40.60w91.30`) over windows of up to 15 steps (`adjoint-test`), 15 steps (`tangent`), 15 steps (`sensitivity`), 2 steps (`param-grad`): `adjoint-test` 1 step: whole-state dot -0.02 roundings against a bar of 4, card peak 110,292 MiB, 386 s; 2 steps: whole-state dot -0.12 roundings against a bar of 4, card peak 117,766 MiB, 517 s; 15 steps: whole-state dot -0.62 roundings against a bar of 4, card peak 125,482 MiB, 1577 s; `tangent` 1 step: whole-state dot -0.02 roundings against a bar of 4, card peak 72,150 MiB, 77 s; 2 steps: whole-state dot -0.12 roundings against a bar of 4, card peak 117,766 MiB, 234 s; 15 steps: whole-state dot -0.62 roundings against a bar of 4, card peak 125,482 MiB, 752 s; `sensitivity` 1 step: whole-state dot -0.02 roundings against a bar of 4, card peak 85,386 MiB, 201 s; 2 steps: whole-state dot -0.12 roundings against a bar of 4, card peak 92,880 MiB, 237 s; 15 steps: whole-state dot -0.62 roundings against a bar of 4, card peak 102,028 MiB, 823 s; `param-grad` 1 step: whole-state dot +0.01 roundings against a bar of 4, card peak 118,252 MiB, 165 s; 2 steps: whole-state dot +3.08 roundings against a bar of 4, card peak 118,274 MiB, 216 s; window lengths run: 1, 2 and 15 steps (a length between them is admitted and was not run by itself). These are runs of the row's default routes; no other route (`--boundary-layer`, `--cloud-derivative`) was run on such a card. On this family the 3 km storm box runs the launch-fused kernel set with six rewritten dynamics reverse rows, without the rewritten backward kernels the 12.0 default route of the 3 km box names, and the drag's direct image is left out by name. Of its 164 derivative images, 128 carry 9.0 code assembled from the shipped image's own PTX with a byte control (the same PTX gives a shipped family's code byte for byte), 16 from their own PTX without that control, and 12 were rebuilt from their recorded source with a byte control; 4 are built, with a control, from another shipped image of the row that the set's record names, and 4 carry code from the first build on such a machine, of which the row launches one (`moist_edge_coefficients_v841_f32`, the image of another kernel set); 5 run another shipped image than the set's own (listed in the table as stand-ins). Every image was assembled with the options its shipped image records. `SM90-IMAGES.json` in the set lists each image. `param-grad` runs the parameter bundle, whose boundary-layer and sea-ice images were built for this family from the recipes of the shipped 12.0 images (the sea-ice recipe gives the shipped 12.0 image byte for byte; the boundary-layer recipe gives other bytes that read the same numbers on a 12.0 card); its other images carry code from the first build on such a machine. On this family a command asks for the card memory its run of that window length held on the 143,771 MiB card (up to 141,818 MiB: about 2 GB to spare), so a smaller card is refused before the window starts; no smaller 9.0 card was run. Every other row (the 12 km box and the 120 km global mesh among them) and a longer window are refused by name before any download. |
| Ampere (8.0 and 8.6) | none for this release | Not run for this release. The forecast admits any card of compute capability 7.5 or newer by the same rule (*Requirements*, above). Not compared with the native reference on these families. | Refused before any download. No derivative command has been run on these families. |

The derivative commands are tied to a card family twice over: their compiled images are one family's code, and an
example plan replays only on the family it was recorded on, because its forward kernel images are that family's code.
The shipped plans are Blackwell's, and so are the images, with one more set compiled for compute capability 9.0 (the row above); a 9.0 card records its own plan. The forecast is not tied this way: it compiles its kernels for the card
it finds.

A recording of an ordinary hex forecast is replayed launch by launch, and every kernel launch is paired with a
derivative rule or a derivative kernel, so the tangent and the adjoint follow the forecast the engine actually ran.
Gradients are a separate process that reads the recording; the forecast command does not run them.

**The 120 km example: the quick check that an install works on a large card.** The same install, four commands; the
first on a plan runs the answer check, and `tangent` and `sensitivity` after it take its verdict (seconds under "What
the commands use" below). They need a card with 73,156 MiB free (80,000 MiB with `--row hrrrv5-full-x1.40962`): at
peak `adjoint-test` held 71,156 MiB, and 78,206 MiB on the full-physics row (one 96 GB card of compute capability 12.0, the
build before):

```bash
woof hex adjoint-test --out at
woof hex tangent      --steps 3 --out tl
woof hex sensitivity  --steps 3 --metric theta_m --box 30,48,-105,-80 --levels 1-10 --out se
woof hex param-grad   --steps 3 --check --out pg
```

On this example `adjoint-test` runs its own window, 1 step (12 minutes), and reruns the real model at eight step
sizes a factor of two apart (2 to 0.015); `tangent`, `sensitivity` and `param-grad` keep the row's 3 steps. On a
working install it ends **PASS**, exit status 0: the checks and the whole-state dot pass (fd and Taylor 2.1e-04
against 1e-02, whole-state dot 7.7e-09, 0.06 single-precision roundings of the dot against 4) and the bump and near-ground moisture are inside the bar (2.1e-04
and 8.5e-04 from 1); card peak 60,734 MiB, host peak 73,994 to 74,072 MiB, 271.9 to 307 s (two runs, one 96 GB card of compute capability 12.0 each, 15 Nov). The steepest
descent and the smooth draw stay UNRESOLVED and the command names both limits under its directions. Over the row's
3-step (36 minute) window the test cannot pass: at 120 km the real change per unit step moves by 1 to 6 per cent
between neighbouring step sizes, so only the bump resolves and `--steps 3` ends NOT PASSED (UNRESOLVED), exit status 1.
Over 2 steps (24 minutes) the steepest descent settles at 0.977 to 0.987 of the real change and reads OUTSIDE the bar
(1.74e-02 from 1), so `--steps 2` FAILS; centred (each step size at both signs) it reads 0.986 to 0.992, a gap
of about 1 per cent along minus the gradient that the 1-step window cannot show and that is not yet explained (`docs/differentiable/LIMITS.md`). Otherwise a failed check or an OUTSIDE
direction is what a broken install shows. Because the test's verdict is for its 1-step window, the first 3-step
command on a plan runs its own answer check. The full-physics row (`--row hrrrv5-full-x1.40962`) is offered: its cloud tangent now runs in double precision, and its 8-direction dot test reads no drift on this release (`CHANGELOG.md`). On an
earlier build the same command with it PASSED, exit status 0: 3 directions resolved (bump 1.3e-04, descent 1.4e-03, near-ground moisture 3.3e-04 from 1), whole-state dot
1.7e-08, 306 s on one 96 GB card. Its boundary layer runs the floored form by default (`--boundary-layer floored`):
the turbulence-energy path of the live mixing is bounded where the turbulence speed goes to zero. Without the floor
(`--boundary-layer taped`, the row's own images) the descent reads OUTSIDE, 0.949 and 0.954 of the real change centred
(`docs/differentiable/LIMITS.md`).

Use Python 3.14 and the `ad-example` extra: the example replays CUDA library files of exactly cupy-cuda13x 14.2.0 and
cuda-toolkit 13.4.3 built for CPython 3.14, and the `ad-example` extra pins both. In any other Python, or with another extra,
the commands stop before any download and say what to install. The full-physics row (`--row hrrrv5-full-x1.40962`) is
offered: its cloud tangent now runs in double precision, and its 8-direction dot test reads no drift on this release (`CHANGELOG.md`). The example's files (four archives, about 2.4 GB) download once on first use and are checked by
SHA-256.

| command | what it gives |
|---|---|
| `woof hex tangent` | the tangent-linear forecast of a perturbation (default: a 1 K theta bump), written to `tangent.nc` |
| `woof hex adjoint-test` | on a temperature bump (`bump`): the dot test, a finite-difference check, a Taylor series over five bump sizes and a zero-direction check; the whole-state dot test; then the gradient's prediction against the real model's change along further test directions, one more window each (`descent`, the gradient's own steepest descent; `near-ground-moisture`; `smooth-draw`; `--directions` picks them). It checks the linear model a plain `sensitivity` on the same row runs: on the 3 km storm box and its 12 km cut that is the default boundary-layer route (`tape-free`), and `--boundary-layer taped` checks the exact route's held boundary layer instead; the command prints the route it checked (a `boundary layer` line before the windows and a `linear model` line with the verdict) and its receipt names it. PASS needs every check inside its bar, no direction outside the bar and at least two independent directions resolved; a direction the forecast cannot resolve is printed UNRESOLVED and never counts |
| `woof hex sensitivity` | the gradient of a scalar forecast measure (for example a box-mean theta) to the start state, written to `sensitivity.nc`, with a map drawn by the Rust renderer |
| `woof hex param-grad` | the gradient of a measure with respect to five physics constants; `--check` adds the parameter dot test |

**The 120 km example's near-ground maps are an install check, not a forecast sensitivity.** Measured on this example
(3 steps; nudges on model levels 2 to 4 within 900 km of 38.5N 93W; the target is the mean temperature over 30 to
48N, 105 to 80W, levels 1 to 10; scored on the 87 of 348 box columns where the real forecast answers a nudge
steadily; the same with the radiation's random cloud sample held or live): along a low-level east wind nudge of
0.01 to 0.3 m/s the gradient predicts 0.09 of the real model's change; along a low-level temperature nudge 0.77 of
it; along a moisture nudge 1.4 to 1.9 times it. The cause is the one named for the 3 km example: the boundary
layer's mixing is held in the linear model. With it differentiated the wind test read 1.00 (measured); that form is
not in this build. In some 60 to 80 columns of this example the real forecast flips under any nudge, however
small, so no derivative exists there. `sensitivity` prints this caution on the 120 km example.

**What the commands use** on the 120 km example (3 steps, one 96 GB card of compute capability 12.0, fresh install, one
run each). The 120 km example is the quick check that an install works: a mesh this small leaves the card mostly idle,
so its seconds and memory say nothing about a real mesh (for those, the 3 km storm box below).

| row | card memory at peak | host memory at peak | seconds: adjoint-test, tangent, sensitivity, param-grad |
|---|---|---|---|
| `hrrrv5-x1.40962` (default) | 71,156 to 71,282 MiB | 74,860 to 74,923 MiB | 271.9 to 307 (1 step), 158.1, 175.2, 186.1 |
| `hrrrv5-full-x1.40962` | 78,206 to 78,328 MiB | 104,871 to 105,017 MiB | 305.6 (1 step), 186.0, 220.0, 222.0 |

`adjoint-test` runs its own 1-step window with every test direction (above; its card peak 60,734 MiB on the default
row and 76,114 MiB on the full-physics row). On an earlier build, which ran it over the row's 3 steps with one
direction, it read 208.7 s and 253.2 s.

Each of these seconds includes the command's own answer check, and the first command also pays for the download.
The answer check is a whole-state dot test of the adjoint against the tangent-linear model and, on these rows, a
second window proving that the memory left out of that dot is never read: two extra windows, 127 s of the 175.2 s
`sensitivity` above. The check belongs to the recorded forecast and the engine, not to the measure you ask about, so
it runs once per plan: the first command on a plan runs it and keeps its verdict, and a later `tangent`,
`sensitivity` or `param-grad` on the same plan, engine build, kernel set, card family, step count and row prints one
line saying when the check passed and what it read, and does not run it again. Any change to those things runs it
again. `adjoint-test` always runs it, and `--strict` runs it on any command.

**A later command, and the test directions.** Measured on the build before, the four commands in the order above on
one card: `adjoint-test` 219.4 s (the answer check, one test direction, the bump, and the example's files taken
from a local folder), then `tangent` 32.9 s and `sensitivity` 47.3 s, each taking the kept verdict, and
`param-grad --check` 181.7 s, which runs its own check. On the full-physics row `adjoint-test` took 253.3 s and a
`tangent` after it 29.5 s. `adjoint-test` now runs three more test directions after the bump, one more window each, on its own 1-step window:
271.9 to 307 s on the default row and 305.6 s on the full-physics row (an earlier build of 0.6.0), ending PASS
there; with `--steps 3` it took 443 s and 548 s on the two rows and ended NOT PASSED (UNRESOLVED), only the bump
resolved ([the limits](https://github.com/recastsystems/gpuwm-hex/blob/v0.8.0/tree/docs/differentiable/LIMITS.md)). A FAIL along a direction
is a reading of the gradient along it, not of the install: the receipt's `checks_passed` is the verdict of the
first window's checks and the whole-state dot test alone.

**The words of `sensitivity`.**

- `--objectives FILE` takes every measure in a JSON list (`metric`, `levels`, `box`, `circle`, `name`) in one command,
  each with its own folder, answer and receipt; on a row with a gradient line (the 3 km storm box) every measure runs
  on one loaded program, so the later ones do not pay the program's start again.
- `--checked-forward` compares every forward step of the gradient with the recording (slower: it turns the gradient
  line off).
- `--boundary-layer tape-free|taped|guarded` chooses how the boundary layer's backward runs on the 3 km storm box
  (`guarded` also on the 12 km example row, from 0.6.1).
  `tape-free`, the default there, is faster and from this build differentiates the boundary layer's turbulence
  closure, the plume's heat, moisture and momentum and the returned boundary-layer height, which the exact route
  holds (above). `taped` is the exact route of the held boundary layer, for windows up to about 30 minutes at 3 km (a longer one runs with a
  warning). `guarded` is the exact route with the boundary layer's mixing differentiated under a weak-shear guard
  (above): a named option for a near-ground wind question over a short window, slower, with no forward kept.
- `--keep-forward on|off` on the 3 km storm box's default route: `on`, the default, lets a further target and a
  later attached command take the forward of the gradient before (above); `off` runs every forward and holds
  91,044 MiB less host memory between gradients.
- `--cloud-derivative number|gated|shipped` on the 3 km storm box: `number`, the default from 0.6.0, runs the cloud
  scheme's corrected derivative with rain drop number and cloud droplet number following the forecast (below);
  `gated` runs the corrected derivative with both numbers held; `shipped` runs the derivative of the builds before.
- `--session on|off`, `--session-idle-s N`, `--session-name NAME`, `--session-list`, `--session-stop [NAME]`: the
  program a 3 km `sensitivity` command leaves loaded for the next one (above).
- `--first-gradient recorded|direct`: `recorded`, the default, takes the gradient from a recording of the forecast.
  `direct` is not in this release: it is refused, with what it covers and where it would pay.
- `--strict` runs the answer check on this card even where a verdict was kept.

**Larger meshes: what box to bring and how long a gradient takes.** These are measurements of the engine on one 96 GB card of compute capability 12.0. The 60 km mesh is not a command of this release; the 3 km storm box is (below).

| mesh (cells) | window | card memory at peak | host memory at peak | one gradient |
|---|---|---|---|---|
| 60 km global (163,842) | 29 steps, 2 h 54 min | 85,080 MiB, with the tape streamed through the host | 161 to 193 GiB | 958 s from a recording already made; 1,163 s for the first gradient of a recording |
| 3 km storm box (38,278) | 59 steps of 15 s, about 15 min | through this command 89,966 MiB and 91,648 MiB on the default route, 89,040 MiB on the exact route (measured, the build before) | through this command (measured, the build before): default route with the forward kept, admitted on 249,661 MiB and peaked at 233,301 MiB; exact route, no forward kept, 158,617 MiB and 151,835 MiB; a first call with its answer check, admitted on 258,057 MiB, peaked at 241,895 MiB | through this command, from the packed recording (measured once, the build before): default route, a first gradient 239.5 s (243.0 s with its answer files and map), a further target in the same command 180.5 s (183.7 s), a later command that attached 181.1 s in the shell. Exact route: 289.6 s first and 260.8 s further. Earlier builds with no forward kept: a further target 195.7 s, a later command that attached 205.3 s. A new forecast is first recorded, about 28 min |

The card figures sit near the card's size because the tape and the working areas are given budgets that fill the
card; they show the job fits a 96 GB card, not what a smaller card would need.

**How far in time the gradient can be trusted.** Measured as the fraction of the real model's change that the
tangent-linear model explains (1 is perfect, 0 is no better than predicting no change), all levels, with 0.7 as the
line:

- 120 km, default row (mountain-drag closure held): about **3 hours**. At 3 hours temperature 0.78 to 0.82, wind 0.90
  to 0.91, moisture 0.76 to 0.79 on three dates; at 6 hours temperature falls to 0.61 to 0.64.
- 120 km, `param-grad` and rows made with `--suite hrrrv5-exact` (mountain-drag closure differentiated): about
  **1 hour**. The full row holds the closure from 0.6.0, as the default row does: held, its tangent explains 0.59
  to 0.70 of the real temperature change and 0.76 to 0.83 of the wind change at 6 hours on the three dates
  (tangent-only runs, 30 steps, one 32 GB card of compute capability 12.0).
- 60 km: about **3 hours**; in one of two places temperature reads 0.63 to 0.65 near 3 hours.
- 3 km storm box: shown to **14 min 45 s** only, for temperature after a low-level warm bump (0.92). Moisture after
  that bump is not predicted at any window tried (0.13 to 0.30). For a 1 K nudge aloft, temperature falls to 0.60 at
  10 minutes (0.85 at half the size). For the mean upward wind above an updraft after a 1 K low-level warm bump, the
  linear answer was a third of the real change, and the real change was not in proportion to the bump (one point, one
  day): moisture and vertical-wind targets at 3 km are an open accuracy item.

Six hours is not claimed on any mesh. The full table, with each row's settings and where it falls off, is "How far
the gradient can be trusted" in [The differentiable engine](https://github.com/recastsystems/gpuwm-hex/blob/v0.8.0/tree/docs/differentiable/README.md);
its no-model baseline is 0, a forecast of no change.

**A 3 km gradient taken on the 6 km mesh: measured, and not runnable on the example this release ships.** The
3 km storm example below refuses `--gradient-mesh 6km` in one sentence, before any download, and no other shipped
example has a 6 km companion: the route runs only with your own 3 km recording of 2024-05-21 15Z given with `--plan`
(why, at the end of this paragraph). What it is: `woof hex sensitivity --gradient-mesh 6km` on the 3 km storm box
(mesh `q3.96.38278.n40.60w91.30`) takes the gradient on a 6 km cut of the same region (10,014 cells against 38,278)
and carries it back to the 3 km cells. `--gradient-mesh native` takes it on the mesh itself, and so does the default,
`auto`, until the 6 km route has been shown on more targets. The receipt and `sensitivity.nc` say which mesh the
gradient was made on and that its answer check was made on the 6 km operator. Where it was shown: one storm (the HRRR
start of 2024-05-21 15Z over eastern Iowa), one target (the mean modified potential temperature over the 150 km circle
at 40.6N 91.3W, every level), one 885 s window, one 96 GB card of compute capability 12.0. There the 6 km gradient took 95
to 98 s against 499 to 502 s for the 3 km one (an earlier build's times; on 0.6.0's final wheel the 3 km gradient takes
180 to 232 s on such a card, and the 6 km one was not timed again), pointed the same way (cosine above 0.99 for temperature and moisture),
and the real 3 km cost fell 0.995 as much along it as along the 3 km gradient. Only cell fields are carried, not the
edge winds. A target, day or window outside that is refused by name. The 6 km plan that ships is of that
2024-05-21 15Z start, so on the storm example below (a forecast from 2023-03-31 18Z) the command refuses the 6 km
route in one sentence: its gradient would be of another forecast. Give `--plan` with a 3 km recording of
2024-05-21 15Z to use it. On the storm example's own forecast the 6 km route was measured and is not offered: for
the mean modified potential temperature of the lowest ten levels over the same circle the carried 6 km gradient read
cosine 0.992 for temperature and 0.986 for moisture against the 3 km one, and for the mean water vapour on every
level 0.80 and 0.96, where the day the route is offered on read above 0.99.

More on the 3 km storm example (the row `hrrrv5-q3.96.38278.n40.60w91.30`, near the top of this section). Its plan is
one hour of the HRRR 2023-03-31 18Z start: 3 steps by default, up to 239. `--init example` records a plan of its own
from that start (not yet run through to a gradient on a card in this release). A 59-step `sensitivity` keeps its checkpoints in host memory; `tangent`, `adjoint-test`,
`param-grad` and `--checked-forward` keep every step and write what does not fit to the output folder, and the
command states that disk before it runs and stops if the folder has less. Of its commands `sensitivity` and the 59-step `adjoint-test` have run from a plain install on a card; `tangent` and `param-grad` have not been run on this row that way. On this row `adjoint-test` runs two test directions by default, `bump` and
`descent`; `--directions all` runs the four, one more window of the box each.

Limits, in short. The 120 km example covers 1 to 3 steps, the 12 km example 1 to 15 and the 3 km storm box 1 to 239;
any other count is refused before anything downloads, with the counts the example covers. A plan recorded with `--init` has not yet passed
the strict check, and a plan replays only on the card family it was recorded on. What each row differentiates and
holds, how to read the output, and the rest of the limits:
[The differentiable engine](https://github.com/recastsystems/gpuwm-hex/blob/v0.8.0/tree/docs/differentiable/README.md).

