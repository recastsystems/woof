# Same-host resident partitions

`forecast` accepts `--devices 0,1` or its alias `--samehost-devices 0,1`.
Each listed ordinal owns one resident partition. With a prepared grid, the
forecast can generate its layouts. To reuse a partition of that grid, pass
both `--samehost-layouts mesh.part2.K3.npz` and
`--samehost-part mesh.graph.info.part.2`.
Repeating an ordinal, such as `0,0`, checks concurrent ranks on one card.
For a regional forecast from a source cycle, start with
the [worked regional example](../hex-point-hrrr.md#run-one-regional-domain-across-cards-on-one-host-experimental).
The regional door can build the partition from the cut grid.

The regional door carries the row's physics suite when additional
`--forecast-arg` values are passed. An LES dynamics selection keeps the suite
and supplies the required off boundary-layer, convection and drag schemes
unless those keys were explicit. After the init stage, `mesh-rows.json`
records the init's own atmospheric and soil dimensions. The WOOF-ArWen
`mynn_ruc_gsl_column` route is refused up front on a limited-area row that
declares four soil levels; its RUC column requires a nine-soil row.

The partition builder supports closed and regional meshes. Regional layouts
retain missing-cell sentinels and each rank's native garbage element. The LBC
pool gathers the rank's real global rows before the existing CUDA derivation.
Every rank also carries the canonical garbage sounding donor and its K=3
neighborhood, so the derived garbage columns use the one-card donor.

### Experimental balance for graded meshes and column work

Automatic layouts normally use the bundled METIS cut with unit vertex
weights. On `regional` and `forecast`, pass
`--samehost-devices 0,1 --samehost-partition balanced-halo` to try the
experimental cut. Leave out prebuilt layout and partition flags when using
this option.

The cut balances cell count and adds a separate fine-cell count when the
cell-area distribution shows a pronounced spacing contrast. With
`--samehost-column-costs work.npy` it also balances your estimated work
across the ranks. Save one finite positive value per cell in global order
on the exact forecast grid. Measured per-column times or relative physics
work estimates can be used. A uniform cost is equivalent to cell count.

For HRRRv5 forecasts with TEMPO, add
`--samehost-partition balanced-halo --samehost-column-cost-model tempo-start`
to a `regional` or `forecast` command that requests at least two devices.
The model estimates TEMPO work from the initialized forecast state. A
level with condensate or supersaturation can activate microphysics for
the full column. The estimate charges one unit per dry level, four
additional units per level of an active column, and one more unit per
condensate-bearing level. The balance is specific to the start state.
The model and a user-supplied cost array are mutually exclusive.

To build the same assets ahead of time from your grid and init, run

```sh
python -m woof.hex.drivers.samehost_layouts_v841 --grid grid.nc --init init.nc \
  --ranks 2 --output-dir assets --partition-method balanced-halo \
  --column-cost-model tempo-start
```

The builder tries contiguous METIS cut and volume candidates. It first
minimizes any excess above the 3% balance allowance, with rounding for
indivisible weights. It then minimizes the largest rank's three-ring halo,
total halo cells and cut edges, in that order. The layout receipt reports
the selected candidate, its constraints, and the other candidates' loads
and halos. The experimental cache is separate from the default.

The executor uses the existing dycore round sites, one compute stream per rank,
device byte packets, peer copies when available and pinned host staging
otherwise. `--samehost-transport staged` selects the staged route explicitly, and `--samehost-transport peer` asks for card-to-card copies: through NCCL between the rank processes where every pair of cards reaches the other, else through host memory, and the run says which.
Each round enqueues producer and consumer CUDA fences. Compute streams wait
for all consumers before packet or pinned-buffer reuse. A completion worker
retains field owners until its blocking CUDA event finishes; exchanges do not
poll events on the host. A failed rank stops the group. A shared clock advances
only after every rank completes the step.
With fast numerics, the default, the dynamics between two exchanges is replayed as one CUDA graph, by the rule of size of one
card (docs/fast-mode.md, "Several cards").

Memory admission sums the resident-rank predictions on each card, including
halos. It charges the card margin once after the sum. Preflight verifies
layout ownership, file hashes, device assignments and admission, then runs
the ordinary host preflight before constructing rank stacks.

On the MPAS physics route, one rank alone on its card is priced by a ledger of
the arrays that rank holds (`woof.hex.mpasphys.rank_ledger`, rows in
`data/mpas-rank-ledger.v1.json`), from the real partition: the columns the rank
owns and the columns it holds with its three halo rings. Each term names an
array group, what it scales with and where its number was measured. The resident
physics fields and the output diagnostics buffers are the numbers every run
writes into `native-physics-receipt.rankN.json`; the rest is what measured cards
held beyond those. The ledger gives two sizes. A rank's comfortable size is what
its card shows when it has room, cached work arrays included; what it needs is
that less the cached work arrays a measured run completed without. The door
refuses a card with less free than the rank needs, and says so on stderr and in
`device-memory-admission.json` (`admitted_below_comfortable_bytes`) when it
admits a rank under its comfortable size; such a run returns cached work arrays
at physics boundaries by itself.

The receipt-backed row was measured with the 0.7.0 tree on RTX PRO 6000 cards
(97,887 MiB), mesoscale_reference, 55 levels, fast numerics, one rank process
per card: the 24 km globe (x1.1024002) on 2 and 4 cards, the 15 km globe
(x1.2621442) on 4 (its fullest card held 84,194 MiB) and on 3 (every card filled, and the run completed), and the variable globe
g2b (537,346 cells, a 3 km cap) on 2 and 4. Since 0.7.0 a rank process lets go
of each halo round's fields once the round's fence is queued; before, a rank
kept every step's halo temporaries and held 5 to 12 GB more a card (the 0.6.2
row is kept in the file as the record). The largest term is split by what its
arrays scale with, from an allocation census: arrays with a level dimension
follow the init's level count, more or fewer; arrays without one do not. A
suite or build with measured splits of its own is a row in that file.

Process ranks of an WOOF-route suite (tempo_edmf) are priced by their own row
of the same file (`rank_ledger.arwen_rank_ledger`): a part per card, a part per
local column and level, the suite's scalar blocks (its species count from the
physics backend row) and the monotonic limiter's scratch for the species a pass
the schedule will use. The levels are read from the init. A 127-level 15 km
rank on 8 cards fits a 96 GB card at one species a pass and not at seven.

Every door that states how many cards an MPAS-route globe needs, or how much
memory each card needs, reads the same ledger, so their answers cannot drift
apart and all move together when its rows are refitted: the forecast door (the real
partition), the plan (`woof hex global ... --stage plan`, its `cards` entry:
the fewest cards whose largest rank fits each visible card's free memory, with
every count's price), `woof hex mesh-plan` (`card_fit.predict` and its
by-card list), the ensemble door's `--cards-per-member auto`, and the box
lease size (`cards.lease`: the largest rank's comfortable size). Before the
partition is built, the largest rank's owned and local columns are estimated
from the cell count (`rank_ledger.largest_rank`, fitted on the door's real
partitions of the 24, 15 and 13 km globes; no real rank is above it). One card
is the one-member curve, not the ledger. Ask the plan for the count on your
cards rather than reading one from this page.

Every one of those doors keeps the same margin over a rank's price as the
one-card door keeps over a run's peak: 10 % (`rank_ledger.margin_fraction`).
A split whose ranks would fill their cards to the top is not a default: on
empty 96 GB cards the doors answer 2 cards for 24 km, 4 for 15 km, 5 for 13 km
and 8 for 10 km. The explicit `--memory-margin FRACTION` lowers the share for
one run (the door prints a warning): 15 km then runs on 3 cards (it completed
with every card at 96.5 to 97.0 GB), and the refusal names the largest
fraction that admits. A rank that fills its card returns cached blocks at
every physics boundary and can die on its first extra product pass, history
frame or physics step. The same rule holds for WOOF-route ranks: tempo_edmf
at 15 km and 127 levels on 8 cards is admitted only with the override.

On the engine-column route, `--samehost-reference boundary-fingerprints.jsonl`
compares reconstructed owned regions with a single-card reference at each recorded boundary. With a
reference the default interval is one step. Without a reference the default is
zero: initial and final boundaries only, because hashing the whole committed
state after every step costs several seconds per step on a large mesh.
`--samehost-fingerprint-every N` sets the interval explicitly in either case. History uses the existing diagnostic preparation and writer;
the receipt records every published field hash, backend boundary hashes and
final dynamics-forcing hashes. The three named, unconsumed staggered-u batch
carriers are retained as per-rank artifacts instead of silently discarded.

## Strict regional identity

On the 3 km Kentucky HRRRv5 disk, strict runs on one and two H100 cards
finished 200 steps at 18 seconds per step. At initialization and at hour
one, 292 history and 330 diagnostic array hashes matched. The cut crossed
every lateral boundary ring, and the whole-domain arrays include the
interior and every owned row on both sides of the cut. This comparison
covers the two saved frames. The same strict comparison on the MPAS
`convection_permitting` suite with LES disabled matched 256 history and 238
diagnostic array hashes.
[Kentucky strict comparison receipts](https://github.com/recastsystems/gpuwm-hex/tree/v0.8.0/tree/benchmarks/receipts/kentucky-regional-3km-strict.json)

In the default (fast) numerics of 0.8.0 one card and several differ by
rounding. A 3 km `hrrrv5` region of 86,380 cells (Iowa, 21 May 2024,
6 hours) gave the same forecast on two and on four cards in every field,
and another on one card: at hour 0 the cell winds differ in the last
bit, and the difference grows as rounding does. After 6 hours 8.0 and
8.1 % of the region had echo over 35 dBZ, and 2 m temperature differed
by 0.45 K (root mean square). For one answer on any count of cards use
`--numerics strict`.

Use the same numerics setting for both card counts. On the one-card
3 km HRRRv5 case, changing from strict to fast changed 54 of 146 terminal
history hashes and 119 of 165 terminal diagnostic hashes.
[Precision control](https://github.com/recastsystems/gpuwm-hex/tree/v0.8.0/tree/benchmarks/receipts/kentucky-regional-3km-precision-control.json)

To repeat the comparison, use the [Kentucky regional command](../hex-point-hrrr.md#kentucky-from-hrrr)
with `--fine-dx-m 3000 --background-km 96` and add
`--forecast-arg=--numerics=strict --forecast-arg=--no-store` in both runs. Use
`--work-dir kentucky-strict-one` without a device list for the
reference and `--work-dir kentucky-strict-two --devices 0,1` for the
split. Keep the cycle, domain, physics and history schedule the same. Run
the comparison in the forecast's Python environment. It checks the
variable names, dimensions, data types and stored values for both saved
times in the history and diagnostic files. To check MPAS in place of HRRRv5,
pass `--physics-backend mpasphys` and
`--physics-suite convection_permitting` on both arms.

```bash
python - kentucky-strict-one/forecast kentucky-strict-two/forecast <<'PY'
from hashlib import sha256
from pathlib import Path
import sys

from netCDF4 import Dataset

def fields(path):
    with Dataset(path) as dataset:
        dataset.set_auto_maskandscale(False)
        dataset.set_auto_chartostring(False)
        return {
            name: (field.dimensions, field.shape, field.dtype,
                   sha256(field[...].tobytes(order="C")).hexdigest())
            for name, field in dataset.variables.items()
        }

reference, split = map(Path, sys.argv[1:])
for kind in ("history", "diag"):
    count = 0
    for time in ("06.00.00", "07.00.00"):
        name = f"{kind}.2026-12-03_{time}.nc"
        left, right = fields(reference / name), fields(split / name)
        if not left or left.keys() != right.keys():
            raise SystemExit(f"{name}: variable inventories differ or are empty")
        for variable in left:
            if left[variable] != right[variable]:
                raise SystemExit(f"{name}: {variable} differs")
        count += len(left)
    print(f"{kind}: {count} array hashes match")
PY
```

The regional class mint and boundary contract check the grid and its
boundary kernels before the forecast. Compare completed forecast frames to
check strict identity across the partition. Use the frame comparison for
the MPAS physics route. The `--samehost-reference` option above takes an
engine-column boundary fingerprint file.
On the 1 km Kentucky HRRRv5 disk, both forecasts completed 300 six-second
steps. All 292 history and 330 diagnostic array hashes matched across the
initial and 06:30 UTC frames. The cut crossed all lateral boundary rings,
and NCCL's startup peer test passed.
[Kentucky 1 km half-hour strict receipts](https://github.com/recastsystems/gpuwm-hex/tree/v0.8.0/tree/benchmarks/receipts/kentucky-regional-r250-30m-strict.json)

The one-card default also has a separate control. On the 1 km HRRRv5
disk, fresh processes using the published wheel and the wheel with the
experimental card-selection code each finished 50 steps on the same
card. With no device list, all 146 saved arrays matched in the terminal
frame.
[One-card default control](https://github.com/recastsystems/gpuwm-hex/tree/v0.8.0/tree/benchmarks/receipts/kentucky-regional-r250-default-control.json)

In a separate full-hour test with fast numerics on the same Kentucky
disk, the one-card published wheel and both split doors finished 600
steps. All 146 terminal history arrays matched across the three runs.
The one-card wheel and direct split also matched all 165 terminal
diagnostic arrays. The mapped fields had zero error near the cut and
where it crossed the lateral boundary.
[Fast comparison](https://github.com/recastsystems/gpuwm-hex/tree/v0.8.0/tree/benchmarks/receipts/kentucky-regional-r250-1h-fast.json)

See [regional benchmarks](../benchmark-ledger.md#kentucky-regional-scaling-and-capacity)
for measurements of forecast speed and capacity.

## MPAS-physics route: one process per card

On the MPAS-physics route (the hex default), `--samehost-devices` runs one
process per card by default on Linux: rank 0 stays in the forecast process and
ranks 1..N-1 are child processes that hex starts itself (no MPI, no mpi4py, no
second Python). Each rank has its own interpreter and sees only its own card,
so its host launch work runs on its own core on any CPython, with or without
the GIL. With NCCL, the ranks can exchange GPU halo packets directly when
peer access passes startup checks. The staged route uses shared host memory
registered for DMA in both processes. The executors use the same round
sites, packets, byte kernels and gather order. See the [regional transport
measurements](../hex-point-hrrr.md#run-one-regional-domain-across-cards-on-one-host-experimental)
for examples of peer transfer and host fallback.

`--samehost-ranks threads` (or `WOOF_HEX_SAMEHOST_RANKS=threads`) keeps every
rank a thread of the forecast process. On a Python with the GIL that executor
prints a warning, and its receipt records `rank_host_parallelism:
"serialised (GIL)"`. `samehost-rank-launch.json` records the executor, each
rank process's PID, interpreter and CPU seconds.

Measured on 8x RTX 5090 (no peer access), r700 zoom globe (286,530 cells),
convection_permitting, fast numerics, plain CPython 3.12: see the hex 0.4.10
changelog. The engine-column route also selects rank processes where
available and accepts `--samehost-ranks threads` explicitly.

### Measured on four RTX PRO 6000 Blackwell cards (PCIe, no NVLink), 3 December 2026

Published woof hex 0.7.1 and gpuwm 3.0.9 with the 0.7.4 work as an overlay; `hrrrv5` unless named; the
default numerics of that release, not the fast ones, unless named; seconds per step are medians over the steady steps of each run's own receipts.

    woof hex regional --point 37.67,-84.11 --fine-dx-m 1000 --radius-km 250 --cycle 2026-12-03T06 --hours 1 \
        --devices 0,1 --physics-suite hrrrv5 --work-dir walk-r250

runs the whole chain on two cards (HRRR fetch, mesh, start, boundaries, forecast, maps) in 542 s; the door builds
the partition (138,269 and 138,257 local columns) and admits each card at 28.6 GB. A 1,326,671-cell 180 m `hrrrv5`
domain on two cards is refused before it starts: "its ranks need 147,611 MiB free ... The planner estimates 4 cards
of this size".

| Domain | One card | Two cards (one PCIe pair) |
|---|---|---|
| 1 km, 272,669 x 59 | 0.4994 s | 0.2736 s (1.83x); all 146 history fields identical to one card |
| 1 km, 599,987 x 59 | 1.1163 s | 0.5918 s (1.89x); 143 history and 163 diagnostic fields identical; fast numerics 0.4248 s |
| 250 m, 737,580 x 59 | not run (about twice a card's 60.5 GB share) | 0.7073 s per 1 s step; fast numerics 0.5326 s; the speed switches together 0.5407 s |
| 180 m, 529,552 x 59, 2 March 2012 from a 1 km parent, one hour | | 0.5244 s per 1 s step, 1.86x faster than real time, 46.7 GB per card |
| 180 m large-eddy, 1,326,671 x 59, `convection_permitting` with the PBL off | not run (about twice a card's 72 GB share) | `prognostic_1.5_order` 3.787 s, `3d_smagorinsky` 3.690 s per 1 s step, 72 GB per card |

Without `--devices` the regional and global doors take as many free cards as pay for themselves: a further card
where each keeps about 65,000 columns of 55 levels, more where only that holds the run (`woof.hex.card_choice`, whose
table has the measured splits it follows). On 0.7.6 a 558,999-cell 3 km `hrrrv5` region stepped a forecast hour in
182 s on one card, 95 s on two, 51 s on four and 32 s on eight; a 60 km `gfs_v17` globe went from 3.3 s to 1.7 s on
eight, a quarter of eight cards' worth, so it takes two. `--devices 0` keeps a run on one card.

Thread ranks (`--samehost-ranks threads`) ran the 1 km domain at 1.0333 s per step, slower than one card: use the
default rank processes. Windows and WSL2 have no rank processes, so there a run that fits one card stays on it; one
that does not fit runs over several as threads, and the run says so. Halo exchange on this host goes through shared host memory: rank 1 waits about 29 ms per
250 m step for rank 0 to reach the exchange, which is most of the split's cost. That host had no NCCL; from 0.8.0 the
`gpu-cu12` and `gpu-cu13` extras install it on Linux, so the default `--samehost-transport auto` moves halos card to
card wherever every pair of cards has peer access. Measured 21 December 2026 on two 96 GB PCIe cards with peer access,
a 60 km `gfs_v17` globe (163,842 cells) for 3 h: NCCL moved 4,644,064,600 and 4,657,111,480 bytes in 1,473 rounds
with no byte staged through host memory, every history field was bit-identical to the staged run, and the steady
steps took a median 0.40 s with either transport on that shared machine; the first step, which includes NCCL's start,
took 27.1 s against 19.1 s. Cards without peer access keep the shared host buffer, and the run says why. The large-eddy closure does not run
with `hrrrv5`, whose MYNN cloud fraction needs the MYNN boundary layer the closure turns off: it is refused by name.

## Rank restart

The forecast door forwards `--checkpoint-hours 3` and `--restart-from CHECKPOINT` to the single-card, same-host rank and one-card full-step LTS executors. A same-host checkpoint is written at a drained history boundary and includes every rank's local state, halos, saved diagnostics, physics restart state and pending dynamics tendencies. Resume with the original `--start-time` and final `--hours`, the same grid, init, static, backend and configuration. Its identity rejects a different constructor or physics selection before constructing ranks.

A checkpoint resumes on any count of cards. On the default global physics (`gfs_v17`) and the other engine-column suites it holds each card's own columns and names them (0.8.0), so a run stopped on two cards goes on on one, three or four: the checkpoint is put together and cut again before the cards are filled. A plain resume takes the count that wrote it, on cards nobody else uses; where the machine has fewer, it takes what a fresh run would. To choose, name the cards with `--samehost-devices` or `--devices`. A checkpoint written before 0.8.0 resumes on the count that wrote it, and asking for another is refused at once with the command that resumes it. Checkpoints of the MPAS physics suites hold the whole mesh. A resume may name another time step (`--dt`) on both routes, where the checkpoint's hour is a whole number of the new steps (0.8.0).

`--da-analysis` (or `--analysis BUNDLE` with `--restart-from`) runs on same-host ranks: a DA-cycling restart. The rank driver recouples the analysis on the whole mesh, exactly as the one-card restart does (`woof.hex.jedi_contract.recouple_da_cycling`), cuts it to every rank's local columns and edges, halos included, and starts each rank's dycore state and saved diagnostics from it; each rank's physics restart state, pending GF dynamics tendencies, stochastic pattern and GFS-format stream resume from its checkpoint entry, as the one-card restart resumes them from its checkpoint. The run prints `{"samehost_da_cycling": ...}` and its receipt's `restart.da_cycling` block is the recoupling receipt. On any count of cards the ground takes the analysis's skin, soil and snow where they differ from the forecast's own (0.8.0); the receipt's `ground` block names what was read and what goes on from the checkpoint. Example, on two cards from a rank checkpoint written by an earlier run of the same partition:

```bash
woof hex forecast --mesh x1.163842 --grid x1.163842.grid.nc --static x1.163842.static.nc \
  --init init.nc --physics-suite arwen_mpas_column --start-time 2026-12-08_00:00:00 --hours 6 \
  --samehost-devices 0,1 --restart-from out/checkpoint.2026-12-08_03.00.00.pkl \
  --da-analysis analysis.2026-12-08_03.00.00.nc --out out-da
```

`--jedi-background` is still refused on same-host ranks, in one line before the run takes a card: the background is the global cycling contract, and the ranks hold the physics fields and edge winds only on their own columns and do not assemble them. Write the background on one card. Multi-card full-step LTS also refuses cycling because class-to-rank checkpoint transfer does not persist backend accumulators or pending tendencies. One-card LTS supports cycling. These are remaining implementation gaps.

## Ranks on several hosts

`woof hex forecast ... --hosts hostA:0,hostB:0` runs one rank process per
listed card across machines (cards `a-b`, or joined with `+`), on either physics
route: the MPAS-physics route, and since 0.7.0 the engine-column route
(`tempo_edmf` and the WOOF-ArWen suites; its own section is below). The command runs on the first host, which holds rank 0 and writes
every output file. The door starts every other host with `ssh`
(`WOOF_HEX_MULTIHOST_SSH` replaces the ssh command, for example to start it
inside a card queue), so each host needs the same installation, inputs and
folders at the same paths, and the hosts must reach each other over the network.
Every host needs NCCL. The `gpu-cu12` and `gpu-cu13` extras install it on Linux since 0.8.0; an
environment set up without them takes it with:

```sh
pip install nvidia-nccl-cu12     # nvidia-nccl-cu13 on CUDA 13
```

`NCCL_SOCKET_IFNAME` names the network interface when a host has more than one.
A launcher that starts every host itself sets `WOOF_HEX_MULTIHOST_EXTERNAL=1` on
the first and `WOOF_HEX_MULTIHOST_HOST_INDEX=N` on each other one, with the same
`MASTER_ADDR` (the first host's address), `MASTER_PORT` and
`WOOF_HEX_MULTIHOST_TOKEN` on all. `local0:0,local1:0` runs two virtual hosts on
one machine; their halos still take NCCL's network path.

### The engine-column route across hosts (`tempo_edmf` and the WOOF-ArWen suites)

Since 0.7.0 `--hosts` also runs the engine-column (WOOF-physics) route, whose
process ranks used to share one host's memory. Each other host starts only its
own ranks. Each rank takes its whole request from rank 0 over TCP (its sliced
inputs and the forecast process's run-time registrations), and halos go over
NCCL. The other hosts write their logs beside the output, in `<out>.multihost/`.
NCCL comes with the GPU extras (0.8.0); an environment set up without them adds it on every host with:

```sh
pip install "recast-woof[multihost]"     # nvidia-nccl-cu12; [nccl-cu13] on CUDA 13
```

The door names a missing NCCL before it starts any other host. The
two-machine command of the 16-rank run measured below, run on host A, with the
settings its receipts record (the run's three limiter and pool words included):

```sh
export LD_LIBRARY_PATH=/opt/amazon/ofi-nccl/lib:/opt/amazon/efa/lib:$LD_LIBRARY_PATH FI_PROVIDER=efa  # AWS EFA
export WOOF_HEX_LIMITER_SPECIES_PER_PASS=1 WOOF_HEX_LIMITER_BATCH=1 GPUWM_HEX_POOL_RELEASE_MIN_BYTES=1
woof hex forecast --mesh hex-x1.2621442-native --grid <grid> --static <static> --init <init> \
  --orographic-statistics <oro> --start-time 2026-11-25_12:00:00 --hours 3 --dt 90 \
  --history-every-minutes 180 --out <out> --scratch <scratch> --no-products \
  --physics-suite=tempo_edmf --hosts hostA:0-7,hostB:0-7
```

**What must be the same on both machines:**
- the installation, at the same path;
- every input file named on the command line (init, grid, static, orography and the mesh rows), at the same path;
- the parent folders of `--out` and `--scratch`.

The `GPUWM_*`, `NCCL_*`, `FI_*` and `OMP_*` variables are passed to the other host.
Host B must accept ssh from host A without a password.

**Whether halos took the fast interconnect:** run with `NCCL_DEBUG=INFO`.
`NET/Libfabric/0/GDRDMA` (AWS EFA) or `NET/IB` (InfiniBand) means the fast path;
`NET/Socket` means TCP. The door also prints one warning line when no NCCL network
plugin is on `LD_LIBRARY_PATH`.

The one multi-host speed measured. Scope: 26 Nov 2026, a woof hex 0.7.0
candidate build (cae222c2e with gpuwm 3.0.8 candidate f4fa3f5996; the 16-rank run
on the same build with the engine-route multi-host change that 0.7.0 shipped),
not run again on any later release, 0.7.6 included. 15 km (x1.2621442, 2,621,442
cells), 127 levels with a 45 km lid, `tempo_edmf`, the 2026-11-25 12Z global
analysis, 3 h (120 steps of 90 s), fast numerics, the limiter one species a pass
(the words in the command above, in both runs). 16 ranks on two machines of 8
RTX PRO 6000 (96 GB) each over EFA (halos on `NET/Libfabric/0/GDRDMA`, no socket
fallback), against 8 ranks on one such machine. Each run was done once. The
16-rank run's kernel cache was cold and the 8-rank run's warm; only step 1 sees
that (68.8 s against 19.8 s), and step 1 is left out below.

| | 16 ranks, two machines | 8 ranks, one machine |
|---|---|---|
| seconds per step, median of steps 2-120 | 2.49 | 4.86 |
| seconds per step, mean of steps 2-120 | 2.89 | 5.44 |
| fullest card (5 s card monitor) | 71.2 GiB | 94.9 GiB |
| rank time waiting in stream syncs (median rank) | 7.9 % (5.3-10.6 % by rank) | - |

The 16 ranks ran 1.95 times as fast as the 8 by the median and 1.88 times by the
mean. The step times are the runs' own per-step lines in their forecast logs and
the memory their own card monitors; those files name the machines they ran on,
so they stay in the project's run records and are not shipped.

On the same card type, 2 ranks on two hosts (real or virtual) wrote the same
words as one card at 60 km (0 of 520,361,496 values different).

`--checkpoint-hours` seals rank shards on every host: rank 0's under `--out`,
each other host's under its own `--out/.multihost/host<N>/` when the door
started it (under its own `--out` when a launcher did). Resume with the same
`--hosts` and `--restart-from <out>/checkpoint.fNNN.pkl`; each host restores its
ranks from its own disk.

Measured on 0.6.2 (120 km globe, GFS 2026-11-19 12Z, 6 h with a 3 h seal, one
rank on an RTX 4090 host and one on an RTX 5070 Ti host on a home network): in
strict numerics the two hosts wrote the words of two ranks on one RTX PRO 6000
(0 of 706,509,363 history and diagnostics words different), and the resume from
each host's own seal those of the run that never stopped (0 of 302,789,727). In
fast numerics, the default, the door's ssh start and a launcher's start wrote
the same words and the resume was exact, but fast words depend on the card
family: on these two cards they differ from the RTX PRO 6000's from the first
boundary-layer call on. These 0.6.2 runs were not timed; the 15 km table above
is the only multi-host speed on record.
