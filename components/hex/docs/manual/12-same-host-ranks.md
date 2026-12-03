# Same-host resident partitions

`forecast` accepts `--samehost-devices 0,1`, `--samehost-layouts mesh.part2.K3.npz`
and `--samehost-part mesh.graph.info.part.2`. Each listed ordinal owns one
resident partition. Repeating an ordinal, such as `0,0`, checks concurrent
ranks on one card. The ordinary single-card command is unchanged.

The partition builder supports closed and regional meshes. Regional layouts
retain missing-cell sentinels and each rank's native garbage element. The LBC
pool gathers the rank's real global rows before the existing CUDA derivation.
Every rank also carries the canonical garbage sounding donor and its K=3
neighborhood, so the derived garbage columns use the one-card donor.

The executor uses the existing dycore round sites, one compute stream per rank,
device byte packets, peer copies when available and pinned host staging
otherwise. `--samehost-transport staged` selects the staged route explicitly.
Each round enqueues producer and consumer CUDA fences. Compute streams wait
for all consumers before packet or pinned-buffer reuse. A completion worker
retains field owners until its blocking CUDA event finishes; exchanges do not
poll events on the host. A failed rank stops the group. A shared clock advances
only after every rank completes the step.

Memory admission sums local resident-rank predictions on each card. This is a
derived use of the existing footprint row, pending measured multi-card peaks.
The card margin is charged once after the sum. Preflight verifies layout
ownership, file hashes, device assignments and admission, then runs the ordinary
host preflight. It does not construct rank stacks or establish identity.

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

`--samehost-reference boundary-fingerprints.jsonl` compares reconstructed owned
regions with a single-card reference at each recorded boundary. With a
reference the default interval is one step. Without a reference the default is
zero: initial and final boundaries only, because hashing the whole committed
state after every step costs several seconds per step on a large mesh.
`--samehost-fingerprint-every N` sets the interval explicitly in either case. History uses the existing diagnostic preparation and writer;
the receipt records every published field hash, backend boundary hashes and
final dynamics-forcing hashes. The three named, unconsumed staggered-u batch
carriers are retained as per-rank artifacts instead of silently discarded.

Qualification is incomplete. Full-physics history identity, the regional
contract decks and distinct-card peer/staged scaling must pass before this
path can be treated as a forecast-speed result. Ordinary GIL Python can run
the threads, but host launch work may serialize. Measure a compatible
free-threaded interpreter separately on a multi-card box.

## MPAS-physics route: one process per card

On the MPAS-physics route (the hex default), `--samehost-devices` runs one
process per card by default on Linux: rank 0 stays in the forecast process and
ranks 1..N-1 are child processes that hex starts itself (no MPI, no mpi4py, no
second Python). Each rank has its own interpreter and sees only its own card,
so its host launch work runs on its own core on any CPython, with or without
the GIL. Halo packets cross between processes through shared host memory
registered for DMA in both, ordered on the cards by flags in that memory; no
host thread waits for a card. The rounds, packets, byte kernels and gather
order are the thread executor's, so the output words do not depend on the
executor.

`--samehost-ranks threads` (or `WOOF_HEX_SAMEHOST_RANKS=threads`) keeps every
rank a thread of the forecast process. On a Python with the GIL that executor
prints a warning, and its receipt records `rank_host_parallelism:
"serialised (GIL)"`. `samehost-rank-launch.json` records the executor, each
rank process's PID, interpreter and CPU seconds.

Measured on 8x RTX 5090 (no peer access), r700 zoom globe (286,530 cells),
convection_permitting, fast numerics, plain CPython 3.12: see the hex 0.4.10
changelog. The WOOF-physics route still runs rank threads.

## Rank restart

The forecast door forwards `--checkpoint-hours 3` and `--restart-from CHECKPOINT` to the single-card, same-host rank and one-card full-step LTS executors. A same-host checkpoint is written at a drained history boundary and includes every rank's local state, halos, saved diagnostics, physics restart state and pending dynamics tendencies. Resume with the original `--start-time` and final `--hours`, the same grid, init, static, partition, backend and configuration. Its identity rejects a different constructor or physics selection before constructing ranks.

`--jedi-background` and `--da-analysis` reach the executor too. The same-host rank path still refuses them: it does not assemble rank-local physics fields and edge winds into the global JEDI contract or scatter a recoupled analysis to rank halos. Multi-card full-step LTS also refuses cycling because class-to-rank checkpoint transfer does not persist backend accumulators or pending tendencies. One-card LTS supports cycling. These are remaining implementation gaps.

## Ranks on several hosts

`woof hex forecast ... --hosts hostA:0,hostB:0` runs one rank process per
listed card across machines (cards `a-b`, or joined with `+`), on either physics
route: the MPAS-physics route, and since 0.7.0 the engine-column route
(`tempo_edmf` and the WOOF-ArWen suites; its own section is below). The command runs on the first host, which holds rank 0 and writes
every output file. The door starts every other host with `ssh`
(`WOOF_HEX_MULTIHOST_SSH` replaces the ssh command, for example to start it
inside a card queue), so each host needs the same installation, inputs and
folders at the same paths, and the hosts must reach each other over the network.
Every host needs NCCL, which the gpu extras do not install:

```sh
pip install nvidia-nccl-cu12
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
Install NCCL on every host with the extra:

```sh
pip install "recast-woof[multihost]"     # nvidia-nccl-cu12; [nccl-cu13] on CUDA 13
```

The door names a missing NCCL before it starts any other host. The exact
two-machine command of the 16-card proof, run on host A:

```sh
export LD_LIBRARY_PATH=/opt/amazon/ofi-nccl/lib:/opt/amazon/efa/lib:$LD_LIBRARY_PATH FI_PROVIDER=efa  # AWS EFA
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

Measured on 26 Nov 2026: 15 km (x1.2621442), 127 levels, `tempo_edmf`, 3 h, fast
numerics, two machines of 8 RTX PRO 6000 (96 GB) each over EFA, compared with 8
ranks on one such machine. Each run was done once; the receipts are kept.

| | 16 ranks, two machines | 8 ranks, one machine |
|---|---|---|
| seconds per step (median of steps 2-120) | 2.49 | 4.9 |
| fullest card | 71.2 GiB | 94.9 GiB |
| rank time waiting in stream syncs | 7.9 % | - |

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
boundary-layer call on. No speed is claimed for several hosts.
