# What was measured, and what a run past it does

Until 0.7.4 many doors refused a run because it fell outside a list of what had been run: an architecture, a mesh
size, a source set, a window length. A list of what was run is evidence, not a breakage, so in 0.7.4 a run past it
goes ahead with one line naming the list, and the lists live here and in the tables they always lived in. A refusal
that remains names the failure it prevents.

## Lists that are now documentation

| What | Where the list is | What a run outside it does |
| --- | --- | --- |
| Compiled reverse architectures (sm_120) and mesh sizes (to 60 km) | `woof.hex.ad.compiled.door.ARCHS_CHECKED`, `SIZES_CHECKED` | Runs with one line; memory priced on the card; `adjoint-test --reverse compiled` is its proof |
| Derivative rows measured on sm_90 cards, their windows and doors | `data/ad-doors.v1.json` (rows) | Runs with one line "not among the windows measured on sm_90"; a window a gradient door was measured failing on (the pack's `steps_why`) is still refused for that door, and adjoint-test runs it |
| Derivative images built for one compute capability | the row's image table | Any card whose CUDA can load the image runs it (binary compatibility); a rebuilt image's digest is recorded |
| Window classes per suite | `data/ad-doors.v1.json` | A mesh above the largest class takes it, with one line |
| Gradient-mesh shown targets | `data/ad-doors.v1.json` `gradient_meshes` | Off-target runs with one line; `param-grad` on a companion runs there, labelled as the companion's number |
| Co-tenancy table (members per card) | `woof.hex.device_admission` | Past the table the priced memory decides, with one line |
| MPAS device admission measured rows | `woof.hex.mpasphys.memory_admission` | A price from no measured row is a line, not a refusal |
| Radiation helper source sets (WOOF-ArWen route) | `woof.hex.cuda_arwen_helper_scope_v2` | An unknown set runs the published radiation path (`unmeasured-published-path`), with one line |
| HAILCAST kernels compared with WRF | `woof.hex.hailcast` | Other kernels run as the generation their launcher takes, with one line |
| YSU shared-header digests | `woof.hex.mpasphys.ysu_v842` | Recorded, one line |
| Mesh registry rows | `woof.hex.drivers.mpas_mesh_binding` | An unregistered mesh is read from its files; rebuilt files record their digests |
| Mesh-planning card prices | `woof.hex.mesh_point` | A100, L40S, H200 and MI300X are derived prices, with one line |
| Dual-edge geometry | `woof.hex.dual_edge_admission` | Between 1e-3 and 0.02 runs with one line; the measured runaway was at 1.7e-4 |
| Advective Courant | `woof.hex.timestep_admission` | An estimate (an assumed 125 m/s wind), printed; the acoustic bound still refuses |
| WSM6-family snow ratio | `woof.hex.cuda_physics_v841` | Default numerics: a loose bound (1.001); strict numerics keeps the proved rounding envelope |
| Radiation intervals a timestep divides | `woof.hex.dt_admission.cadence_steps` | Runs at MAX(NINT(interval/dt), 1) steps with one line; surface/PBL and cumulus stay exact |
| Dynamics split count (three, MPAS-A's default) | `woof.hex.cuda_driver` | Any positive count runs, with one line |

## Refusals kept, with the failure they prevent

- `tangent` and `param-grad` split across cards: the rank path gathers only sensitivity's outputs; the other doors'
  outputs would be one rank's share.
- The sm_120 pin of the FTZ, dual-run and x1 proof harnesses (it refuses only parts newer than sm_120): their bytes
  are held by recorded evidence pins, and editing them would void that evidence.
- The moving-region height remap: an excess of a map's totals over the 128 eps roundoff bounds is a line up to 2^15
  times them; beyond that the map is corrupted (the tests feed a 25% area excess) and it still refuses. A column whose
  cumulative mass turns back with height is refused above what binary64 rounding of its own donors can do, on the card
  and on the processor alike (`moving_vertical.reversal_allowance`; 1.4e-14 to 3.6e-14 of the column's mass at a move of
  a 12 km region in a 60 km globe, where the largest reversal made was 4e-16).
- The acoustic Courant bound, dvEdge/dcEdge below 1e-3, a mesh file that cannot be read as netCDF, TC diagnostics
  on a restart, a TC member with no low at all, outlines of 90 degrees or more, non-zero `2d_fixed` coefficients (the
  dycore has no fixed-coefficient branch), and the RRFS init-pin check under strict numerics.
