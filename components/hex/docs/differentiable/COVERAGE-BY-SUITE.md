# What the adjoint differentiates, holds and refuses, by physics suite

> **In WOOF 1.2.0** recording a plan from a start of your own (`--init FILE`, `--init example`) is not supported: the derivative commands run on the example rows' own plans (`--row`).

One table for `woof hex tangent`, `adjoint-test`, `sensitivity` and `param-grad` in 0.7.0. It is read from the
door table the commands themselves run on (`woof/hex/data/ad-doors.v1.json`), and each command prints its own row's
line (`row_what`) into its receipt. [LIMITS.md](LIMITS.md) has each limit with the run it was measured on;
[GUIDE.md](GUIDE.md) says what the tangent and adjoint are.

Three words are used the same way in every row:

- **Differentiated:** the tangent-linear and the adjoint of that part run in the window.
- **Held:** the part runs in the forward replay, and its derivative is taken as zero or its coefficients are frozen at
  the recorded forecast. A held part is named in the receipt. A sensitivity through a held part reads zero.
- **Refused:** the command stops in one sentence before it takes a card or downloads anything.

Every row is of the **exact-mode** forecast (`--physics-mode exact`, the mode every plan is recorded in). A plain
`woof hex forecast` runs correct mode, which has no derivative rows: a gradient of it is refused for every suite.

| Physics suite or selection | Differentiated | Held | Refused |
|---|---|---|---|
| **`hrrrv5`, default rows** (`--suite hrrrv5`, the fast composition): the 120 km globe `hrrrv5-x1.40962` and rows made on a mesh of your own (`--mesh`) | The dynamical core and transport, TEMPO microphysics (aerosol numbers and graupel volume included), the MYNN surface layer v6.0.0, the RUC land model, the boundary layer's transport of the state | Radiation and cloud fraction (64 kernel kinds); the MYNN-EDMF turbulence closure, mass-flux plume and returned height; the mountain-drag closure (GSL drag); the transport limiter's coefficients; ice, rain, cloud-droplet and graupel number (no tangent at the window's end); two set-up kernels of the first step that read no model state | Correct mode; composite reflectivity as a measure; a card outside compute capability 12.0 |
| **`hrrrv5`, limited-area rows:** the 3 km storm box `hrrrv5-q3.96.38278.n40.60w91.30` and its 12 km cut `hrrrv5-q12.96.2890.n40.60w91.30` | As above, and: the boundary layer's turbulence closure, plume transport and boundary-layer height (the default, tape-free route), the relax zone; on the 3 km row also radiation, land and, on windows up to 30 minutes, the transport limiter | The boundary layer's mixing length and the plume's own speed, area and condensation (`--boundary-layer taped` holds the whole plume); the lateral-boundary driving data; the transport limiter on the 12 km row, and on the 3 km row on windows longer than 30 minutes; the boundary layer's seven species outputs on the 12 km row; on the 3 km row's default cloud route (`number`) the snow riming ratio where riming is slow, the riming fall-speed boost at its cap and snow and cloud-ice deposition within 200 s of the species' own mass; ice, rain, cloud-droplet and graupel number | As above |
| **`hrrrv5-exact`** (`--mesh --suite hrrrv5-exact`) | As the default rows, and: the MYNN-EDMF plume, the mountain-drag closure, TEMPO's tangent in double precision with a taped adjoint | Radiation; the transport limiter's coefficients; the two set-up kernels. On a global mesh read its gradients for windows up to about an hour: the mountain-drag closure's derivative grows without bound over high ground after that at 120 km | As above |
| **`hrrrv5-full`** (`--suite hrrrv5-full`; the 120 km row `hrrrv5-full-x1.40962`) | Every physics scheme of the suite: the boundary layer (moisture mixing live, the plume's speed on a ramp), the bounded RUC land derivative, radiation and cloud, and the transport limiter (its exact derivative) | The mountain-drag closure. `param-grad` runs the parameter-carrier bundle, which also holds the boundary layer's turbulence closure and plume | **The rows themselves in this release**: refused by name on every adjoint door before any card, because the release check's 8-direction dot test failed its drift bar on them (`CHANGELOG.md`); no kernel of the suite is refused |
| **`hrrrv5` recorded with a cumulus scheme** (`--cumulus`) | Everything the row differentiates without it | New Tiedtke: its 26 launch kinds run as identity in both sweeps, named in `window.json` | Grell-Freitas (`--cumulus cu_grell_freitas`): refused by name before any card is taken; no Grell-Freitas derivative is built into any image |
| **`hrrrv5` with `--hrrrv5-rules experimental`** (experimental, off by default; [HRRRV5-RULES.md](HRRRV5-RULES.md)) | By exact window rules: the forecast route's paired tendency add (`add_pair_inplace_f32`), the two-month ozone interpolation (`ozone_time_pair`) and MYNN's correct-mode moisture conversions (`mynn_pre_rp1`, `mynn_post_rp1`) | Six HAILCAST diagnostic kinds, by identity rules (they write diagnostics, not model state) | A plan sealed with the switch, in a command run without it; a runner without the rules, by name |
| **`tempo_edmf`, plan back end** (the default back end) | Nothing | Nothing | The suite: the table makes rows for `hrrrv5`, `hrrrv5-exact` and `hrrrv5-full` only |
| **`tempo_edmf`, `--ad-backend livetape`** (experimental, off by default; [livetape.md](livetape.md)) | The scale-aware TKE moist EDMF (SA-TKE-EDMF) column kernels alone, tangent-linear and adjoint, checked by `adjoint-test` on the arguments a real forecast passed | The rest of the model: this back end has no whole-step window | `tangent`, `sensitivity` and `param-grad` with this back end |
| **`gfs_v17`** (experimental, off by default; `--suite gfs_v17 --mesh MESH --init RUN`, the coupled step's window, not a row of this table; [docs/gfs-v17.md](../gfs-v17.md), "Derivatives") | The MPAS dynamics, transport and horizontal mixing, and the whole GFS v17 physics group by the engine's generated twins: the bookkeeping slots, the surface group, SA-TKE-EDMF, SAMF convection, the radiation group, Noah-MP, photochemistry, the drag suite, TEMPO and the step after it | Each twin holds the branch its trajectory took (triggers, phase changes, limiters); at window level nothing more: the receipts of the 120 km window list 45 of 45 pieces covered and no kernel without a derivative rule | The plan route's words, several cards, `--physics-mode correct`; an engine without the GFS v17 derivative package |
| **Every other suite:** `convection_permitting`, `mesoscale_reference`, `arwen_mpas_column`, `arwen_thompson_column`, `rrfs_v2_dev`, `rrfs_v2_tempo_candidate`, `held_suarez` | Nothing | Nothing | The suite, by name: no derivative rows are made for it |

In the source tree only, built into no image and reached by no command: the Grell-Freitas cumulus derivative
kernels (generator, entry specs and kernel-set rows) and build recipes for the MYNN-EDMF v6.1.1 and
surface-layer v6.1.0 sources (`tree/ad/phys/`; [HRRRV5-RULES.md](HRRRV5-RULES.md) says what reaches each rule).

What the checks cover: `adjoint-test` checks the row it is given (the whole-state dot test, the zero direction and
the Taylor directions), and its PASS covers the differentiated column of that row only. The limits measured on each
example row, and the directions that stay unresolved, are in [LIMITS.md](LIMITS.md).
