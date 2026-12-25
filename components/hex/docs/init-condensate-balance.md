# Condensate loading at initialization

`hex init` completes hydrostatic balance with cloud water, rain, ice, snow and
graupel by default under fast numerics, after the producer has populated those
fields, whatever model the first guess came from. Under strict numerics, the
proof mode where the init must be the producer's own (MPAS-A case 7, or NOAA's
RRFS fork), the default is no, so a GFS start there still matches NOAA's RRFS
init. Both the standard and RRFS producer routes, and the blend's inside init,
use `woof.hex.init_balance.complete_init`. An explicit `--condensate-balance yes`
or `no` overrides either default. The provenance receipt records the selection,
what chose it (`chosen_by`), changed column count, maximum pressure and density
changes, and completion time before hashing the final output.

What the producer itself does with the source's pressure and vapour between its levels is in
[repairs of the start](start-corrections.md).

Vapour is used as the producer wrote it, neither clipped nor written. The RRFS
producer can leave slightly negative `qv` (16 points down to -6.9e-6 kg/kg in a
GFS start for 2024-05-21 12Z); the balance takes it as the forecast will, and
refuses only vapour that breaks the moist equation of state. The completion
writes block by block, so a refusal removes the incomplete init and names why.

The hydrostatic stencil is MPAS's perturbation-pressure relation. Its weight
includes `qv + qc + qr + qi + qs + qg`, consistent with the forecast dynamics.
Number concentrations and graupel volume are not mass mixing ratios. The stock
MPAS case-7 initialization uses only vapour because it does not import these
hydrometeors; adding them later requires completing the pressure balance.

The completion holds the lowest level's pressure, theta, every water species and
the vertical grid fixed. The lowest pressure is the source's, and a source's
pressure is the weight of everything above it, its cloud and rain included, so
the condensate's weight is taken off going up, not added at the ground. It
integrates upward using the saved native `fzm`, `fzp` and `rdzu` coefficients,
solving each level's dry density from its theta and pressure by the cold-reader
equation of state; that reader makes the same pressure from the density and
theta. Base pressure used by the solve is reconstructed from `rho_base`,
`theta_base` and `zz`, as it is on a cold start. Saved `pressure_p` remains relative
to the saved `pressure_base`, keeping the public diagnostic sum consistent.

Columns with no condensate are not written. Pressure below an elevated cloud
must not change: it already carries the cloud; the pressure within and above it
falls by the condensate's weight, which a vapour-only column left out. It applies
to the start's boundary columns too. The boundary files are balanced the same way by
their own writers (`--condensate-load yes` of `rw_mpas_lbc`, `condensate_load` of the RRFS worker's case 9) whenever
the start beside them was: until 0.7.13 they weighed vapour alone, and the pressure above a storm on the edge was up to
2.2 hPa too high (HRRR 2024-05-21 13Z). It is a cold initialization operation, not an interior analysis
increment.

The arithmetic is double precision in bounded host NumPy blocks. No time-step
kernel or GPU route is changed. The separate experimental `init_gpu.physics`
path currently emits zero condensate, and the CPU `assemble_prognostic_state`
reference currently accepts only vapour. Their vapour-only arithmetic stays
unchanged. Direct use of an external `rw_mpas_init` executable bypasses the
`hex init` completion; this release's command is the supported entry point.

Releases up to 0.7.13 held the density and the top pressure instead and added the
condensate's weight from above, a second time. In an HRRR start (2024-05-21 12Z,
3 km, Iowa) that raised the surface pressure by 1.01 times the condensate's
weight, 25 Pa on average and up to 3.6 hPa under storms, and warmed storm columns
by up to 1.15 K. HRRR's own layers show the weight is in its pressure: in its
coordinate a layer's dry mass follows from the column's dry mass alone, and in
cloudy columns the published pressures do so to 0.2 Pa a layer with the
condensate's weight taken off and only to 2 Pa when it is left in.

Double precision column residuals vanish to round-off. A float32 init stores a
rounded density, so the cold reader recovers pressure with float32 storage error.
The fix does not guarantee a stationary three-dimensional state: horizontal
pressure gradients, boundary adjustment and evolving condensate remain. It does
not claim improved storm survival or forecast skill. CPU tests exercise the
completion and both command routes. Two-hour hrrrv5 forecasts from HRRR starts
on a 3 km storm box (2022-03-05 and 2024-05-21), run with the completion of
releases up to 0.7.13, scored level with the unbalanced start against radar and
surface reports; the present completion has not been scored that way.

Authority: public MPAS-Model v8.4.2, commit
`f34984b2c89353cf31c235b08d3b4acd96b37bb3`, BSD-3-Clause (the notice is in
`licenses/LICENSE-MPAS-BSD-3-Clause.txt`). The hydrostatic stencil is in
`src/core_init_atmosphere/mpas_init_atm_cases.F`, lines 5316–5319. Total moist
mass, its vertical force and pressure-gradient stencil are in
`src/core_atmosphere/dynamics/mpas_atm_time_integration.F`, lines 3238–3256,
6467 and 6784–6786. The loaded completion is an extension, not the
unmodified MPAS case-7 initializer.
