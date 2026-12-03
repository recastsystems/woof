# Real columns at a sea-ice melt crossing

Used by `tests/test_seaice_class_crossing.py`.

- Forecast: GFS start 2026-11-29 00Z, one 3 km domain of 300 x 240 x 49 on a polar stereographic grid centred at
  68N 166W (Bering Strait and the Chukchi Sea ice edge), `gpuwm domain ... --physics-choices
  '{"land_surface": "noah-mp"}'`, prepared and run through `gpuwm go` at gpuwm e429e31944 (before the fix).
- The pack was made to melt within the first hour by two sea-ice options: `seaice_initial_thickness = 0.02` and
  `seaice_ocean_heat_flux = 2000.0`. Everything else is the domain's default.
- `melt_crossing_columns.ice.npz`: the 10 columns the ice step took across XICE 0.5 at its first crossing (ice step
  132), with XLAND 1 and IVGTYP 15 (ISICE) before it. `before_*` is the state the ice step found, `before__air` and
  `before__qair` its air temperature and humidity, `after_*` what it left. Scalars: threshold, ISICE, ISWATER, the
  surface step and the sea-ice options.
- `glacier_gate_columns.npz`: the 2 columns, of the 11,716 glacier columns of the same run's NOAHMP_GLACIER call 263,
  that fail the water-balance gate alone (code 4; the other 11,714 pass). Both are melted sea-ice columns with two
  glacier snow layers (SNEQVOXY 20.5 and 17.8 kg m-2) and SNOW 0: the ice model writes SNOW over the column every
  step. `f_*` field planes, `a_*` the two lowest atmosphere planes, the solar zenith cosine, ZSOIL, the step and the
  glacier options. That run (recorded again with the gate raised at once) stopped there with
  `NOAHMP_GLACIER native balance gate code 4`.
