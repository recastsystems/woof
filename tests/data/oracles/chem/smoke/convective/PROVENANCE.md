# Convective transport oracle

WRF v4.7.1 `grelldrvct` (chem/module_ctrans_grell.F, sha256 31041f787843dd87467f3220b8170808ddf8c9a872470e6a1bf2cb0777af0323)
with the Grell-Devenyi column routines it calls (phys/module_cu_gd.F, sha256
14948e3b6e82ba2d1529c2b31ff89c2e40e1596018d01898123bc2baa8eb81df), copied byte for byte and compiled at -O0
with GNU Fortran (Ubuntu 15.2.0-16ubuntu1) 15.2.0. Built and run by
`tools/chem_wrf471_oracle/build_convective.sh WRF_SOURCE_ROOT BUILD_DIR`; the 24 soundings are
`convective_run.F90`'s own. `after_scav0` and `after_scav1` are the species after one 60 s step with
`conv_tr_wetscav` 0 and 1. so2 is left an undissolved gas: the source partitions it with an air
density it sets only under its aqueous-chemistry mechanisms.
