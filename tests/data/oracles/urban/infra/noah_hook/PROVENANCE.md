# WRF v4.7.1 surface-model urban hand-over oracle

WRF commit f52c197ed39d12e087d02c50f412d90d418f6186, tag v4.7.1.
Compiler: GNU Fortran (Ubuntu 15.2.0-16ubuntu1) 15.2.0.
Host: x86-64, CPU only. No GPU work was run.

Build command, from <scratch>/urban-hook:

```sh
bash tools/urban_wrf471_oracle/build.sh <scratch>/urban-wrf471/WRF <scratch>/urban-hook/build > build.log 2>&1
```

WRF sources were read only and passed build.sh's SHA-256 gate. Compilation
used -O0 -cpp -ffree-form -ffree-line-length-none -fallow-argument-mismatch
and WRF's wrfmodel/EM_CORE/RWORDSIZE/IWORDSIZE/DWORDSIZE/LWORDSIZE defines.
The scalar-libm guard passed for every checked WRF object; the positive
control contained vector exp symbols. Full receipts are in
tools/urban_wrf471_oracle/evidence/noah_hook/.

Compiled WRF sources (the following full pin inventory also lists uncompiled
audit sources): share/module_model_constants.F, frame/module_wrf_error.F,
phys/module_sf_urban.F, phys/module_bep_bem_helper.F, phys/module_sf_bep.F,
phys/module_sf_bem.F, phys/module_sf_bep_bem.F, phys/module_sf_noahlsm.F,
phys/module_sf_noahlsm_glacial_only.F, phys/module_sf_noahdrv.F,
phys/module_bl_myjurb.F. CAL_MON_DAY is extracted from
phys/module_ra_gfdleta.F into module_ra_gfdleta_cal_mon_day.F; the generated
wrapper SHA-256 is
4a58744a21ce9b4ffa1a4c85f68f5b66de41ea817ad3808ef319da141d3951f6.
Harness sources: stub_wrf.F90, oracle_io.F90, run_noah_hook.F90, and the
libmvec positive control. Every compiled source hash is included below.

The driver uses WRF urban_param_init and urban_var_init, then public lsm.
WRF's configuration class count (module_check_a_mundo.F:458-462) is set
before initialization. One fresh child process runs each case, avoiding
saved BEP state and allocated parameter tables carrying between options.
The off_reference call has the same option-1 initialized arrays as
slucm_frc0, but calls lsm with option 0. The direct fraction override occurs
after urban_var_init. Each case contains all supplied array inputs and
outputs plus scalar settings. Array suffixes _in and _out indicate time
relative to the lsm call. Dimensions are WRF (i,k,j) or (i,j), float32 and
int32, little endian. The 21 atmospheric levels include 20 active levels
and the top interface. Soil/roof/wall/road each have four layers.

Cases: off_reference, slucm_frc0, slucm_lcz_frc0, slucm_frc,
slucm_frc0_monalb, slucm_frc_monalb, bep_frc, bep_frc_monalb.
Each row has 16 independent columns. The LCZ case covers every LCZ entry
from VEGPARM.TBL, ISURBAN, and ordinary grassland. Rows cover daytime and
nighttime, wet and dry, snow-free and snow-covered, positive and negative
skin/air temperature differences, soil categories 3/4/8, opt_thcnd=2, and
both usemonalb choices. Fractional cases include an urban fraction 0.995.
No urban expected values are computed by the driver.

In bep_frc and bep_frc_monalb, _out surface fields TSK/HFX/QFX/LH/GRDFLX/
ALBEDO/EMISS/UST are BEP-blended outputs. They are preserved for the BEP
lane and excluded from the surface-model kernel parity comparison for
fractional cases. In SLUCM fractional cases the surface blend is likewise
excluded. Soil and the listed unblended diagnostics are compared everywhere.
With FRC=0, the surface outputs are the rural words and are compared too.
UST is a pass-through input to the kernel, not a computed kernel output.
TSK_RURAL_BEP after option-2 lsm is WRF's rural T1, compared directly.

Exact post-SFLX Q1 is a local variable with no public lsm output. No WRF
source was instrumented and no QSFC round trip is presented as an exact
Q1 reference. rural_q1 is allocated in the GPU test but not asserted.
The GPU measurement and architecture baseline remain pending an authorized
GPU run. The test fails with its measured table until that table is pinned.

FIXTURES.sha256 records every manifest and binary. A second independent
execution of the final executable produced a zero-byte recursive diff.

Full source/table/harness SHA-256 receipt:

```text
79403e10104e23fc2a44eb7cf9c0a33c10fabed3b963c9ccb0ea0bfd29072b6d  phys/module_bep_bem_helper.F
68285f1457fe62e37ad1d76680d3c69e4a48a6baca93348f6f8a15c5fb40d871  phys/module_bl_boulac.F
ee6acc5e65b57a74a5f620d872000f46c321ddc9331d6773d88053f9144bc1cb  phys/module_bl_myjpbl.F
669ef6a3f2d9e93c63fb604d388d66b3d2013203ca9281034c2ab3688c63aabd  phys/module_bl_myjurb.F
46ad9d21ecc88461ec3fc06086f9cb25fdccf9fc0f9b8f122a0cc2ff7c92a662  phys/module_bl_ysu.F
c66b3ef802da58e2a453b62fc00a04542c66ea93d752aa49bbd981fe00d40784  share/module_check_a_mundo.F
8c666fe88c46b04e297fe7b7289f55ec74fa133287b234a02f10e05cbbd11841  dyn_em/module_first_rk_step_part1.F
5b80377fecdc18a5f0ad38d3b6c15cfc86ad5d76701adbbbb08a08698d0f7062  share/module_model_constants.F
42ff53571ba1fb926fa6063108806d9a2f8ff5fdd1fa2ecfc1fdde60f2bf65fb  phys/module_pbl_driver.F
f48cf9793f782a72c3969e986eef24746252f030cd33cfba71cc82b81d128d90  phys/module_physics_init.F
779875651512709c47d50ef6c1e1216ad94726f1996c5e45a0db8eb800733ffa  phys/module_radiation_driver.F
7bc761ee592feadbaeb974b4271b956044eb02c5a4f3bf0e77af4fbabf0de8eb  phys/module_sf_bem.F
c51ddd86871f81d5f132e63ddab2240e23886891356a7964debd4eafda9e500f  phys/module_sf_bep.F
42fe129dde0ccba24b84a64c1393e582204a7ced938568527beeb0c4f2a20b36  phys/module_sf_bep_bem.F
bde4ecc9a63c9a57c1ca40408eec1703881749fefd8698a7a1a9260cfaba06b1  phys/module_sf_noahdrv.F
034bf1d5f48b0b734702f200e3bcefe67db441b170cdcec8592992eb7d358e8c  phys/module_sf_noahlsm.F
f43c6482c17c5dff132921c0909ed5d706d5c7b0921902744eea17ef82a1d99f  phys/module_sf_noahlsm_glacial_only.F
29f16622740d7388a17ff9ba6c2f4640487e44f3f26b8c4bdd47aad42e0a4572  phys/noahmp/drivers/wrf/module_sf_noahmpdrv.F
c12f2ce27323e315142fadc311477befe18250e8988de11c7e3e41e1e28cdd1b  phys/module_sf_sfcdiags.F
623868c74c4b9d579e9c3811e9c334d731394c2afbfea7d693221626fbf0b0ea  phys/module_sf_urban.F
a653965f9ffd1db5e4c42aa79e41b4d111755b6fca0f1a3b91f3a93455813ffd  phys/module_surface_driver.F
2ed7dc6e90e0fe442ffee84512b4998d31c8ec3400d3a7ab6078404065f784a6  frame/module_wrf_error.F
b2c9f11f92f967b053948b42a7c5dbaf1b7f72ddb9d35948e96c32a5d91092d2  phys/physics_mmm/bl_ysu.F90
9c02832a0e4a2ecaf47fcee485539aad95cd732c379c5c258161a88eb3d25ea2  run/GENPARM.TBL
7f661318ff5f06aed6b4b5508e4d077dc794cff03d5fb4447fe59c88d0ed2ece  run/LANDUSE.TBL
1e2275a32d8cd3b48ca693d22c0816df0013f83b6594ac632716361db337d58f  run/SOILPARM.TBL
5811226b3db503ae02d8b35cb5cb10e0e90804e451f0f4a5b76a274ee64773d0  run/URBPARM.TBL
ab08e3f79d2f5d9d329aa2c953de4e7d94a71741baa0a50f1ecc145c6f81d9ab  run/URBPARM_LCZ.TBL
ed5478afbe49af51492256c1eb6cf88b3948590308525b32df1ddec28687b40e  run/VEGPARM.TBL
b30611d35ad1922bc741e86d21e1a897234c1a9c9e2af28076e021f565dfbec6  LICENSE.txt
6f3ee02175b76487c5c6c046ff2fb4c5d41980b86c0f06eb2e09e34dacc9623a  Registry/Registry.EM_COMMON
b6b2e9e006eff0b61f637a30e31a70f21b3c2bd8275182acb3c49aaf3fac0b4a  phys/module_ra_gfdleta.F
a974b85c6c3cb9371660acc95c576a65a2c9132587e21bf09c9ba97424fb32ea  tools/urban_wrf471_oracle/libmvec_positive_control.F90
1653e767df483cf937d11afb8f2e7ee785d5d833ae9469a40901919ed4938de7  tools/urban_wrf471_oracle/oracle_io.F90
487cb760e9dece6d7b5a417b26d5d541be1fe6137ae382d20e77f517131cae1a  tools/urban_wrf471_oracle/run_noah_hook.F90
f31f5b26def1a17163ce20f770db749b80ef2f45102d3eefb2dfcc6280623c53  tools/urban_wrf471_oracle/stub_wrf.F90
1ed642b5fc27a16d60309cda45845eaa6c343df5d316b46b668bc65e497022cd  tools/urban_wrf471_oracle/build.sh
```
