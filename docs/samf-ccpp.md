# GFS v17 convection: SAMF deep and shallow (ccpp-physics), experimental, opt-in

`woof.core.samf_ccpp.SamfGfsV17` runs the convection part of the GFS v17 physics group on the GPU, in the order of
`suite_FV3_GFS_v17_p8_ugwpv1_tempo.xml`: `samfdeepcnv` -> `GFS_DCNV_generic_post` -> `samfshalcnv` ->
`GFS_SCNV_generic_post` (then `cnvc90`). Source: ufs-community/ccpp-physics 8b1a00854f (Apache-2.0; notice
`licenses/NOTICE-CCPP-SAMF.txt`). Nothing reaches it unless a suite selects it (`gfs_v17`).

This is not the scheme `tempo_edmf` runs. `tempo_edmf`'s `cu_gfs_sas` is WRF v4.6.1 `module_cu_sas.F` (SASCNVN, the
2015-era GFS SAS that WRF carries) with NSCV shallow; it is unchanged.

## How the CUDA is made

`tools/samf_translate.py` reads the Fortran and writes one CUDA device function per subroutine, statement for
statement, typed as gfortran types it under the UFS build (`-O2 -fdefault-real-8 -fdefault-double-8`; every default
REAL binary64; `conv_wp = kind_phys`). One thread runs one column with the scheme's own `im = 1`; arrays whose first
dimension is `im` are addressed by the thread's column (state arrays column-fastest, scratch in one retained workspace
tiled over columns). `x**2`, `x**3` expand as gfortran's powi; `x**y` is `pow`; MAX/MIN keep gfortran's NaN order.
`tools/samf_regen.py` regenerates all four kernels (binary64 and NOAA's own `SAMFCNV_32BIT` binary32 build) and
`--check` proves the committed files are its output.

## Every switch, as GFS v17 sets it

`imfdeepcnv = imfshalcnv = 2`, `trans_trac = cnvcld = .true.`, `hwrf_samfdeep = hwrf_samfshal = .false.`,
`progomega = .false.` and the GFS_typedefs defaults (no v17 namelist sets them): deep `clam 0.1, c0s 0.002,
c1 0.002, betal 0.05, betas 0.05, evef 0.09, pgcon 0.55, asolfac 0.958 (aerosol-aware rain conversion over land,
Lim 2011), cat_adj_deep 1`; shallow `clam 0.3, c0s 0.002, c1 5e-4, pgcon 0.55, asolfac 0.958, cat_adj_shal 1`;
`cscale 1`; prognostic closure `betascu 8, betamcu 1, betadcu 2, lbb1 4, lbb2 0.8, lbb3 1, dt_decay 3600`;
`nthresh 18`. Two switches differ between GFS v17 configurations and are settings here:

| switch | global-workflow GFS v17 | UFS's MPAS GFS test (ufs-weather-model f268a330) | here |
|---|---|---|---|
| `progsigma` (prognostic updraft area, needs the advected `sigmab` tracer) | `.true.` | `.false.` | both, word for word |
| `do_ca` with `ca_trigger` (cellular automata) | `.true.` (`ca_sgs`, `nthresh 18`) | `.false.` | the scheme's CA branches are ported; the CA field is an input (the generator is NOAA stochastic_physics, LGPL: not read) |

Convective tracer transport: the tracer array is GFS_suite_interstitial_3's `clw` (ice, water, then every tracer
`otsptflag` keeps: for the TEMPO table `sgs_tke` and `o3mr`), `ntk = 3`, `nsamftrac = 2`, `nn = ntrac - 1`.
Convective cloud for radiation: `cnvw` goes to `cnvw_phy_f3d` (npdf3d 0, ncnvcld3d 1); `cnvc90` is ported.
Convective gustiness: GFS v17 has none to port; `cnvwind` in `GFS_surface_generic_pre` is read and zeroed but no
scheme of the v17 suites writes it.

A faithful quirk: `GFS_DCNV_generic_post` refills `clw(:,:,1:2)` from the updated state for Thompson only, not TEMPO
(88), so under TEMPO the shallow scheme sees the pre-deep ice and liquid in its tracer array. Kept as GFS runs it.

`progomega` is refused by name: `progomega_calc` sub-steps on the minimum CFL time over every column of the call, so
its result depends on the batch. GFS v17 runs it off.

## Numerics mode

The module follows the engine's NVRTC boundary (`woof.numerics`): `numerics=None` takes the process mode, and a
`strict` request in a process that compiles fast (`GPUWM_NUMERICS` not `strict`) is refused, because the boundary
would rewrite `--fmad=false` and the result would not be word for word.

## Speed

No timing is stated for this release: the chain has not been timed on a card reserved for it with this code.

## Proof (column)

Reference: the Fortran itself (`tools/samf_ccpp_reference` in the source checkout of the installed woof version, not in the wheel or
sdist: `build.sh`, the driver `samf_ref.F90` calling
`samfdeepcnv_run`, `GFS_DCNV_generic_post_run`, `samfshalcnv_run`, `GFS_SCNV_generic_post_run` with GFS v17's
arguments), on 2,048 real columns of the 60 km case (x1.163842, L55, 03Z frame of the GFS 2024-05-21 00Z run), 341
each of land, open sea, sea ice, tropical deep convection, polar night and terrain above 2,000 m. The whole
chain with progsigma off was read again with gpuwm 3.0.8 on a 24 GB card of compute capability 8.9 (strict
numerics: 0 differing words); the other rows were read on the port before the 3.0.8 fold, whose binary64 kernels
3.0.8 carries unchanged.

| run | columns convecting | differing binary64 words |
|---|---|---|
| samfdeepcnv alone, progsigma off | 204 | 0 in all 18 outputs |
| samfdeepcnv, progsigma on, first step / later step | 104 / 205 | 0 / 0 |
| samfshalcnv alone, progsigma off / on first / on later | 154 / 149 / 149 | 0 / 0 / 0 |
| whole chain (deep, post, shallow, post), progsigma off / on later | 204 deep + 141 shallow / 205 + 136 | 0 / 0 |
| fpvs on 100,001 temperatures 170-340 K | | 0 |

Fast binary64 (FMA, CUDA libm): worst difference 3e-12 of the field's largest value. Binary32 (NOAA's own
SAMFCNV_32BIT build transcribed): against that Fortran build, deep 1.7e-4 and shallow 1.5e-5 of the field's largest
value, every trigger decision the same; NOAA's own binary32 build differs from its binary64 build by 1.8e-3 (deep)
and 7.4e-4 (shallow) on the same columns. With progsigma on at the first step binary32 changes triggers (55 columns in
NOAA's build): use binary64 for cold starts with progsigma.
