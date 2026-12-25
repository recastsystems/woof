# Experimental physics options: 3-D turbulence terms, slanted cloud shadows, wet-ice reflectivity

Three opt-in options, each one key, each off by default. With a key at 0 the
run's output is the same byte for byte as a run of a release without it.

| Key | What it changes | Needs | Cost (measured, below) |
|---|---|---|---|
| `pbl3d_opt = 1` | horizontal terms in MYNN's turbulence budget; stability functions over stable land that follow the turbulence's anisotropy | `bl_pbl_physics = 5`, `sf_sfclay_physics = 5`, `km_opt = 4` | up to 0.7 ms a step |
| `cloud_shadow_3d = 1` | the surface direct beam follows the slanted path to the sun, and clouds light the ground beside them | `ra_sw_physics = 4` (RRTMG or RTE+RRTMGP) | 1.2 ms a radiation call |
| `p3_wet_ice_refl = 1` | P3's reflectivity counts the liquid on melting and wet-growing ice; the forecast itself is unchanged | `mp_physics` 50, 51 or 53 | 0.05 ms a reflectivity call |

"Experimental" here means: the equations and the code are tested, the options
have run on the two real cases below, and no score against observations says
a forecast is better with them.

## Turning one on

In the configuration file, under `[shared]`:

```toml
[shared]
cloud_shadow_3d = 1
pbl3d_opt = 1
```

`pbl3d_opt` and `cloud_shadow_3d` may instead stand in one `[[domain]]`, to run
them on a storm-scale nest and leave its parent alone. Then run the file as
any other: `woof go my-domain.toml`. The log names each option that is on. None
of the three changes the prepared start or boundaries.

A run streamed in tiles (`[tiles]`) refuses `pbl3d_opt` and `cloud_shadow_3d`
by name: both read neighbouring columns a tile does not hold. A run split across
cards (`[devices]`) refuses `cloud_shadow_3d`, whose ray to a low sun crosses
more columns than a slab's halo, and runs `pbl3d_opt`: its terms reach one column
either way and QKE crosses the seam every step, so a split run gives the
resident run's numbers (Norway, 3 km, 300 x 240, 30 min: every field of the
history equal). `p3_wet_ice_refl` reads one cell at a time and runs in both.
Packed ensembles run members with any of the three on the ordinary member
driver.

## `cloud_shadow_3d`: where the shadow falls

A column radiation scheme puts a cloud's shadow straight under the cloud. With
the sun 45 degrees up, an anvil at 12 km shades ground 12 km away: four cells at
3 km. A storm's anvil then cools ground that should still be in the sun, and
leaves in the sun the ground it really shades.

After each radiation call the option takes the scheme's own surface direct and
diffuse fluxes and moves them:

- the direct beam is attenuated by the cloud on the path from the cell to the
  sun, through the neighbouring columns, over the real ground (a hill is not
  shaded by fog in the next valley), on a spherical Earth so a low sun needs no
  cut-off;
- the diffuse light a cloud scatters down is spread over the disc of ground it
  reaches, so a clear gap beside a cloud is lit by the cloud's side. Ground in
  the sun beside a bright cloud edge then receives more than a clear sky gives,
  as it does in nature (the numbers are below).

It changes SWDOWN, SWDDIR, SWDDIF, SWDDNI, GSW, SWDNB, SWUPB and the visible and
near-infrared splits, before the land surface, `swint_opt = 1` and `slope_rad`
read them. The shadow that moves is the column scheme's own: each column's
optical depth is the one its own direct flux shows, cloud fraction included, and
the condensate only says how high the cloud stands. The direct beam is never more
than the clear-sky one. Under a cloud deck with no horizontal structure nothing
changes, and nothing is rescaled afterwards. The diffuse light is conserved, and so is the
direct light of one cloud layer under a uniform beam. Clouds that stood over one
another and no longer do along the slanted path intercept more of it, as they do
in nature.

What it does not do: heating rates in the air and the fluxes at the top of the
atmosphere stay the column scheme's, one broadband optical depth stands for all
wavelengths, and cloud the radiation sees with no condensate behind it (a cumulus
scheme's) keeps its shadow straight below. A ray that leaves
the domain sees its own column's cloud from there on, so cells within about a
cloud height times the tangent of the sun's zenith angle of the edge fall back
toward the column result. FARMS (`swint_opt = 2`) is refused: it rebuilds the
surface shortwave from each column's own cloud every step.

Sources: O'Hirok and Gautier 1998; Varnai and Davies 1999; Wissmeier et al.
2013; Gristey et al. 2020.

## `pbl3d_opt`: turbulence made by horizontal shear

MYNN makes turbulent kinetic energy from vertical shear and buoyancy only. Along
a front, a gust front or a lake breeze at 1 to 4 km the horizontal shear is
resolved, and the dynamical core's horizontal mixing takes kinetic energy out of
it that goes nowhere. Before each MYNN call the option

- gives QKE that energy, with gradients taken at constant height and a taper in
  grid length over boundary-layer depth;
- carries QKE with the wind, where `bl_mynn_tkeadvect` does not already;
- damps the QKE that MYNN's floors keep alive in strongly stable air, at a rate
  set by how flat the turbulence is there.

In MYNN's surface layer, over land in stable air, the stability functions take
slopes that follow the anisotropy of the turbulence (Mosso, Calaf and Stiperski
2024: 6.3 - 4.3 y for momentum, 6.7 - 10 y for heat) and z/L is solved again with
them. The anisotropy y is diagnosed from the bulk Richardson number; it is not
measured. Calm, weakly stable nights exchange more heat and momentum with the
ground than with MYNN's single slope; the neutral limit, unstable air and water
are MYNN's, word for word.

The horizontal fluxes of heat, moisture and momentum stay with the dynamical
core (`km_opt = 4`), so nothing is mixed twice. `km_opt` 2, 3 and 5 are refused
because they carry their own energy budget, and 0 and 1 because the energy would
come from nowhere. The surface-layer variant `mynnsfc_b66187f` is refused: it is
a separate kernel without the new functions.

Sources: Smagorinsky 1963; Honnert et al. 2011; Kosovic et al. 2020; Juliano et
al. 2022; Stiperski and Calaf 2023; Mosso, Calaf and Stiperski 2024.

## `p3_wet_ice_refl`: the bright band

P3's reflectivity takes all ice as dry. A melting snowflake or a hailstone in
wet growth is coated in liquid and returns up to 6.5 dB more at the same mass.
The option works out, from the heat a particle of P3's own mean size gains or
loses at its surface, how much liquid it holds, and raises the ice part of
REFL_10CM for it. Rain's part is untouched, and dry ice keeps P3's values word
for word.

It is output only. Mass, number, temperature and wind are the same byte for byte
with it on. REFL_10CM and the maps and hourly maxima made from it change;
`woof.core.p3_device.reflectivity`, the stand-alone function, keeps P3's dry form. The
two-category forms (52) are refused: their reflectivity is one sum over both
categories.

Sources: Musil 1970; Rasmussen and Heymsfield 1987; Pruppacher and Klett 1997.

## Tangent-linear and adjoint

The QKE terms, the four shadow kernels together, and the wet-ice operator have
tangent-linear and adjoint versions, generated from the same kernels the forecast
launches (docs/ad.md).

```
woof adjoint-test --kernels --physics-options
```

runs the dot test, a Taylor test against the forecast's kernels and the
repeatability check on this card. In Python:

```python
from woof.ad import physics_options
gradients = physics_options.shadow_adjoint(values, seeds, (nz, ny, nx))
```

gives the gradient of any weighting of the surface fluxes with respect to the
cloud and the scheme's fluxes. It tapes every column at once: 20 bytes a node, 1,024
nodes a level, so 64 x 64 columns of 49 levels take 4 GiB and 280 x 260 take 68. Pass
a window of a larger domain, with a margin as wide as the light travels (cloud height
times the tangent of the sun's zenith angle, 2.3 cloud heights for the diffuse part);
a window the card cannot hold is refused with both numbers. On 64 x 64 columns of the
Plains case the gradient takes 30 s, the same bytes every time; `scatter="atomic"` takes
1 s and is not repeatable to the last bit. The anisotropic surface layer has no derivative,
and the regional adjoint (docs/adjoint.md) does not include these options: it
refuses a run that has one on.

## What was measured

Two real 3 km cases from HRRR, 4 hours each, 49 levels, 15 s steps, on a 16 GB
card: the Plains storms of 19 May 2025 from 20Z (280 x 260) and the Ohio Valley
rain, snow and lake-effect day of 10 Dec 2025 from 14Z (280 x 250). One change at a
time against the same start.

**Off.** Every history file of both cases is the same byte for byte as from the
code before the options existed (1,007 and 1,067 variables).

**On.** With `cloud_shadow_3d` and `pbl3d_opt` both on, a run restarted from its
2-hour checkpoint wrote the same bytes as the unbroken run.

**`cloud_shadow_3d`.** The domain's mean surface shortwave stays within 1.1 % of the
column scheme's at every hour; the light is moved. In the Plains case 20 to 29 % of
the cells change by more than 50 W/m2, and 2 m temperature by 0.16 K
(root mean square) after one hour and 0.45 K after four, when the storms
themselves have begun to differ. The sunlit edges of the anvils brighten: 2 % of
cells pass 1.2 times the clear-sky flux at 23Z and 0.07 % pass 1.4 times, all
through diffuse light; the direct beam stays at or under clear sky. In the winter
case 9 to 17 % of cells change by more than 50 W/m2 and 2 m temperature by 0.11 to
0.18 K. There, under a low sun, some 70 cells along one cloud edge went into shadow
in shallow stable air, lost their mixing, and were up to 5.6 K colder for an hour or
two.

**`pbl3d_opt`.** Mean QKE rises by 5 to 16 % in the Plains case, along the dryline and
the gust fronts, and falls by 3 % in the winter case, where the damping of stable air
outweighs the shear. 2 m temperature changes by 0.3 K (root mean square) at two
hours on the Plains and by 0.08 K in winter; the large differences sit on the
outflow boundaries.

**`p3_wet_ice_refl`.** Reflectivity and its hourly maximum are the only variables that
change. Ice colder than -2 C is untouched. Below the freezing level the
reflectivity rises by about 1 dB on average where it is 1 to 2 C, and by 5 dB at most; composite
reflectivity rises by 0.2 to 0.4 dB over the winter echo and almost nowhere in the
summer storms, whose columns peak elsewhere.

**Cost.** Kernel times at 280 x 260 x 49 on the 16 GB card, which also ran other
work: the QKE terms 0.13 ms a step, the anisotropic surface layer at most 0.6 ms a step
(every column stable land), the shadows 1.2 to 1.3 ms a
radiation call, which is every 40th step here, and the wet-ice operator 0.05 ms each
time reflectivity is computed. A whole step of these cases took 55 to 200 ms on that
shared card.

No forecast here was compared with observations.
