"""Moisture: positive-definite scalar transport and moist thermodynamics.

Transport (WRF ``module_advect_em.F`` ``advect_scalar_pd``; Skamarock 2006
MWR; ``moist_adv_opt=1``; option 2 is WRF's monotonic
``advect_scalar_mono``, :func:`_add_mono_tendency`; options 3 and 4 are WRF's
``advect_scalar_weno`` and ``advect_scalar_wenopd``, the advection and
pd_advection units' WENO tier): qv/qc/qr are dry-mass-coupled scalars advected
through all three RK3 stages with WRF's acoustic-substep TIME-AVERAGED
mass fluxes ru_m/rv_m/ww_m (``sumflux``, module_small_step_em.F:1473 --
"needed for consistent mass-conserving scalar advection";
solve_em.F:2210-2212), accumulated by ``dycore.step`` as the substep mean
of the perturbation momenta/Omega'' plus the stage-reference fluxes from
:func:`woof.core.dycore.stage_fluxes`.  Theta and momentum keep the
stage fluxes exactly as WRF's ``rk_tendency`` does; moisture never
re-derives Omega (Task 5 retired the ``rw = -(mu*w)`` placeholder in
advection.py).
Stages 1-2 use the unlimited flux divergence (v_sca_adv_order vertical)
(advection.py/advection.cu); the RK3 FINAL stage only -- exactly as WRF
applies its PD filter -- decomposes every face flux as ``F = F_upwind1 +
F_corr`` and renormalizes the outgoing corrections of any cell they would
overdraw (kernels/pd_advection.cu: ``pd_fluxes`` + ``pd_renorm_apply``;
float64 mirrors ``np_pd_fluxes``/``np_pd_renorm_apply`` in
woof.verify.npref).

The renormalization is positive in exact arithmetic at both vertical
orders.  Order 5 replaces the low-order eta flux above face Courant 1 with
the fork's semi-Lagrangian sum of the upstream cells; below it keeps the
upwind flux.  (The fork's own small-Courant branch takes the downstream
cell, drains empty cells and, through the clamp below, manufactured
scalar mass. The strict NOAA fork route alone carries it,
kernels/pd_vertical_sl.cu.) Strict stock domains retain WRF's upwind
flux at every Courant number. The final
stage update clamps FP32 rounding residuals (order 1 ulp of the
renormalized outflow, in cells the limiter already drove to ~0) at zero,
which perturbs total scalar mass far below the 1e-6 relative conservation
gate.

Thermodynamics (ARW Tech Note ch. 2): the default dry-theta prognostic
(``use_theta_m=0``) forms the EOS variable ``theta_m = theta *
(1 + Rv/Rd*qv)`` (diagnostics.cu; the ratio comes from the constants), the
w-equation buoyancy takes WRF's full moist ``pg_buoy_w`` form -- the
``1/(1+q_tot)`` factor on the vertical p' gradient plus the hydrometeor/
vapor loading ``-q_tot/(1+q_tot)*(c1f*mub+c2f)`` with ``q_tot = qv+qc+qr``
(dycore._add_slow_tendencies) -- and the acoustic coefficients pick up
theta_m through the moist pressure in ``c2a = gamma*p/alpha``.  The
linearized-EOS ratios ``(mu*theta)''/theta_ref`` remain invariant under the
per-cell ``(1 + Rv/Rd*qv)`` factor while qv is frozen over the substeps.
With ``use_theta_m=1``, the selected thermal carrier already is theta_m;
pressure uses it directly, and physics receives dry theta. The acoustic
operators transport the selected carrier and retain the same water loading.

The acoustic path also matches WRF ``calc_cq`` each RK stage: ``cqu`` and
``cqv`` scale the horizontal acoustic pressure gradients, while ``cqw``
scales the implicit vertical pressure coefficients and forcing.  The sum
contains every active WRF ``moist`` mass species (qv/qc/qr and, for
mixed-phase schemes, qi/qs/qg), never their number-moment ``scalar`` fields.
RunConfig's
default-ON ``moist_cq`` switch exists only for falsification attribution;
it is not a science-tuning option and production configurations leave it
enabled.  A dry state has no qv allocation and stays on the exact legacy
kernel expressions without cq scratch or launch work.

External aerosol forcing follows the supplied table inventory. WRF
solve_em.F:2803-2839 captures aerosol spec/relax tendencies on RK stage 1
when aer_init_opt>0; :2904-2930 excludes those fields from flow-dependent
zero inflow. The input producer's selected aerosol fields are retained in
coupled snapshots and wrfbdy tables.  The analysed hydrometeor masses a
source publishes, and the number moments the cold start seeds from them,
are specified the same way where the table carries them (WRF
have_bcs_moist / have_bcs_scalar, solve_em.F:2265-2267, :2346, :2812-2815;
woof.boundary_fields).  Unsupplied number moments keep their
flow-dependent boundary treatment.

"""

from __future__ import annotations
from woof.core.ad_seams import seam as _ad_seam
from woof.core import open_pd_fct
from woof.core.open_pd_fct import open_domain as _open_pd_edges
from woof.core.launch_observer import observed_elementwise as _observed_elementwise

from functools import lru_cache

import numpy as np

from woof.config import RunConfig
from woof.wrf_exact import ENABLED as WRF_EXACT
from woof.core import constants as c
from woof.core.advection import (FOLDED_OPTIONS, WENO_SCALAR_OPTIONS, WENO_SCALAR_TIER, launch_flux_div_scalar,
                                  vertical_orders, scalar_horizontal_order)
# This module's own calls of the flux-divergence launch are a seam (the
# potential-temperature call in woof.core.advection is not).
launch_flux_div_scalar = _ad_seam("moist.launch_flux_div_scalar")(launch_flux_div_scalar)
from woof.core.grid import BaseState, VerticalCoord
from woof.grid_requirements import FIFTH_ORDER_STENCIL_AXIS
from woof.core.kernels import get_kernel, get_kernel_int_defines
from woof.microphysics_schemes import scheme_for_state as _named_scheme_for_state
# CuPy, or None on a machine without it (woof.core.state): planning a physics selection imports this module and
# touches no card, so CuPy is needed only where the card is used.
from woof.core.state import DTYPE, DomainState, init_at_rest, cp
from woof.core.wdm6_constants import WDM6_NUMBER_SPECIES, WDM_SCHEMES
from woof.core import tke_budget
from woof.core.passive_tracer_contract import TRACER_NAMES, TR17_NAMES

_TPB = 128  # threads per block along i (i fastest)

#: Frozen Phase-2 moisture species (allocation/operation order in state).
SPECIES = ("qv", "qc", "qr")

#: Ice-category mass species shared by WSM6, Thompson, and Morrison.
ICE_MASS_SPECIES = ("qi", "qs", "qg")

#: Morrison-only prognostic number moments.  ``nc`` is deliberately absent:
#: WRF's
#: default INUM=1 path diagnoses a fixed 250 cm-3 every Morrison call rather
#: than carrying a droplet-number tracer (module_mp_morr...F:116-124,
#: 1493-1496).  Precipitating/ice moments are transported as mixing ratios.
MORRISON_NUMBER_SPECIES = ("nr", "ni", "ns", "ng")
MORRISON_SPECIES = ICE_MASS_SPECIES + MORRISON_NUMBER_SPECIES

# Thompson mp=8 transports rain and ice number only.  The ordering follows
# its WRF Registry scalar package (qni, qnr) after woof's historical
# rain-before-ice state allocation; all loops below discover actual fields so
# they never invent Morrison snow/graupel moments on a Thompson state.
THOMPSON_NUMBER_SPECIES = ("nr", "ni")
TRANSPORTED_NUMBER_SPECIES = MORRISON_NUMBER_SPECIES

# Thompson mp=28 (aerosol-aware) additionally transports the prognostic cloud
# droplet number and the two aerosol number tracers.  WRF registers qnwfa and
# qnifa in the same ``scalar`` package as qnc/qnr/qni
# (Registry.EM_COMMON:3036 binds mp_physics=28 to that package), so all five
# are dry-mass-coupled advected scalars and none of them enters ``calc_cq``.
#
# The ordering keeps ``nr``/``ni`` first so an mp=28 state's leading five
# transported fields are a prefix-compatible superset of mp=8's two, which is
# what lets the generic dycore/moist loops discover them without a scheme
# switch.
#
# NOT added to TRANSPORTED_NUMBER_SPECIES.  That tuple is filtered by
# PRESENCE, and mp_physics=10 already allocates ``state.nc``
# (woof/core/state.py, the Morrison ``number_and_radius`` tuple) while
# DELIBERATELY not transporting it -- WRF's default Morrison INUM=1 diagnoses
# a fixed 250 cm-3 every call (module_mp_morr_two_moment.F:116-124,
# 1493-1496).  A presence-based ``nc`` would start advecting Morrison's
# diagnostic droplet number through every generic dycore consumer and move a
# validated trajectory with nothing raising.
THOMPSON_AERO_NUMBER_SPECIES = ("nr", "ni", "nc", "nwfa", "nifa")

# Native NSSL option 18 carries hail mass plus cloud/rain/ice/snow/graupel/
# hail number, predicted CCN, and graupel/hail particle-volume scalars.  All
# are Registry-transported dry-mass mixing ratios; only the first four ice/
# hail entries contribute water mass and acoustic/buoyancy loading.
NSSL_MASS_SPECIES = ("qi", "qs", "qg", "qh")
NSSL_SCALAR_SPECIES = (
    "qndrop", "qnr", "qni", "qns", "qng", "qnh", "qnn",
    "qvolg", "qvolh")
NSSL_SPECIES = NSSL_MASS_SPECIES + NSSL_SCALAR_SPECIES

# Single-moment hail: WSM7 (mp_physics=24, Registry.EM_COMMON:3034
# ``moist:qv,qc,qr,qi,qs,qg,qh``) carries WSM6's three ice masses and a
# hail mass, and no number moment at all.  Every entry is a ``moist``
# array member, so all four load cq and the buoyancy sum.
SINGLE_MOMENT_HAIL_SPECIES = ICE_MASS_SPECIES + ("qh",)

# Milbrandt-Yau option 9 carries hail mass beside graupel and a number
# moment for EVERY one of the six hydrometeors.  The tuples are defined in
# woof.core.milbrandt2_constants (with the WRF line references) so that
# the offline child's transport inventory can read them without this
# module's CuPy import; they are re-exported here under their names.
from woof.core.milbrandt2_constants import (  # noqa: E402,F401 -- re-exported
    MY2_MASS_SPECIES, MY2_NUMBER_SPECIES, MY2_SPECIES)

# P3 one-category (mp=50) is the first scheme in the tree with ``qi`` and NO
# ``qs``/``qg``, so it cannot reuse ICE_MASS_SPECIES: that tuple would name
# two fields an mp=50 DomainState deliberately does not allocate, and the
# generic dycore loops would raise on ``state.qs0`` at the first RK time-t
# copy.  WRF Registry.EM_COMMON:3038 registers the package as
#     moist:qv,qc,qr,qi;scalar:qni,qnr,qir,qib
# and solve_em advects the scalar array beside the moist one, so all four
# scalar entries are transported.  The order here is WRF's own scalar order
# (qni, qnr, qir, qib) after the single moist ice mass, which is also
# woof/core/state.py's mp=50 allocation order -- transport order is
# per-field independent, so the only thing it buys is that the two
# inventories read the same way.
#
# ``qir`` (rime MASS) and ``qib`` (rime VOLUME) must move with ``qi`` or
# they decouple from the ice they describe: qirim/qitot picks the lookup
# table's rime-fraction index and rho_rime = qirim/birim picks its
# rime-density index, so a stationary pair would mis-select every ice fall
# speed and collection rate within a few steps.  Neither is additional
# water: qir is a COMPONENT of qi, and qib is a volume.  They are Registry
# ``scalar`` entries, so they stay out of WRF_MOIST_ARRAY_SPECIES, out of
# ``calc_cq`` and out of the hydrostatic qtot sum, exactly like the number
# moments beside them.
P3_SPECIES = ("qi", "ni", "nr", "qir", "qib")

# Ferrier-Aligo (mp=5) registers moist:qv,qc,qr,qi and scalar:qt
# (Registry.EM_COMMON:3019).  qi is the total ice and is transported; qt is
# rebuilt from qc+qr+qi at every FER_HIRES entry (module_mp_fer_hires.F:388)
# so moving it would change nothing the scheme reads, and the three f_*
# fields are WRF state, never advected.  One ice mass and no qs/qg, so the
# arm sits before the generic filter for P3's reason.
FERRIER_SPECIES = ("qi",)
# P3 with predicted droplet number (mp=51, Registry.EM_COMMON:3039,
# ``moist:qv,qc,qr,qi;scalar:qnc,qni,qnr,qir,qib``): the same package plus
# the cloud droplet number, in WRF's scalar order (qnc first).  ``nc`` is a
# number moment, so like qni/qnr it stays out of WRF_MOIST_ARRAY_SPECIES,
# calc_cq and the qtot sum.
P3_NC_SPECIES = ("qi", "nc", "ni", "nr", "qir", "qib")

#: Every transported scalar a P3 variant may add beyond :data:`P3_SPECIES`,
#: in WRF's scalar-package order: mp=53 (``p3_1cat_3mom``,
#: Registry.EM_COMMON:3041, ``scalar:qnc,qni,qnr,qir,qib,qzi``) adds the
#: prognostic droplet number and the advected three-moment ice moment
#: (N*Z)**0.5.  The row is woof.config.P3Variant.extra_species.
P3_VARIANT_EXTRA_SPECIES = ("nc", "qzi", "qi2", "ni2", "qir2", "qib2")


def p3_extra_species_present(state) -> tuple[str, ...]:
    """The P3 variant scalars this (P3) state allocated."""
    return tuple(name for name in P3_VARIANT_EXTRA_SPECIES
                 if getattr(state, name, None) is not None)
# NTU multi-moment (mp=56) transports its four moist masses and the
# 21-field Registry scalar package (Registry.EM_COMMON:3044); the tuple
# lives in woof.core.ntu beside the kernel's field table.  Only qi, qs,
# qg and qh are water mass (WRF_MOIST_ARRAY_SPECIES); every scalar is a
# number, aerosol, volume or moment mixing ratio.
from woof.core.ntu import NTU_SPECIES  # noqa: E402
# Eta Ferrier adv_moist_cond=False: transport qv and total condensate qt.
# qc, qr and qs retain the previous microphysics partition during dynamics.
# WRF module_physics_init.F:4491 and solve_em.F:2200.
ETAMPNEW_SPECIES = ("qt",)

#: The scratch slot holding a zero plane for a moist-array mass species the
#: active scheme does not allocate.  See :func:`absent_mass_plane`.
ABSENT_MASS_SLOT = "moist_absent_mass"


def absent_mass_plane(state) -> cp.ndarray:
    """A freshly zeroed (nz, ny, nx) stand-in for an unallocated mass field.

    Two fused CUDA kernels sum the WRF ``moist`` array by an integer mode
    rather than by a field list: ``calc_cq`` (kernels/acoustic.cu:80-109,
    mass arms 1/3/6/7) and ``slow_buoyancy``'s ``q_total``
    (kernels/dycore.cu:212-228, modes 0/1/2/3).  Both jump straight from
    "warm rain" to "ice plus snow plus graupel", because until P3 every
    scheme with ``qi`` also had ``qs`` and ``qg``.

    P3 has ONE ice category.  Rather than reopen two FROZEN translation
    units -- tests/test_mp8_frozen.py pins both files' bytes AND their
    compile strings, which is what proves mp=8 has not moved -- the
    callers hand the absent qs/qg slots this shared zero plane and keep
    the six-mass mode.  The sum is exact, not merely close: both kernels
    accumulate with a literal ``add.rn.f32`` (``arn_add``/``rn_add``) over
    non-negative terms starting at +0.0f, so a zero addend is an identity
    on every bit pattern the accumulator can hold.

    Zeroed on every call, immediately before the launch that reads it, so
    the slot keeps its ``write_before_read`` lifetime and no arena
    neighbour can be observed through it.
    """
    # Spelled as a literal, not as ABSENT_MASS_SLOT: the completeness gate
    # (tests/test_preflight.py::test_every_scratch_call_site_is_classified)
    # resolves slot names statically, and a Name-passed slot escapes it.
    plane = state.scratch(state.p.shape, "moist_absent_mass")
    plane[...] = 0.0
    return plane


#: The species WRF v4.6.1 carries in its ``moist`` 4-D array, as opposed to
#: its ``scalar`` array.  Registry/Registry.EM_COMMON declares qv (:453),
#: qc (:455), qr (:457), qi (:459), qs (:465), qg (:467) and qh (:469) with
#: package ``moist``; every number/volume/CCN tracer woof transports --
#: qndrop (:521), qni (:523), qns (:531), qnr (:533), qng (:535), qnc (:541)
#: and the aerosol pair -- is declared with package ``scalar``.
#:
#: The distinction is essential for exactly one thing today and it is
#: worth naming rather than rediscovering: WRF's ``&dynamics`` mixing
#: switches are PER ARRAY.  ``moist_mix2_off``/``moist_mix6_off`` gate the
#: moist array (dyn_em/solve_em.F:2229-2230), ``scalar_mix2_off``/
#: ``scalar_mix6_off`` gate the scalar array (:2795-2796), and a gate that
#: took woof's whole transported set for "moisture" would silently turn off
#: a filter WRF leaves on.
WRF_MOIST_ARRAY_SPECIES = frozenset(
    SPECIES + ICE_MASS_SPECIES + ("qh", "qi2", "qi3"))


def _extra_water_species(state: DomainState) -> tuple[str, ...]:
    """Active transported species beyond qv/qc/qr.

    WSM6 owns the three ice mass fields.  Thompson owns those plus rain/ice
    number, while Morrison owns all four precipitating/ice number moments.
    Presence is checked per field so a Thompson ``nr`` cannot accidentally
    imply Morrison-only ``ns``/``ng`` storage.

    Aerosol-aware Thompson (mp=28) is selected on ``state.nwfa``, NOT on
    ``state.nc``.  ``nwfa`` is allocated by exactly one scheme, so it is an
    unambiguous discriminator; ``nc`` is not (mp=10 allocates it and does not
    transport it -- see :data:`THOMPSON_AERO_NUMBER_SPECIES`).  The mp=28 arm
    therefore sits BEFORE the generic presence filter and returns its own
    closed tuple rather than widening that filter.

    Milbrandt-Yau (mp=9) and NSSL (mp=18) BOTH allocate ``qh``, so hail mass
    stopped being a discriminator the moment a second hail scheme landed.
    ``nh`` is the mp=9 one: mp=9 spells its hail number ``nh`` and mp=18
    spells its ``qnh``, and no other scheme allocates either.  The mp=9 test
    therefore sits ahead of the ``qh`` test -- reversing them would hand a
    Milbrandt-Yau state NSSL's nine-scalar package and advect nine fields
    that do not exist.

    P3 (mp=50, 51) is selected on ``state.qir`` for the same reason: rime mass
    is allocated by exactly one scheme.  Its arm must also sit before the
    generic filter, because that filter starts from
    :data:`ICE_MASS_SPECIES` and P3 is the first scheme with ``qi`` and no
    ``qs``/``qg`` -- see :data:`P3_SPECIES`.  It is independent of the mp=9
    arm beside it: no state allocates both ``nh`` and ``qir``.
    """
    if getattr(state, "etanew_restart_state", None) is not None:
        return ETAMPNEW_SPECIES
    if getattr(state,"fast_sbm_bins",None) is not None:
        from woof.core.fast_sbm_contract import EXTRA_SPECIES
        return EXTRA_SPECIES
    registered = getattr(state, "_registered_transport_species", ())
    if registered:
        return tuple(n for n in registered if n not in SPECIES)
    if getattr(state, "qi", None) is None:
        return ()
    fields = getattr(state, "_scheme_transport_fields", None)
    if fields is not None:
        return fields
    if getattr(state, "qir", None) is not None:
        if getattr(state, "qi2", None) is not None:
            from woof.core.p3_tables import P3_TRANSPORT_FIELDS
            return P3_TRANSPORT_FIELDS[52]
        return P3_SPECIES + p3_extra_species_present(state)
    if getattr(state, "f_rimef", None) is not None:
        # Ferrier-Aligo: f_rimef is allocated by exactly one scheme.
        return FERRIER_SPECIES
    # NTU (mp=56) also allocates qh and nh, so it must be told apart
    # before the Milbrandt-Yau (nh) and NSSL (qh) arms: i3m, the pristine
    # ice third moment, is allocated by no other scheme.
    if getattr(state, "i3m", None) is not None:
        return NTU_SPECIES
    if getattr(state, "nh", None) is not None:
        return MY2_SPECIES
    # WDM schemes alone allocate ``nn`` (NSSL spells its CCN ``qnn``).
    # Their Registry scalar package is qnn/qnc/qnr (Registry.EM_COMMON:3030,
    # :3031, :3035); WDM7's moist package adds one hail mass, so this test must
    # precede the ``qh`` test that selects NSSL's package -- reversed, a
    # WDM7 state would be handed NSSL's nine scalars.
    if getattr(state, "nn", None) is not None:
        hail = ("qh",) if getattr(state, "qh", None) is not None else ()
        return tuple(n for n in ICE_MASS_SPECIES if getattr(state, n, None) is not None) + hail + WDM6_NUMBER_SPECIES
    if getattr(state, "qh", None) is not None:
        # Hail mass with NO NSSL number set is the single-moment hail
        # family (mp=24); NSSL alone allocates ``qnh`` beside ``qh``.
        if getattr(state, "qnh", None) is None:
            return SINGLE_MOMENT_HAIL_SPECIES
        return NSSL_SPECIES
    # Named schemes (woof.microphysics_schemes) answer from their own
    # capability row, selected on their discriminator field; the
    # ``volg`` test sits ahead of the ``nwfa`` test when a scheme also carries
    # the two aerosol tracers.
    named = _named_scheme_for_state(state)
    if named is not None:
        return (named.ice_mass_species + named.moment_species
                + named.aerosol_species)
    if getattr(state, "nwfa", None) is not None:
        return (ICE_MASS_SPECIES + THOMPSON_AERO_NUMBER_SPECIES
                + tuple(name for name in ("ng", "qvolg")
                        if getattr(state, name, None) is not None))
    if getattr(state, "ccn1_gs", None) is not None:
        return MORRISON_SPECIES + ("nc",)
    numbers = tuple(name for name in TRANSPORTED_NUMBER_SPECIES
                    if getattr(state, name, None) is not None)
    return tuple(n for n in ICE_MASS_SPECIES
                 if getattr(state, n, None) is not None) + numbers


def extra_moist_species(state: DomainState) -> tuple[str, ...]:
    """Extra transported fields: the microphysics species, MYNN's optional
    scalar QKE, then every PBL-owned advected scalar the state carries
    (:data:`woof.core.physics_inventory.PBL_SCALAR_NAMES`, one shared
    inventory keyed by PBL selector)."""
    from woof.core.physics_inventory import PBL_SCALAR_NAMES
    carried = tuple(name for name in PBL_SCALAR_NAMES
                    if getattr(state, name, None) is not None)
    tracers = tuple(name for name in TRACER_NAMES
                    if getattr(state, name, None) is not None)
    from woof.core.dyn_lightning import DYN_LIGHTNING_SCALARS
    lights = tuple(name for name in DYN_LIGHTNING_SCALARS
                   if getattr(state, name, None) is not None)
    # GFS v17 prognostic ozone last, so every selection without it keeps its order.
    ozone = ("o3mr",) if getattr(state, "o3mr", None) is not None else ()
    return _extra_water_species(state) + (
        ("qke_adv",) if getattr(state, "qke_adv", None) is not None else ()) + carried + tracers + lights + ozone


def moist_species(state: DomainState) -> tuple[str, ...]:
    """Return the active transported scalar registry for ``state``.

    The conditional preserves the exact qv/qc/qr loop for mp=0/1 while
    exposing the exact prognostic mass/number moments carried by the active
    mixed-phase scheme.
    """
    if getattr(state, "etanew_restart_state", None) is not None:
        return ("qv", "qt")
    return tuple(name for name in getattr(state, "_scheme_base_fields", SPECIES) if getattr(state, name, None) is not None) + extra_moist_species(state)


def _mut2d(mu, ny: int, nx: int) -> cp.ndarray:
    """Column mass as a contiguous (ny, nx) float32 device array (accepts a
    scalar or any broadcastable array, mirroring the npref mirrors)."""
    return cp.ascontiguousarray(
        cp.broadcast_to(cp.asarray(mu, dtype=DTYPE), (ny, nx)))


@_ad_seam('moist.launch_pd_fluxes')
def launch_pd_fluxes(q, q0, ru, rv, rw, mut, coord, dx, dy, dt,
                     fxl, fxc, fyl, fyc, fzl, fzc,
                     msft=None, has_msf=None,
                     open_x=False, open_y=False, vorder=3, horder=5,
                     weno=False) -> None:
    """Fill the six PD flux arrays for scalar ``q`` (see pd_advection.cu).

    ``q`` is the RK stage estimate (high-order fluxes), ``q0`` the time-t
    scalar (upwind fluxes), ``mut`` the post-acoustic stage column mass
    (WRF ``muts``; scalar or (ny, nx)).  ``coord`` is anything carrying
    ``rdnw``/``c1h``/``c2h`` (a ``VerticalCoord`` or a ``DomainState``).
    ``msft`` (optional, Task 3) is the mass-point map factor: the upwind
    fluxes/Courant numbers then use the physical face spacings (WRF
    ``advect_scalar_pd``).  ``open_x``/``open_y`` select WRF's
    specified/open boundary treatment along that axis (zero boundary-normal
    faces + degraded near-boundary stencils, no wrap); an open axis needs
    >= 7 cells so the degrade bands cannot overlap.  ``vorder`` is WRF's
    ``v_sca_adv_order`` (3 or 5): the high-order vertical flux the
    limiter corrects against takes that ladder. At order 5 a separate
    kernel replaces the upwind low-order flux with the fork's
    semi-Lagrangian upstream sum on faces above Courant 1; every other face
    keeps the upwind flux (the fork's downstream cell there is confined to
    the strict WRF verification build: it drained empty cells and the
    final clamp turned that into mass). Order 3 never loads that kernel.

    ``weno`` fills them as WRF's advect_scalar_wenopd does (``moist_adv_opt``
    or ``scalar_adv_opt`` 4): the high-order fluxes are fifth-order WENO on
    both axes whatever ``horder`` and ``vorder`` say, with WRF's boundary
    ladder, and the low-order flux stays upwind on every face, as stock WRF
    4.7.1 has it (no semi-Lagrangian correction).
    """
    nz, ny, nx = q.shape
    if weno:
        horder, vorder = 5, 5
    if vorder not in (2, 3, 4, 5, 6):
        raise ValueError(
            f"vorder must be 2, 3, 4, 5 or 6 (WRF vert_order ladders the PD kernel "
            f"carries), got {vorder!r}")
    if open_x and nx < FIFTH_ORDER_STENCIL_AXIS:
        raise ValueError(f"open_x PD advection needs nx >= 7, got {nx}")
    if open_y and ny < FIFTH_ORDER_STENCIL_AXIS:
        raise ValueError(f"open_y PD advection needs ny >= 7, got {ny}")
    if has_msf is None:
        has_msf = msft is not None
    if msft is None:
        msft = cp.ones((ny, nx), dtype=DTYPE)
    if horder not in (2, 3, 4, 5, 6):
        raise ValueError("WRF advect_scalar_pd admits horder 2, 3, 4, 5 or 6")
    # Inside a backward step (the digital filter's DFI_BCK pass with
    # moist_adv_dfi_opt = 1) the unit's backward tier: WRF advect_scalar_pd's
    # sign(1,time_step) on the flux dissipation (woof.core.kernels
    # TIME_REVERSED_UPWIND_EDITS).
    from woof.core.advection import _with_time_sign
    defines = _with_time_sign(WENO_SCALAR_TIER if weno else
                              () if horder == 5 else (("GPUWM_HORDER", int(horder)),))
    kern = (get_kernel_int_defines("pd_advection", "pd_fluxes", defines) if defines
            else get_kernel("pd_advection", "pd_fluxes"))
    grid = ((nx + 1 + _TPB - 1) // _TPB, ny + 1, nz + 1)
    args = (q, q0, ru, rv, rw, _mut2d(mut, ny, nx),
          cp.asarray(coord.c1h, dtype=DTYPE),
          cp.asarray(coord.c2h, dtype=DTYPE),
          cp.asarray(coord.rdnw, dtype=DTYPE),
          cp.asarray(coord.fnm, dtype=DTYPE),
          cp.asarray(coord.fnp, dtype=DTYPE), msft,
          DTYPE(dx), DTYPE(dy), DTYPE(dt),
          fxl, fxc, fyl, fyc, fzl, fzc,
          np.int32(nz), np.int32(ny), np.int32(nx), np.int32(has_msf),
          np.int32(open_x), np.int32(open_y), np.int32(vorder))
    kern(grid, (_TPB, 1, 1), args)
    if vorder == 5 and not weno and not getattr(coord, "stock_pd_vertical", False):
        get_kernel("pd_vertical_sl", "pd_vertical_sl")(
            grid, (_TPB, 1, 1), args)


@_ad_seam('moist.launch_pd_renorm_apply')
def launch_pd_renorm_apply(q0, mu_old, fxl, fxc, fyl, fyc, fzl, fzc,
                           tend, coord, dx, dy, dt,
                           msft=None, has_msf=None,
                           open_x=False, open_y=False) -> None:
    """ADD the renormalized PD flux divergence into ``tend``.

    ``mu_old`` is the time-t column mass (WRF ``mu_old``, coupling
    ``ph_low``); flux arrays as filled by :func:`launch_pd_fluxes`.
    ``msft`` (optional, Task 3): ph_low/flux_out weight the horizontal
    divergence by msft^2 (WRF msftx*msfty) and the vertical by msft, and
    the applied tendency weights the horizontal divergence by msft.
    ``open_x``/``open_y`` (must match :func:`launch_pd_fluxes`): the
    limiter skips the outermost cells and the applied horizontal
    divergences skip the boundary cells (WRF specified/open bounds,
    module_advect_em.F:7697-7715, 7817-7821, 7852-7856).
    """
    nz, ny, nx = q0.shape
    if has_msf is None:
        has_msf = msft is not None
    if msft is None:
        msft = cp.ones((ny, nx), dtype=DTYPE)
    kern = get_kernel("pd_advection", "pd_renorm_apply")
    grid = ((nx + _TPB - 1) // _TPB, ny, nz)
    args = (q0, _mut2d(mu_old, ny, nx), fxl, fxc, fyl, fyc, fzl, fzc,
          cp.asarray(coord.c1h, dtype=DTYPE),
          cp.asarray(coord.c2h, dtype=DTYPE),
          cp.asarray(coord.rdnw, dtype=DTYPE), msft,
          DTYPE(1.0 / dx), DTYPE(1.0 / dy), DTYPE(dt),
          tend, np.int32(nz), np.int32(ny), np.int32(nx),
          np.int32(has_msf), np.int32(open_x), np.int32(open_y))
    from woof.wrf_exact import ADVECTION_ENABLED
    from woof.core import dycore_fast, launch_observer
    # GPUWM_DYCORE_FAST_ADVECTION=1 (opt-in): the same words in two passes,
    # each cell's scale formed once into the planned pd_scale field.  Opt-in
    # because that field is one more domain-sized buffer in the memory plan
    # (preflight prices it only with the switch on).  The regional adjoint
    # differentiates pd_renorm_apply by name and has no handler for the
    # pair, so a recorded window keeps the one-pass kernel.
    if (not ADVECTION_ENABLED and launch_observer.OBSERVER is None
            and hasattr(coord, "scratch") and dycore_fast.advection_enabled()):
        sc = coord.scratch((nz, ny, nx), "pd_scale")
        block = (32, 8, 1)
        grid2 = ((nx + 31) // 32, (ny + 7) // 8, nz)
        get_kernel("pd_advection", "pd_scale_field")(grid2, block, args[:15] + (sc,) + args[16:])
        get_kernel("pd_advection", "pd_renorm_apply_scaled")(
            grid2, block,
            (sc, fxl, fxc, fyl, fyc, fzl, fzc, args[10], msft,
             args[12], args[13], tend, np.int32(nz), np.int32(ny), np.int32(nx),
             np.int32(has_msf), np.int32(open_x), np.int32(open_y)))
        return
    if ADVECTION_ENABLED:
        args += (coord.mub2d, coord.mup0)
    kern(grid, (_TPB, 1, 1), args)


def add_open_pd_boundary_terms(q, q0, ru, rv, tend, dx, dy, *,
                               open_x: bool, open_y: bool) -> None:
    """ADD WRF advect_scalar_pd's radiative-open edge terms into ``tend``.

    module_advect_em.F (4.7.1) lines 7255-7330, "the computations that
    don't require 'cb'": on an open_xs/xe (open_ys/ye) edge the boundary
    cell, which the positive-definite flux divergence leaves with its
    vertical part only (:func:`launch_pd_renorm_apply` with open bounds),
    gains the upwind inflow advection of the time-t scalar ``q0`` (WRF
    ``field_old``) plus the stage scalar ``q`` (WRF ``field``) times the
    edge cell's mass-flux divergence, with ``rdx``/``rdy`` unscaled by map
    factors as there.  The x edges first, then the y edges over every
    column, corners included, in WRF's order.  Radiative-open edges only:
    specified and nested edges carry no such terms.  Leading axes (the
    members of a batched state) pass through.
    """
    nz, ny, nx = q.shape[-3:]
    ru = ru.reshape(q.shape[:-3] + (nz, ny, nx + 1))
    rv = rv.reshape(q.shape[:-3] + (nz, ny + 1, nx))
    zero, half = DTYPE(0.0), DTYPE(0.5)
    if open_x:
        rdx = DTYPE(1.0 / dx)
        ub = cp.minimum(half * (ru[..., 0] + ru[..., 1]), zero)
        tend[..., 0] -= rdx * (ub * (q0[..., 1] - q0[..., 0])
                               + q[..., 0] * (ru[..., 1] - ru[..., 0]))
        ub = cp.maximum(half * (ru[..., nx - 1] + ru[..., nx]), zero)
        tend[..., nx - 1] -= rdx * (
            ub * (q0[..., nx - 1] - q0[..., nx - 2])
            + q[..., nx - 1] * (ru[..., nx] - ru[..., nx - 1]))
    if open_y:
        rdy = DTYPE(1.0 / dy)
        vb = cp.minimum(half * (rv[..., 0, :] + rv[..., 1, :]), zero)
        tend[..., 0, :] -= rdy * (vb * (q0[..., 1, :] - q0[..., 0, :])
                                  + q[..., 0, :] * (rv[..., 1, :] - rv[..., 0, :]))
        vb = cp.maximum(half * (rv[..., ny - 1, :] + rv[..., ny, :]), zero)
        tend[..., ny - 1, :] -= rdy * (
            vb * (q0[..., ny - 1, :] - q0[..., ny - 2, :])
            + q[..., ny - 1, :] * (rv[..., ny, :] - rv[..., ny - 1, :]))


@_ad_seam('moist._pd_fold_sources')
def _pd_fold_sources(state: DomainState, cfg: RunConfig, name: str,
                     q0, chm0, dt_eff: float, physics_tendencies,
                     fixed_tendency=None, lbc_held=None):
    """WRF ``rk_update_scalar_pd`` (module_em.F:1803-1916): on the final
    RK step with PD advection, fold the accumulated physics tendency into
    the TIME-T scalar with the time-t mass (mu_old = mu_new = mu_1 in the
    solve_em.F:1849-1866 call) and zero it, BEFORE the flux limiter -- so
    ``advect_scalar_pd``'s ph_low budget (module_advect_em.F:7733-7737)
    sees the sources ('add in physics tendency first if positive definite
    advection is used', solve_em.F:1839-1841).

    The fold covers the FULL tile INCLUDING the specified zone: the
    ``_spc`` loop bounds are captured at module_em.F:1863-1868 BEFORE the
    specified narrowing at F:1870-1878 (dead code for this routine -- the
    narrowed bounds are never used afterwards), and the fold loop at
    F:1889-1893 runs over the ``_spc`` bounds.  The ring cell's folded
    value is live interior forcing: it is the upwind donor for the first
    interior face and enters the first interior cell's ph_low
    (pinned by tests/test_pd_advection.py::
    test_pd_fold_covers_specified_ring).

    ``fixed_tendency`` carries WRF's stage-1 forward tendency (horizontal
    mixing and/or sixth-order diffusion).  ``lbc_held`` carries qv's held
    lateral-boundary tendency (spec +
    relax, captured once per model step on RK stage 1 exactly like WRF's
    ``moist_tend`` from relax_bdy_scalar/spec_bdy_scalar at
    solve_em.F:2255-2292); WRF's fold covers the full moist_tend, so the
    held LBC part folds here alongside physics.

    Returns ``q0`` itself when there is nothing to fold, else a scratch
    copy with the source applied (the caller must use it for the upwind
    fluxes, ph_low, AND the coupled update, and must NOT re-add the
    physics tendency afterwards).
    """
    physics = (physics_tendencies.scalar_for(name)
               if physics_tendencies is not None else None)
    if physics is None and fixed_tendency is None and lbc_held is None:
        return q0
    nz, ny, nx = q0.shape
    q0_eff = state.scratch((nz, ny, nx), "moist_pd_q0")
    sources = tuple(source for source in (fixed_tendency, physics, lbc_held)
                    if source is not None)
    if _pd_fold_joinable(q0, chm0, sources):
        # One pass for ``q0_eff = q0; q0_eff += dt*S/chm0`` per source:
        # the same FP32 multiply, divide and add per element, in order.
        _pd_fold_kernel(len(sources))(q0, *sources, chm0,
                                      np.float32(dt_eff), q0_eff)
        return q0_eff
    q0_eff[...] = q0
    for source in sources:
        q0_eff += dt_eff * source / chm0
    return q0_eff


def _pd_fold_joinable(q0, chm0, sources) -> bool:
    """The joined fold's element order needs float32 device operands of q0's
    shape.

    The separate expression promotes by NumPy rules; with any other dtype, a
    broadcast operand, or host arrays (a CPU mirror that swaps this module's
    ``cp`` for NumPy, tests/test_pd_advection.py) it keeps the separate
    ufuncs.
    """
    arrays = (q0, chm0) + tuple(sources)
    return all(isinstance(array, _DEVICE_ARRAY) and array.dtype == np.float32
               and array.shape == q0.shape for array in arrays)


#: CuPy's array type as imported, not whatever ``cp`` names at call time; no type at all where CuPy cannot load
#: (no array is then a device array).
_DEVICE_ARRAY = cp.ndarray if cp is not None else ()


@lru_cache(maxsize=None)
def _pd_fold_kernel(count: int):
    """``q = q0``, then ``q = q + ((dt*S)/chm0)`` for each of ``count`` sources.

    CuPy compiles this exactly as it compiles its multiply, true_divide and
    add ufuncs (its own options, flush-to-zero appended); the ``_rn``
    intrinsics keep each product, quotient and sum its own rounded FP32
    operation, as the three separate ufunc launches did, so no multiply-add
    contraction forms across them.
    """
    names = [f"s{index}" for index in range(count)]
    body = "float q = q0;\n" + "".join(
        f"q = __fadd_rn(q, __fdiv_rn(__fmul_rn(dt, {name}), chm0));\n"
        for name in names) + "out = q;"
    return _observed_elementwise(cp.ElementwiseKernel(
        "float32 q0, " + "".join(f"float32 {name}, " for name in names)
        + "float32 chm0, float32 dt", "float32 out", body,
        f"gpuwm_pd_fold_sources_{count}"))


@_ad_seam('moist._exclude_specified_ring_advection')
def _exclude_specified_ring_advection(tend, spec_zone: int) -> None:
    """Clear the specified ring of a PD advective tendency, in place.

    WRF ``rk_update_scalar`` on a specified or nested domain narrows the
    loop that applies ``advect_tend`` to the cells INSIDE the specified
    zone (module_em.F:1671-1678, used at :1695-1700 and :1746-1751); the
    ring itself moves by ``sc_tend`` alone, which on the final PD stage
    has already been folded into the time-t scalar
    (``_pd_fold_sources``, module_em.F:1889-1894).  ``advect_scalar_pd``
    still writes the ring's VERTICAL divergence (module_advect_em.F:
    7787-7791); WRF computes it and never applies it.

    The port applied it.  On the ring the vertical transport of a scalar
    has no horizontal divergence to balance it, so wherever the ring's
    eta mass flux converges into a layer the scalar there grows by a
    fixed fraction every step: a supplied aerosol number compounded in
    the model-top layer of a specified parent's boundary row by about
    5x per half hour, from 5.5e8 to 1.03e15 per kg in 3.9 h, where the
    full-state health gate stopped the forecast (nwfa at k = nz-1,
    j = ny-1).  Every scalar that the end-of-step finalizer or the
    flow-dependent boundary overwrites hid it; a scalar neither of them
    rewrites carried it.

    ``tend`` is the (nz, ny, nx) PD output.  The non-PD stages already
    match WRF: ``flux_div_scalar`` writes nothing on the ring and the held
    boundary tendency takes its place.
    """
    sz = int(spec_zone)
    if sz <= 0:
        return
    tend[:, :sz, :] = 0
    tend[:, -sz:, :] = 0
    tend[:, sz:-sz, :sz] = 0
    tend[:, sz:-sz, -sz:] = 0


#: CuPy's own ``maximum`` ufunc carries exactly this guard, so the clamp arm
#: below has to resolve ``NAN`` the same way it does or a NaN carrier would
#: come out with a different payload.
_NAN_PREAMBLE = """
#ifndef NAN
#define NAN __int_as_float(0x7fffffff)
#endif
"""


@lru_cache(maxsize=None)
def _update_scalar_kernel(has_msf: bool, has_physics: bool, has_fixed: bool,
                          clamp: bool):
    """One fused coupled-scalar update kernel per branch combination.

    Every FP32 operation is spelled with an explicit round-to-nearest
    intrinsic AND the kernel is compiled with ``-fmad=false``, because the
    ufunc chain this replaces rounds to FP32 at every operator boundary while
    NVRTC would happily contract ``c1h*mu + c2h`` and ``chm0*q0 + dt*tend``
    into FMAs -- silently moving roughly 3% of the words.  CuPy appends
    ``-ftz=true`` after these options for this kernel and for the ufuncs
    alike, so the subnormal band matches as well; both halves are pinned by
    tests/test_moist.py::test_fused_scalar_update_is_bit_identical.

    Branch specialization rather than runtime flags keeps every launch free of
    dead loads.  A run visits at most a handful of the sixteen combinations
    and each pays one NVRTC compile at warmup.
    """
    params = ["T q0", "T tend", "raw T c1h", "raw T c2h",
              "raw T mu0", "raw T mu"]
    # 32-bit index arithmetic: a field big enough to overflow it would be
    # 8 GB of FP32 on its own, and CuPy's own indexer makes the same call.
    body = ["const int lev = static_cast<int>(i) / ncol;",
            "const int col = static_cast<int>(i) % ncol;",
            "T t = tend;"]
    if has_msf:
        params.append("raw T msft")
        body.append("t = __fmul_rn(t, msft[col]);")
    if has_physics:
        params.append("T physics")
        body.append("t = __fadd_rn(t, physics);")
    if has_fixed:
        params.append("T fixed")
        body.append("t = __fadd_rn(t, fixed);")
    params += ["T dt_eff", "int32 ncol"]
    body += [
        "const T chm0 = __fadd_rn(__fmul_rn(c1h[lev], mu0[col]), c2h[lev]);",
        "const T chm = __fadd_rn(__fmul_rn(c1h[lev], mu[col]), c2h[lev]);",
        "T v = __fmul_rn(chm0, q0);",
        "t = __fmul_rn(dt_eff, t);",
        "v = __fadd_rn(v, t);",
        "v = __fdiv_rn(v, chm);",
    ]
    if clamp:
        body.append("v = isnan(v) ? T(NAN) : T(max(v, T(0)));")
    body.append("q = v;")
    return _observed_elementwise(cp.ElementwiseKernel(
        ", ".join(params), "T q", "\n".join(body),
        "gpuwm_update_scalar", preamble=_NAN_PREAMBLE,
        options=("-fmad=false",)))


@_ad_seam('moist._update_scalar_in_place')
def _update_scalar_in_place(q, q0, tend, c1h, c2h, mu0, mu, dt_eff: float,
                            *, msft=None, physics=None, fixed=None,
                            clamp: bool) -> None:
    """Apply WRF's coupled scalar update in one pass over the field.

    Fuses what used to be up to eight full-size ufunc launches per species --
    ``tend *= msft``, ``tend += physics``, ``tend += fixed``, then
    ``multiply``/``multiply``/``add``/``divide``/``maximum`` -- plus the two
    (nz, ny, nx) column-mass temporaries ``chm0``/``chm`` the caller used to
    materialize per stage.  The kernel rebuilds both per element from the
    (nz,) coefficient rows and the FLAT (ny*nx,) column masses, deriving the
    level and the column ordinal from its linear index; the operation order
    and every FP32 rounding boundary are those of the ufunc chain, word for
    word.

    ``dt_eff*tend`` is deliberately not written back to ``tend``.  That store
    was dead: every reader of the shared ``moist_rq_t`` scratch -- each
    species iteration here and :func:`advance_tke_stage` -- re-zeros it first.
    """
    kern = _update_scalar_kernel(msft is not None, physics is not None,
                                 fixed is not None, clamp)
    args = [q0, tend, c1h, c2h, mu0, mu]
    for optional in (msft, physics, fixed):
        if optional is not None:
            args.append(optional)
    args += [DTYPE(dt_eff), np.int32(mu.size), q]
    kern(*args)


def _capture_advective_qv_forcing(state: DomainState, tend, mu0, *, cfg=None) -> None:
    """EXPORT the stage's pure advective qv rate as WRF ``RQVFTEN``.

    ``tend`` is the WRF-coupled advective tendency of qv carrying an extra
    ``1/msfty`` (``rk_update_scalar`` multiplies it back), so the
    uncoupled kg kg-1 s-1 rate is ``tend * msfty / (c1h*mu0 + c2h)`` with
    the TIME-T column mass -- the same reference mass
    :func:`woof.core.dycore.capture_advective_theta_forcing` divides by,
    which is what makes the exported pair one rate set rather than two.

    ``mu0`` is the (ny, nx) time-t column mass the caller already formed.
    A no-op on a state with no advective-forcing consumer.
    """
    if getattr(state, "rqvften", None) is None:
        return
    if getattr(cfg, "cu_physics", 0) == 16 or (
            WRF_EXACT and getattr(cfg, "cu_physics", 0) in (3, 6)):
        # WRF set_tend saves each RK stage, including the final PD stage.
        # phy_prep_part2 divides the last coupled value by carried MUTS.
        state.rqvften[...] = (tend * state.msft[None]
                             if state.has_msf else tend)
        return
    rate = tend / (state.c1h[:, None, None] * mu0[None]
                   + state.c2h[:, None, None])
    if state.has_msf:
        rate *= state.msft[None]
    state.rqvften[...] = rate


def _ieva_scalar(state, tend, q_old, implicit, mu0, mu, dt_eff) -> None:
    """``advect_s_implicit`` on one scalar's advective tendency, in place:
    ``mut_old`` the time-t mass, ``mut = mut_new`` the post-acoustic one."""
    from woof.core import ieva
    ieva.solve_scalar(state, tend, q_old, implicit[1], mu0, mu, dt_eff,
                      variant=getattr(implicit, "variant", "wrf_471"))


def _wrf_scalar_source(state: DomainState, name: str, physics_tendencies,
                       fixed_tendencies, out):
    """Strict mode: WRF's ``moist_tend`` for one species before the boundary.

    ``first_rk_step_part2`` starts it at zero and adds the physics
    tendency (update_phy_ten), then the km_opt mixing; rk_scalar_tend adds
    the sixth order on rk_step 1.  woof holds the mixing and the sixth
    order together as the species' fixed tendency.
    """
    out[...] = 0
    physics = (physics_tendencies.scalar_for(name)
               if physics_tendencies is not None else None)
    fixed = (fixed_tendencies.get(name)
             if fixed_tendencies is not None else None)
    if physics is not None:
        out += physics
    if fixed is not None:
        out += fixed
    return out


def _fold_wrf_pd_sources(q0, chm0, source, dt_eff: float, out):
    """WRF rk_update_scalar_pd's source fold, before PD advection."""
    out[...] = ((chm0 * q0) + (DTYPE(dt_eff) * source)) / chm0


def species_adv_opt(cfg, name: str) -> int:
    """The transport one microphysics species takes on the final RK stage.

    WRF moves its ``moist`` array by ``moist_adv_opt`` and its ``scalar``
    array (numbers, volumes, aerosol) by ``scalar_adv_opt``.  This port moved
    both by ``moist_adv_opt``, and a run that names only 0 and 1 still does,
    so no earlier run changes; a run that names the monotonic transport (2)
    or a WENO one (3, 4) for either array reads each array's own option.
    """
    moist, scalar = int(cfg.moist_adv_opt), int(cfg.scalar_adv_opt)
    if (not {2, *WENO_SCALAR_OPTIONS} & {moist, scalar}
            or name in WRF_MOIST_ARRAY_SPECIES or name == "qt"):
        return moist
    return scalar


def transport_option(state, cfg, name: str) -> int:
    """The ``*_adv_opt`` one transported scalar takes on the last RK stage.

    The TR17 tracers read ``tracer_adv_opt`` where a tracer option carries
    them and take the ordinary transport otherwise; ``qke_adv``, the EEPS
    pair and the lightning charges read ``scalar_adv_opt``; every other
    species is :func:`species_adv_opt`'s.
    """
    if name in TRACER_NAMES:
        return int(cfg.tracer_adv_opt) if cfg.tracer_opt == 2 or cfg.madwrf_opt == 2 else 0
    from woof.core.dyn_lightning import DYN_LIGHTNING_SCALARS
    if name == "qke_adv" or name in pbl_scalar_species(state) or name in DYN_LIGHTNING_SCALARS:
        return int(cfg.scalar_adv_opt)
    return species_adv_opt(cfg, name)


def _add_mono_tendency(state, cfg, q, q0, ru, rv, ww, mu, dt_eff, bufs, tend, *,
                       implicit, boundary_x: bool, boundary_y: bool) -> None:
    """ADD WRF ``advect_scalar_mono`` of ``q`` into ``tend`` (option 2).

    ``q0`` is the source-folded time-t scalar and ``ww`` the explicit
    vertical flux, as the positive-definite launchers take them, and the same
    six face buffers carry the fluxes (module_em.F:1282-1297).  WRF's own
    radiative-open edge blocks are inside the kernel, so
    :func:`add_open_pd_boundary_terms` is not added.  It is the call
    :func:`woof.core.chem_transport.advance_chem_stage` makes for
    ``chem_adv_opt = 2``; the two stages run one after the other, so they
    share its workspace.
    """
    from woof.core.chem_advect_mono import launch_mono_fluxes, launch_mono_renorm_apply
    from woof.core.chem_context import MONO_IMPLICIT_SLOT, MONO_SCRATCH_SLOTS
    nz, ny, nx = q.shape
    work = launch_mono_fluxes(
        q, q0, ru, rv, ww, mu, state, cfg.dx, cfg.dy, dt_eff, *bufs,
        msft=state.msft, has_msf=state.has_msf, open_x=boundary_x, open_y=boundary_y,
        rw_implicit=(state.scratch((nz + 1, ny, nx), MONO_IMPLICIT_SLOT)
                     if implicit is None else implicit[1]),
        boundary="open" if (cfg.open_x or cfg.open_y) else "specified",
        scratch=tuple(state.scratch((nz, ny, nx), slot) for slot in MONO_SCRATCH_SLOTS),
        v_order=vertical_orders(cfg)[0])
    launch_mono_renorm_apply(
        q0, state.mup0, *bufs, tend, state, cfg.dx, cfg.dy, dt_eff,
        msft=state.msft, has_msf=state.has_msf, open_x=boundary_x, open_y=boundary_y,
        workspace=work, mub=state.mub2d)


def _advance_species_wrf(state: DomainState, cfg: RunConfig, name: str, q, q0,
                         tend, held, *, ru, rv, ww, implicit, pd, bufs,
                         mu0, mu, mu0_row, mu_row, chm0, dt_eff: float,
                         final: bool, physics_tendencies, fixed_tendencies,
                         recompute: bool, apply_scalar_lbc,
                         export_advective_forcing: bool,
                         boundary_x: bool, boundary_y: bool,
                         mono: bool = False, weno: bool = False) -> None:
    """Strict mode: one species' RK-stage update in WRF's order.

    WRF holds ONE source tendency per species, ``moist_tend`` (physics,
    mixing, sixth order, then on rk_step 1 relax_bdy_scalar adding onto
    that sum and spec_bdy_scalar replacing the specified rows), and
    rk_update_scalar forms ``tendency = advect_tend*msfty + sc_tend``
    (advection only inside the specified ring) before the coupled update.
    On the final positive-definite stage rk_update_scalar_pd first folds
    it into the time-t scalar as ``((c1*muold+c2)*q + dt*sc)/(c1*muold+c2)``
    with the time-t mass on both sides, and the advection then runs on
    that scalar (module_em.F).  The default path adds the parts one by one
    in another grouping, which moved qv in 23719 of 80000 words at the
    end of the first RK stage (combo-sweep round 3, case p1).
    """
    nz, ny, nx = q0.shape
    boundary_forced = cfg.specified or cfg.nested
    if held is not None:
        source = held
    else:
        source = _wrf_scalar_source(state, name, physics_tendencies,
                                    fixed_tendencies,
                                    state.scratch((nz, ny, nx), "moist_sc_t"))
        if (cfg.nested or recompute) and apply_scalar_lbc is not None:
            apply_scalar_lbc(state, cfg, name, source, apply_relax=True,
                             source_field=q0)
    ww_explicit = ww if implicit is None else implicit[0]
    if pd:
        q0_eff = state.scratch((nz, ny, nx), "moist_pd_q0")
        _fold_wrf_pd_sources(q0, chm0, source, dt_eff, q0_eff)
        tend[...] = 0
        # advect_scalar_pd's mut is rk_scalar_tend's grid%muts, the
        # acoustic loop's MUT + MU'' (the ring its own carrier), not
        # mub + mu_2 after small_step_finish: 1674 interior words of the
        # final-stage qv advection differed by that rounding.
        from woof.state_serialization_contract import carried_wrf_muts
        muts = carried_wrf_muts(state)
        if mono:
            _add_mono_tendency(state, cfg, q, q0_eff, ru, rv, ww_explicit, mu, dt_eff,
                               bufs, tend, implicit=implicit, boundary_x=boundary_x,
                               boundary_y=boundary_y)
        else:
            launch_pd_fluxes(q, q0_eff, ru, rv, ww_explicit,
                             mu if muts is None else muts, state,
                             cfg.dx, cfg.dy, dt_eff, *bufs,
                             msft=state.msft, has_msf=state.has_msf,
                             open_x=boundary_x, open_y=boundary_y,
                             vorder=vertical_orders(cfg)[0], horder=scalar_horizontal_order(cfg),
                             weno=weno)
            launch_pd_renorm_apply(q0_eff, mu0, *bufs, tend=tend, coord=state,
                                   dx=cfg.dx, dy=cfg.dy, dt=dt_eff,
                                   msft=state.msft, has_msf=state.has_msf,
                                   open_x=boundary_x, open_y=boundary_y)
            if _open_pd_edges(cfg):
                add_open_pd_boundary_terms(q, q0_eff, ru, rv, tend, cfg.dx, cfg.dy,
                                           open_x=cfg.open_x, open_y=cfg.open_y)
        if implicit is not None:
            _ieva_scalar(state, tend, q0_eff, implicit, mu0, mu, dt_eff)
        if name == "qv" and WRF_EXACT and cfg.cu_physics in (3, 6, 16):
            _capture_advective_qv_forcing(state, tend, mu0, cfg=cfg)
        if boundary_forced:
            _exclude_specified_ring_advection(tend, cfg.spec_zone)
        _update_scalar_in_place(
            q, q0_eff, tend, state.c1h, state.c2h, mu0_row, mu_row, dt_eff,
            msft=(state.msft.reshape(-1) if state.has_msf else None),
            clamp=False)
        return
    tend[...] = 0
    launch_flux_div_scalar(q, ru, rv, ww_explicit, tend, state,
                           cfg.dx, cfg.dy, open_x=boundary_x,
                           open_y=boundary_y, msf=state.msft,
                           has_msf=state.has_msf, spec=boundary_forced,
                           vorder=vertical_orders(cfg)[0], horder=scalar_horizontal_order(cfg),
                           weno=weno)
    if implicit is not None:
        _ieva_scalar(state, tend, q0, implicit, mu0, mu, dt_eff)
    if name == "qv" and (export_advective_forcing or (WRF_EXACT and cfg.cu_physics in (3, 6, 16))):
        _capture_advective_qv_forcing(state, tend, mu0, cfg=cfg)
    if boundary_forced:
        # flux_div_scalar fills the specified ring; rk_update_scalar's
        # advection loop starts inside it (i_start = ids+spec_zone).
        _exclude_specified_ring_advection(tend, cfg.spec_zone)
    if state.has_msf:
        tend *= state.msft[None]
    tend += source
    # No clamp: rk_update_scalar keeps WRF's float32 residuals, which can
    # be a few 1e-13 below zero after the final stage (one qv word at the
    # first step of the round-3 pair).  The default path clamps them.
    _update_scalar_in_place(q, q0, tend, state.c1h, state.c2h, mu0_row,
                            mu_row, dt_eff, clamp=False)


def _fast_scalar_stage(state, cfg, name, q, q0, ru, rv, ww, mu0, mu, dt_eff, *,
                       final, implicit, held, recompute, boundary, export,
                       physics_tendencies, fixed_tendencies) -> bool:
    """GPUWM_DYCORE_FAST_ADVECTION=1's fused RK stage 1-2 update of one species.

    Experimental and opt-in (woof/core/dycore_fast.py): ``flux_div_scalar_shfl``
    in its update mode writes ``q`` from ``q0``, the flux divergence of ``q``
    and the species' physics and fixed tendencies, with no tendency array.
    Only for a species on a specified-boundary domain at fifth order that
    carries no lateral tendency of its own, outside the final stage (whose
    update clamps), without IEVA, and not qv (its advective forcing may be
    exported).  Returns False, having done nothing, everywhere else.
    """
    from woof.core.advection import VERTICAL_ADV_ORDERS
    nz, ny, nx = q.shape
    if (final or implicit is not None or name == "qv" or held is not None
            or recompute or cfg.nested or not boundary or export
            or scalar_horizontal_order(cfg) != 5
            # launch_flux_div_scalar's own guard for the shuffle kernel: a
            # domain narrower than the fifth-order stencil, or a vertical
            # order the kernel has no ladder for, keeps the ordinary route.
            or vertical_orders(cfg)[0] not in VERTICAL_ADV_ORDERS
            or nx < FIFTH_ORDER_STENCIL_AXIS or ny < FIFTH_ORDER_STENCIL_AXIS):
        return False
    from woof.core import dycore_fast
    if not dycore_fast.advection_enabled():
        return False
    from woof.core.advection import launch_flux_div_scalar_shfl
    # The stage's shared tendency slot: this species has no tendency array,
    # and every other consumer writes it before reading it.
    out = state.scratch((nz, ny, nx), "moist_rq_t")
    launch_flux_div_scalar_shfl(
        q, ru, rv, ww, out, state, cfg.dx, cfg.dy, msf=state.msft,
        has_msf=state.has_msf, vorder=vertical_orders(cfg)[0], mode=1, q_base=q0,
        phys=(physics_tendencies.scalar_for(name) if physics_tendencies is not None else None),
        fix=(fixed_tendencies.get(name) if fixed_tendencies is not None else None),
        mu0=mu0, mu=mu, dt_eff=dt_eff)
    q[...] = out
    return True


def _fast_pd_stage(state, cfg, name, q, q0_eff, ru, rv, ww, mu0, mu, dt_eff, bufs, *,
                   implicit, boundary_x, boundary_y, boundary_forced, weno=False) -> bool:
    """GPUWM_DYCORE_FAST_ADVECTION=1's last-stage positive-definite update of one species.

    Experimental and opt-in (woof/core/dycore_fast.py): ``pd_fluxes_fast``
    (then the ordinary semi-Lagrangian vertical correction at
    ``v_sca_adv_order = 5``), ``pd_scale_phlow_2d`` and ``pd_apply_divlow_2d``
    write ``q`` from ``q0_eff`` (sources already folded) with the spec-zone
    ring excluded and the update's clamp, as the ordinary flux, renorm, ring
    and update launches do, in other arithmetic.  On the implicit stage the
    limiter takes the explicit share of the mass flux and the implicit
    share's column solve then runs on ``q`` itself (``ieva.solve_updated``).
    Not with an exported qv forcing (it reads the tendency array this route
    never forms) or the earlier WRF implicit form, nor below fifth-order horizontal advection or on an open axis
    narrower than the fifth-order stencil, nor on radiative-open edges (its
    kernels carry no :func:`add_open_pd_boundary_terms`).  ``weno`` takes the
    same three kernels with WRF's WENO high-order fluxes, fifth order on both
    axes, and the upwind low-order flux on every vertical face, as
    :func:`launch_pd_fluxes` does.  Returns False, having done nothing,
    everywhere it does not apply.
    """
    nz, ny, nx = q.shape
    if implicit is not None:
        from woof.core import ieva
        if not ieva.solves_updated(implicit):
            return False
    if ((name == "qv" and cfg.cu_physics == 16)
            or _open_pd_edges(cfg)
            or (scalar_horizontal_order(cfg) != 5 and not weno)
            or (boundary_x and nx < FIFTH_ORDER_STENCIL_AXIS)
            or (boundary_y and ny < FIFTH_ORDER_STENCIL_AXIS)):
        return False
    from woof.core import dycore_fast
    if not dycore_fast.advection_enabled():
        return False
    fxl, fxc, fyl, fyc, fzl, fzc = bufs
    sc = state.scratch((nz, ny, nx), "pd_scale")
    divlow = state.scratch((nz, ny, nx), "pd_divlow")
    mut, mu_old = _mut2d(mu, ny, nx), _mut2d(mu0, ny, nx)
    c1h = cp.asarray(state.c1h, dtype=DTYPE)
    c2h = cp.asarray(state.c2h, dtype=DTYPE)
    rdnw = cp.asarray(state.rdnw, dtype=DTYPE)
    vorder = 5 if weno else vertical_orders(cfg)[0]
    flags = (np.int32(nz), np.int32(ny), np.int32(nx), np.int32(state.has_msf),
             np.int32(boundary_x), np.int32(boundary_y))
    fluxes = (q, q0_eff, ru, rv, ww, mut, c1h, c2h, rdnw,
              cp.asarray(state.fnm, dtype=DTYPE), cp.asarray(state.fnp, dtype=DTYPE),
              state.msft, DTYPE(cfg.dx), DTYPE(cfg.dy), DTYPE(dt_eff),
              fxl, fxc, fyl, fyc, fzl, fzc) + flags + (np.int32(vorder),)
    block = (32, 8, 1)
    dycore_fast.get_kernel("pd_advection_fast", "pd_fluxes_fast", weno=weno)(
        ((nx + 1 + 31) // 32, (ny + 1 + 7) // 8, nz + 1), block, fluxes)
    if vorder == 5 and not weno and not getattr(state, "stock_pd_vertical", False):
        get_kernel("pd_vertical_sl", "pd_vertical_sl")(
            ((nx + 1 + _TPB - 1) // _TPB, ny + 1, nz + 1), (_TPB, 1, 1), fluxes)
    grid = ((nx + 31) // 32, (ny + 7) // 8, nz)
    dx_inv, dy_inv = DTYPE(1.0 / cfg.dx), DTYPE(1.0 / cfg.dy)
    dycore_fast.get_kernel("pd_advection_fast", "pd_scale_phlow_2d", weno=weno)(
        grid, block,
        (q0_eff, mu_old, fxl, fxc, fyl, fyc, fzl, fzc, c1h, c2h, rdnw, state.msft,
         dx_inv, dy_inv, DTYPE(dt_eff), sc, divlow) + flags)
    dycore_fast.get_kernel("pd_advection_fast", "pd_apply_divlow_2d", weno=weno)(
        grid, block,
        (q0_eff, mu_old, mut, sc, divlow, fxc, fyc, fzc, c1h, c2h, rdnw, state.msft,
         dx_inv, dy_inv, DTYPE(dt_eff), q) + flags
        + (np.int32(cfg.spec_zone if boundary_forced else 0),))
    if implicit is not None:
        ieva.solve_updated(state, q, implicit[1], mut, dt_eff, ring=cfg.spec_zone if boundary_forced else 0)
    return True


@_ad_seam("moist.advance_scalars_stage")
def advance_scalars_stage(state: DomainState, cfg: RunConfig,
                          ru, rv, ww, dt_eff: float, final: bool,
                          apply_relax: bool = True,
                          physics_tendencies=None,
                          fixed_tendencies=None,
                          export_advective_forcing: bool = False,
                          implicit=None) -> None:
    """Advance qv/qc/qr one RK stage from their time-t copies (``*0``).

    Called by ``dycore.step`` after each stage's acoustic loop with that
    stage's acoustic time-averaged mass fluxes ru_m/rv_m/ww_m (WRF
    ``sumflux``; see the module docstring) as ``ru``/``rv``/``ww``.
    Each scalar advances in coupled form (WRF
    ``rk_update_scalar``): ``C(mu_t)*q_t + dt_eff*tend``, uncoupled by the
    post-acoustic stage mass ``C(mu_new)``.  On the final stage with
    ``cfg.moist_adv_opt == 1`` the tendency is the PD-limited one and the
    update clamps FP32 rounding residuals at zero (module docstring).

    Boundary routing: stages 1-2 use the open-aware ``flux_div_scalar``
    path (Task 11 prerequisite) like theta.  Under SPECIFIED BCs the
    final PD stage runs with WRF's specified bounds in pd_advection.cu
    (advect_scalar_pd, module_advect_em.F:7697-7715) -- the production
    the reference case path.  Radiative-OPEN domains run the same bounds plus WRF's
    own non-cb open radiation blocks (module_advect_em.F:7255-7330,
    :func:`add_open_pd_boundary_terms`).  On the PD final stage the
    accumulated stage-1 forward tendencies, physics tendencies, AND qv's
    held lateral spec+relax tendency are folded into the time-t scalar
    BEFORE the limiter (WRF
    rk_update_scalar_pd; ``_pd_fold_sources``) so the renormalization
    budget sees the sources.  The held qv LBC tendency is captured once
    per model step on the first stage from the time-t state (WRF
    moist_tend, solve_em.F:2255-2292) and enters every stage's update --
    relax rows additively, spec rows replacing the advective tendency;
    the spec rows are subsequently overwritten by
    ``apply_state_boundary_values`` exactly as in WRF.

    ``export_advective_forcing`` (the dycore passes ``istage == 0``) writes
    the qv half of the cumulus advective forcing pair, WRF's ``RQVFTEN``,
    from the untouched flux divergence -- see
    :func:`_capture_advective_qv_forcing`.  It is a SECOND hook site from
    theta's, not a duplicate: theta advects with the RK stage reference
    fluxes and qv with the acoustic time-averaged ones, so the two rates
    are captured where their own fluxes are.  The final PD stage cannot
    serve: its tendency is the advection of a source-folded scalar
    (``_pd_fold_sources``), which is no longer pure advection.

    ``implicit`` is ``rk_scalar_tend``'s IEVA split ``(wwE, wwI)`` of
    ``ww`` (``zadvect_implicit = 1``, last substep): every explicit
    operator, the PD limiter included, advects with ``wwE``, and each
    species' advective tendency is then replaced by its column solve
    against ``wwI`` from the time-t scalar the update starts from
    (``advect_s_implicit``, module_em.F:1346-1364), before the msf
    coupling, the lateral fold and the specified-ring exclusion.
    """
    ww_explicit = ww if implicit is None else implicit[0]
    nz, ny, nx = state.p.shape
    mu0 = state.mub2d + state.mup0                     # time-t column mass
    mu = state.mub2d + state.mup                       # post-acoustic mass
    # ARWEN_PLUS (woof/core/scalar_pack.py): every scalar of the stage, several to a launch.
    from woof.core import scalar_pack
    if scalar_pack.holds(state, cfg):
        forced = scalar_pack.advance(
            state, cfg, ru, rv, ww, mu0, mu, dt_eff, final=final, first=apply_relax,
            physics_tendencies=physics_tendencies, fixed_tendencies=fixed_tendencies,
            export=export_advective_forcing, implicit=implicit)
        if cfg.specified:
            _apply_specified_scalar_flow_boundaries(state, cfg, ru, rv, forced)
        return
    # Flat column rows for the fused update, which addresses a column by the
    # ordinal it derives from its linear index.
    mu0_row = mu0.reshape(-1)
    mu_row = mu.reshape(-1)
    msft_row = state.msft.reshape(-1)
    tend = state.scratch((nz, ny, nx), "moist_rq_t")
    boundary_forced = cfg.specified or cfg.nested
    boundary_x = cfg.open_x or boundary_forced
    boundary_y = cfg.open_y or boundary_forced
    # WRF advect_scalar_pd fully supports specified domains (dedicated
    # limiter bounds, module_advect_em.F:7697-7715), and the ratified
    # reference run's namelist runs moist_adv_opt=1 -- so the PD final stage is
    # ENABLED under specified BCs (the pre-fix routing forced the
    # unlimited-plus-clamp path there, manufacturing scalar mass).
    # Radiative-open domains run it too: WRF's advect_scalar_pd carries
    # its own non-cb open radiation blocks (module_advect_em.F:7255-7330),
    # added here by add_open_pd_boundary_terms.  Before 3.0.16 open domains
    # took the unlimited final stage plus the clamp, which manufactured
    # scalar mass wherever the unlimited stage undershot zero.
    # moist_adv_opt = 2 / scalar_adv_opt = 2: WRF's advect_scalar_mono on the
    # same stage after the same source fold (species_adv_opt).
    mono = final and cfg.moist_adv_opt == 2
    # Options 3 / 4 of an array: WRF's advect_scalar_weno, or
    # advect_scalar_wenopd after the same source fold as the
    # positive-definite transport.
    weno = final and cfg.moist_adv_opt in WENO_SCALAR_OPTIONS
    pd = final and cfg.moist_adv_opt in FOLDED_OPTIONS
    # WRF solve_em: "backward integration needs to advect only QV"
    # (DFI_BCK: num_3d_m = P_QV, no scalars).  The other species and scalars
    # keep their values through the digital filter's backward pass.
    backward = float(getattr(cfg, "dt", 0.0)) < 0
    from woof.core.dyn_lightning import DYN_LIGHTNING_SCALARS
    # Which option each species past the scheme's masses takes; ``folded``:
    # one of the stage's species is limited, so the stage needs the face
    # buffers and the time-t column mass its source fold divides by.
    extra_options = ({} if backward else
                     {name: transport_option(state, cfg, name) for name in extra_moist_species(state)})
    folded = final and bool(FOLDED_OPTIONS & {int(cfg.moist_adv_opt), *extra_options.values()})
    # The coupled update rebuilds both column masses per element, so the only
    # consumer left of a materialized ``chm0`` is the PD source fold; ``chm``
    # has none at all.
    chm0 = (state.c1h[:, None, None] * mu0[None] + state.c2h[:, None, None]
            if folded else None)
    # WRF captures qv's lateral spec+relax tendency ONCE per model step,
    # on RK step 1 from the time-t scalar (relax_bdy_scalar +
    # spec_bdy_scalar into moist_tend, solve_em.F:2255-2292, gated
    # im == P_QV), and moist_tend persists into EVERY stage's
    # rk_update_scalar and the final rk_update_scalar_pd fold
    # (module_em.F:1889-1893).  ``apply_relax`` marks the capture stage
    # (dycore passes istage == 0, where state.qv still holds time t).
    # Final-review MAJOR: the relax part previously reached only the
    # discarded stage-1 provisional estimate.
    held_lbc = {}
    # The supplied hydrometeor masses and their seeded numbers
    # (woof.boundary_fields, WRF have_bcs_moist / have_bcs_scalar).  Their
    # spec+relax tendency is WRF's same rk_step-1 capture, recomputed on
    # every stage from the time-t copy at the time-t mass (the nested
    # path's form), so no full-domain held array per species is kept.
    recomputed_lbc = frozenset()
    apply_scalar_lbc = None
    if boundary_forced and state.lateral_boundaries is not None:
        from woof.ingest.lateral_bc import (
            apply_state_scalar_lateral_boundary as apply_scalar_lbc,
        )
        if cfg.specified:
            # Capture each supplied external scalar once at RK stage 1.
            # Scalar tables have the same mass coupling as qv. WRF retains
            # scalar_tend through all three stages (solve_em.F:2803-2868).
            from woof.boundary_fields import potential_external_scalar_fields
            from woof.ingest.lateral_bc import _active_device_interval
            supplied = _active_device_interval(state, cfg)[0].fields
            for name in potential_external_scalar_fields(cfg):
                if name not in supplied or (backward and name != "qv"):
                    continue
                # Keep the finite slot inventory explicit for the allocation
                # census; each slot is priced and classified independently.
                if name == "qv":
                    held = state.scratch((nz, ny, nx), "lbc_qv_held")
                elif name == "nwfa":
                    held = state.scratch((nz, ny, nx), "lbc_nwfa_held")
                elif name == "nifa":
                    held = state.scratch((nz, ny, nx), "lbc_nifa_held")
                else:
                    raise KeyError(f"unregistered external scalar hold: {name}")
                held_lbc[name] = held
                if apply_relax:
                    if WRF_EXACT:
                        # WRF relaxes onto moist_tend, which already holds
                        # the species' physics and mixing, with grid%mut,
                        # the stage-start (time-t) mass: the capture runs
                        # after small_step_finish has moved state.mup.
                        _wrf_scalar_source(state, name, physics_tendencies,
                                           fixed_tendencies, held)
                        apply_scalar_lbc(state, cfg, name, held,
                                         apply_relax=True,
                                         source_field=getattr(state,
                                                              name + "0"))
                    else:
                        held[...] = 0
                        apply_scalar_lbc(state, cfg, name, held,
                                         apply_relax=True)
            from woof.boundary_fields import HELD_BOUNDARY_FIELDS
            from woof.ingest.lateral_bc import COUPLED_SCALAR_STATE_FIELDS
            from woof.boundary_fields import ring_scalar_names
            # Strict numerics: none (boundary_fields.vapour_only_ring); the
            # species then take flow_dep_bdy below, as wrf.exe gives them.
            recomputed_lbc = frozenset(ring_scalar_names(cfg, (
                name for name in supplied
                if name in COUPLED_SCALAR_STATE_FIELDS
                # Non-Chem EM always uses zero-inflow flow_dep_bdy for
                # root tracers, even when wrfbdy contains tracer arrays.
                and name not in TRACER_NAMES
                and name not in HELD_BOUNDARY_FIELDS)))
    if folded:
        bufs = (state.scratch((nz, ny, nx + 1), "pd_fxl"),
                state.scratch((nz, ny, nx + 1), "pd_fxc"),
                state.scratch((nz, ny + 1, nx), "pd_fyl"),
                state.scratch((nz, ny + 1, nx), "pd_fyc"),
                state.scratch((nz + 1, ny, nx), "pd_fzl"),
                state.scratch((nz + 1, ny, nx), "pd_fzc"))
    # GPUWM_OPEN_PD_FCT=1 (experimental, opt-in): the flux-corrected step of
    # woof/core/open_pd_fct.py in place of WRF's limiter and edge terms.
    open_fct = (folded and not {2, *WENO_SCALAR_OPTIONS} & {int(cfg.moist_adv_opt), *extra_options.values()}
                and implicit is None and _open_pd_edges(cfg) and open_pd_fct.enabled())
    for name in (("qv",) if getattr(state, "etanew_restart_state", None) is not None
                 else (name for name in (("qv",) if backward else getattr(state, "_scheme_base_fields", SPECIES)) if getattr(state, name, None) is not None)):
        q = getattr(state, name)
        q0 = getattr(state, name + "0")
        if WRF_EXACT:
            _advance_species_wrf(
                state, cfg, name, q, q0, tend, held_lbc.get(name), ru=ru,
                rv=rv, ww=ww, implicit=implicit, pd=pd, mono=mono, weno=weno,
                bufs=(bufs if pd else None), mu0=mu0, mu=mu,
                mu0_row=mu0_row, mu_row=mu_row, chm0=chm0, dt_eff=dt_eff,
                final=final, physics_tendencies=physics_tendencies,
                fixed_tendencies=fixed_tendencies,
                recompute=name in recomputed_lbc,
                apply_scalar_lbc=apply_scalar_lbc,
                export_advective_forcing=export_advective_forcing,
                boundary_x=boundary_x, boundary_y=boundary_y)
            continue
        # The zeroing lives on each consuming branch rather than the loop
        # prologue: on the positive-definite path the buffer is re-zeroed
        # below before any kernel reads it, so a prologue memset was ten
        # dead full-field writes per step on non-nested lanes.  Only the
        # nested lateral fold reads ``tend`` before that second zeroing.
        recompute = name in recomputed_lbc
        if pd:
            nested_held = None
            if (cfg.nested or recompute) and apply_scalar_lbc is not None:
                tend[...] = 0
                apply_scalar_lbc(state, cfg, name, tend, apply_relax=True,
                                 source_field=q0)
                nested_held = tend
            q0_eff = _pd_fold_sources(
                state, cfg, name, q0, chm0, dt_eff, physics_tendencies,
                fixed_tendency=(fixed_tendencies.get(name)
                                if fixed_tendencies is not None else None),
                lbc_held=(nested_held if nested_held is not None
                          else held_lbc.get(name)))
            # WRF module_em.F:1889-1894 folds sc_tend into the time-t
            # scalar and then clears it before advect_scalar_pd accumulates
            # the advective tendency.  Nested forcing aliases ``tend`` here,
            # so retaining it would consume B once in q0_eff and again as
            # msft*B in the final update.
            if open_fct and open_pd_fct.advance(
                    state, cfg, name, q, q0_eff, ru, rv, ww, mu0, mu, dt_eff,
                    bufs, horder=scalar_horizontal_order(cfg),
                    vorder=vertical_orders(cfg)[0]):
                continue
            if not mono and _fast_pd_stage(state, cfg, name, q, q0_eff, ru, rv, ww_explicit,
                              mu0, mu, dt_eff, bufs, implicit=implicit,
                              boundary_x=boundary_x, boundary_y=boundary_y,
                              boundary_forced=boundary_forced, weno=weno):
                continue
            tend[...] = 0
            if mono:
                _add_mono_tendency(state, cfg, q, q0_eff, ru, rv, ww_explicit, mu, dt_eff,
                                   bufs, tend, implicit=implicit, boundary_x=boundary_x,
                                   boundary_y=boundary_y)
            else:
                launch_pd_fluxes(q, q0_eff, ru, rv, ww_explicit, mu, state,
                                 cfg.dx, cfg.dy, dt_eff, *bufs,
                                 msft=state.msft, has_msf=state.has_msf,
                                 open_x=boundary_x, open_y=boundary_y,
                                 vorder=vertical_orders(cfg)[0], horder=scalar_horizontal_order(cfg),
                                 weno=weno)
                launch_pd_renorm_apply(q0_eff, mu0, *bufs, tend=tend,
                                       coord=state,
                                       dx=cfg.dx, dy=cfg.dy, dt=dt_eff,
                                       msft=state.msft, has_msf=state.has_msf,
                                       open_x=boundary_x, open_y=boundary_y)
                if _open_pd_edges(cfg):
                    add_open_pd_boundary_terms(q, q0_eff, ru, rv, tend, cfg.dx,
                                               cfg.dy, open_x=cfg.open_x,
                                               open_y=cfg.open_y)
            if implicit is not None:
                _ieva_scalar(state, tend, q0_eff, implicit, mu0, mu, dt_eff)
            if name == "qv" and cfg.cu_physics == 16:
                _capture_advective_qv_forcing(state, tend, mu0, cfg=cfg)
            if boundary_forced:
                _exclude_specified_ring_advection(tend, cfg.spec_zone)
            # ``msft`` carries WRF rk_update_scalar's
            # tendency = advect_tend*msfty, now inside the fused update.
            _update_scalar_in_place(
                q, q0_eff, tend, state.c1h, state.c2h, mu0_row, mu_row,
                dt_eff, msft=(msft_row if state.has_msf else None),
                clamp=True)
        else:
            if _fast_scalar_stage(state, cfg, name, q, q0, ru, rv, ww_explicit,
                                  mu0, mu, dt_eff, final=final, implicit=implicit,
                                  held=held_lbc.get(name), recompute=recompute,
                                  boundary=(boundary_forced and boundary_x and boundary_y),
                                  export=export_advective_forcing and name == "qv",
                                  physics_tendencies=physics_tendencies,
                                  fixed_tendencies=fixed_tendencies):
                continue
            # flux_div_scalar accumulates into ``tend`` and deliberately
            # writes nothing at specified-boundary cells, so this branch
            # must start from a clean buffer.
            tend[...] = 0
            launch_flux_div_scalar(q, ru, rv, ww_explicit, tend, state,
                                   cfg.dx, cfg.dy,
                                   open_x=boundary_x, open_y=boundary_y,
                                   msf=state.msft, has_msf=state.has_msf,
                                   spec=boundary_forced,
                                   vorder=vertical_orders(cfg)[0], horder=scalar_horizontal_order(cfg),
                                   weno=weno)
            if implicit is not None:
                _ieva_scalar(state, tend, q0, implicit, mu0, mu, dt_eff)
            if export_advective_forcing and name == "qv":
                # WRF RQVFTEN.  The window is exactly here: ``tend`` holds
                # the acoustic time-averaged flux divergence of qv and
                # nothing else -- the msft multiply, the lateral spec/relax
                # fold and the physics/fixed sources inside the fused
                # update all come after, and the shared ``moist_rq_t``
                # scratch is overwritten by qc on the very next iteration.
                # Uncoupled by the same time-t column mass the theta
                # export uses (dycore.capture_advective_theta_forcing), so
                # the pair is one consistent rate set.
                _capture_advective_qv_forcing(state, tend, mu0, cfg=cfg)
            held = held_lbc.get(name)
            # A lateral tendency landing in ``tend`` below would be scaled a
            # second time if the msf coupling waited for the fused update, so
            # those rows keep the standalone multiply.
            lbc_after_msf = (held is not None
                             or ((cfg.nested or recompute)
                                 and apply_scalar_lbc is not None))
            if state.has_msf and lbc_after_msf:  # WRF rk_update_scalar:
                tend *= state.msft[None]         # tendency=advect_tend*msfty
            if (cfg.nested or recompute) and apply_scalar_lbc is not None:
                # Relax rows add; spec rows REPLACE the advective tendency
                # (the kernel's spec_bdy_scalar), as the held path does.
                apply_scalar_lbc(state, cfg, name, tend, apply_relax=True,
                                 source_field=q0)
            if held is not None:
                # The held spec+relax tendency enters EVERY stage (WRF
                # rk_update_scalar adds moist_tend on every rk step over
                # the _spc bounds).  Relax rows add; spec rows REPLACE
                # the advective tendency (spec_bdy_scalar semantics --
                # the capture wrote the pure boundary tendency there).
                sz = cfg.spec_zone
                tend += held
                tend[:, :sz, :] = held[:, :sz, :]
                tend[:, ny - sz:, :] = held[:, ny - sz:, :]
                tend[:, sz:ny - sz, :sz] = held[:, sz:ny - sz, :sz]
                tend[:, sz:ny - sz, nx - sz:] = (
                    held[:, sz:ny - sz, nx - sz:])
            _update_scalar_in_place(
                q, q0, tend, state.c1h, state.c2h, mu0_row, mu_row, dt_eff,
                msft=(msft_row if state.has_msf and not lbc_after_msf
                      else None),
                physics=(physics_tendencies.scalar_for(name)
                         if physics_tendencies is not None else None),
                fixed=(fixed_tendencies.get(name)
                       if fixed_tendencies is not None else None),
                clamp=final)

    # () for a state with neither qi nor mp=95's qt.
    if extra_moist_species(state) and not backward:
        for name in extra_moist_species(state):
            option = extra_options[name]
            mono = final and option == 2
            weno = final and option in WENO_SCALAR_OPTIONS
            pd = final and option in FOLDED_OPTIONS
            q = getattr(state, name)
            q0 = getattr(state, name + "0")
            if WRF_EXACT:
                _advance_species_wrf(
                    state, cfg, name, q, q0, tend, held_lbc.get(name), ru=ru,
                    rv=rv, ww=ww, implicit=implicit, pd=pd, mono=mono, weno=weno,
                    bufs=(bufs if pd else None), mu0=mu0, mu=mu,
                    mu0_row=mu0_row, mu_row=mu_row, chm0=chm0, dt_eff=dt_eff,
                    final=final, physics_tendencies=physics_tendencies,
                    fixed_tendencies=fixed_tendencies,
                    recompute=name in recomputed_lbc,
                    apply_scalar_lbc=apply_scalar_lbc,
                    export_advective_forcing=export_advective_forcing,
                    boundary_x=boundary_x, boundary_y=boundary_y)
                continue
            # See the qv/qc/qr loop: zeroing moved onto the branches that
            # consume it, dropping the dead prologue memset on the pd path.
            recompute = name in recomputed_lbc
            if pd:
                nested_held = None
                if (cfg.nested or recompute) and apply_scalar_lbc is not None:
                    tend[...] = 0
                    apply_scalar_lbc(state, cfg, name, tend,
                                     apply_relax=True, source_field=q0)
                    nested_held = tend
                q0_eff = _pd_fold_sources(
                    state, cfg, name, q0, chm0, dt_eff,
                    physics_tendencies,
                    fixed_tendency=(fixed_tendencies.get(name)
                                    if fixed_tendencies is not None else None),
                    lbc_held=(nested_held if nested_held is not None
                              else held_lbc.get(name)))
                # See the qv/qc/qr loop above: WRF clears sc_tend after the
                # positive-definite source fold and before advection.
                if (open_fct and name not in TR17_NAMES
                        and name not in DYN_LIGHTNING_SCALARS
                        and open_pd_fct.advance(
                            state, cfg, name, q, q0_eff, ru, rv, ww, mu0, mu,
                            dt_eff, bufs, horder=scalar_horizontal_order(cfg),
                            vorder=vertical_orders(cfg)[0])):
                    continue
                # the fused limiter ends in the floor at zero, which these signed tracers do not take
                if (not mono and name not in TR17_NAMES and name not in DYN_LIGHTNING_SCALARS
                        and _fast_pd_stage(state, cfg, name, q, q0_eff, ru, rv, ww_explicit,
                                           mu0, mu, dt_eff, bufs, implicit=implicit,
                                           boundary_x=boundary_x, boundary_y=boundary_y,
                                           boundary_forced=boundary_forced, weno=weno)):
                    continue
                tend[...] = 0
                if mono:
                    _add_mono_tendency(state, cfg, q, q0_eff, ru, rv, ww_explicit, mu, dt_eff,
                                       bufs, tend, implicit=implicit, boundary_x=boundary_x,
                                       boundary_y=boundary_y)
                else:
                    launch_pd_fluxes(q, q0_eff, ru, rv, ww_explicit, mu, state,
                                     cfg.dx, cfg.dy, dt_eff, *bufs,
                                     msft=state.msft, has_msf=state.has_msf,
                                     open_x=boundary_x, open_y=boundary_y,
                                     vorder=vertical_orders(cfg)[0], horder=scalar_horizontal_order(cfg),
                                     weno=weno)
                    launch_pd_renorm_apply(q0_eff, mu0, *bufs, tend=tend,
                                           coord=state,
                                           dx=cfg.dx, dy=cfg.dy, dt=dt_eff,
                                           msft=state.msft,
                                           has_msf=state.has_msf,
                                           open_x=boundary_x, open_y=boundary_y)
                    if _open_pd_edges(cfg):
                        add_open_pd_boundary_terms(q, q0_eff, ru, rv, tend, cfg.dx,
                                                   cfg.dy, open_x=cfg.open_x,
                                                   open_y=cfg.open_y)
                if implicit is not None:
                    _ieva_scalar(state, tend, q0_eff, implicit, mu0, mu,
                                 dt_eff)
                if boundary_forced:
                    _exclude_specified_ring_advection(tend, cfg.spec_zone)
                _update_scalar_in_place(
                    q, q0_eff, tend, state.c1h, state.c2h, mu0_row, mu_row,
                    dt_eff,
                    msft=(msft_row if state.has_msf else None),
                    # Fast water-carrying MAD tracers use the same
                    # nonnegative rounding-residual floor as hydrometeors.
                    # The strict _advance_species_wrf path above retains
                    # native signed tracer words for exact replay.
                    clamp=(name not in TR17_NAMES
                           and name not in DYN_LIGHTNING_SCALARS))
            else:
                if _fast_scalar_stage(state, cfg, name, q, q0, ru, rv, ww_explicit,
                                      mu0, mu, dt_eff, final=final, implicit=implicit,
                                      held=held_lbc.get(name), recompute=recompute,
                                      boundary=(boundary_forced and boundary_x and boundary_y),
                                      export=False, physics_tendencies=physics_tendencies,
                                      fixed_tendencies=fixed_tendencies):
                    continue
                # flux_div_scalar accumulates; start from a clean buffer.
                tend[...] = 0
                launch_flux_div_scalar(q, ru, rv, ww_explicit, tend, state,
                                       cfg.dx, cfg.dy,
                                       open_x=boundary_x, open_y=boundary_y,
                                       msf=state.msft,
                                       has_msf=state.has_msf,
                                       spec=boundary_forced,
                                       vorder=vertical_orders(cfg)[0], horder=scalar_horizontal_order(cfg),
                                       weno=weno)
                if implicit is not None:
                    _ieva_scalar(state, tend, q0, implicit, mu0, mu, dt_eff)
                held = held_lbc.get(name)
                lbc_after_msf = (
                    held is not None
                    or ((cfg.nested or recompute)
                        and apply_scalar_lbc is not None))
                if state.has_msf and lbc_after_msf:
                    tend *= state.msft[None]
                if (cfg.nested or recompute) and apply_scalar_lbc is not None:
                    apply_scalar_lbc(state, cfg, name, tend,
                                     apply_relax=True, source_field=q0)
                if held is not None:
                    sz = cfg.spec_zone
                    tend += held
                    tend[:, :sz, :] = held[:, :sz, :]
                    tend[:, ny - sz:, :] = held[:, ny - sz:, :]
                    tend[:, sz:ny - sz, :sz] = held[:, sz:ny - sz, :sz]
                    tend[:, sz:ny - sz, nx - sz:] = (
                        held[:, sz:ny - sz, nx - sz:])
                _update_scalar_in_place(
                    q, q0, tend, state.c1h, state.c2h, mu0_row, mu_row,
                    dt_eff,
                    msft=(msft_row if state.has_msf and not lbc_after_msf
                          else None),
                    physics=(physics_tendencies.scalar_for(name)
                             if physics_tendencies is not None else None),
                    fixed=(fixed_tendencies.get(name)
                           if fixed_tendencies is not None else None),
                    clamp=(final and name not in TR17_NAMES
                           and name not in DYN_LIGHTNING_SCALARS))
    if cfg.specified and not backward:
        _apply_specified_scalar_flow_boundaries(
            state, cfg, ru, rv, {*held_lbc, *recomputed_lbc})


def _apply_specified_scalar_flow_boundaries(state, cfg, ru, rv, held_lbc):
    """WRF solve_em.F:2893-2930: QNN precedes the ordinary scalar branch.

    ``held_lbc`` names every scalar the boundary table specifies; those
    take no flow-dependent boundary (solve_em.F:2346 under
    have_bcs_moist, :2912-2917 under have_bcs_scalar).
    """
    from woof.core.nssl2_contract import nssl2_background_ccn_per_kg
    from woof.ingest.lateral_bc import apply_flow_dependent_boundaries

    species = moist_species(state)
    qnn_name = "nn" if (cfg.mp_physics in WDM_SCHEMES or cfg.mp_physics == 27) else "qnn"
    if qnn_name in species:
        # start_em.F:1750-1760 leaves WDM6's namelist ccn_conc intact but
        # replaces NSSL's grid value with nssl_cccn/1.225. NSSL's admitted
        # parameter identity pins that result to this FP32 concentration.
        inflow = (cfg.wdm6_ccn_conc if (cfg.mp_physics in WDM_SCHEMES or cfg.mp_physics == 27)
                  else nssl2_background_ccn_per_kg(cfg.nssl_cccn))
        apply_flow_dependent_boundaries(
            (getattr(state, qnn_name),), ru, rv, cfg.spec_zone,
            inflow_value=inflow)
    fields = tuple(getattr(state, name) for name in species
                   if name not in ("qv", qnn_name) and name not in held_lbc)
    # The CUDA ABI carries nine independent fields per launch. NSSL's
    # full scalar package is larger; retain adjacent Registry-order batches.
    for start in range(0, len(fields), 9):
        apply_flow_dependent_boundaries(
            fields[start:start + 9], ru, rv, cfg.spec_zone)


def init_moist_balanced(cfg: RunConfig, coord: VerticalCoord,
                        base: BaseState, qv_func,
                        thp_func=None) -> DomainState:
    """Discretely balanced moist at-rest state (+ optional theta bubble).

    Transcribed from WRF v4.6.1 ``module_initialize_ideal.F`` (the
    quarter_ss full-state construction, lines 1026-1063): with the DRY base
    state and mu' = 0 (vapor rides as a scalar on the unchanged dry-mass
    column), integrate the perturbation pressure DOWN the column by
    inverting the discrete moist w-equation buoyancy (``pg_buoy_w`` == 0
    exactly, row by row), invert the moist EOS ``alt = (Rd/p0) * theta *
    (1 + Rv/Rd*qv) * (p/p0)^(-cv/cp)`` for the dry specific volume, then
    integrate the perturbation geopotential UP with the discrete
    hydrostatic recurrence.  The theta perturbation does not enter the
    pressure construction (WRF adds its bubble without recomputing p), so
    one builder serves the at-rest and bubble cases; ``qv_func == 0``
    reduces to the dry rebalance exactly.

    ``qv_func(z) -> (nz,) or (nz, ny, nx)`` maps the base-state half-level
    heights to vapor mixing ratio; ``thp_func(x, z)`` is the
    ``init_theta_perturbation`` contract.  Flat base states only (the
    terrain moist init is a later-task concern); float64 throughout;
    qc = qr = 0.
    """
    from woof.core.diagnostics import update_diagnostics

    if not cfg.moist:
        raise ValueError("init_moist_balanced requires cfg.moist=True "
                         "(the state carries no qv arrays otherwise)")
    if base.terrain_z is not None:
        raise NotImplementedError(
            "init_moist_balanced supports flat base states only")
    nz, ny, nx = cfg.nz, cfg.ny, cfg.nx
    s = init_at_rest(cfg, coord, base)

    z = s.height_half()                                # (nz,)
    x = (np.arange(nx) + 0.5) * cfg.dx - 0.5 * nx * cfg.dx
    qv = np.asarray(qv_func(z), dtype=np.float64)
    qv3 = np.broadcast_to(qv[:, None, None] if qv.ndim == 1 else qv,
                          (nz, ny, nx))
    thp = (np.zeros((nz, ny, nx))
           if thp_func is None else np.asarray(thp_func(x, z), np.float64))
    th = np.asarray(base.thb, dtype=np.float64)[:, None, None] + thp

    mub = float(base.mub)
    mup = 0.0                                          # dry mass unchanged
    c1f, c2f = coord.c1f, coord.c2f
    c1h, c2h = coord.c1h, coord.c2h

    # Perturbation pressure down from the top: each row inverts the
    # discrete pg_buoy_w balance at the w level above (WRF qvf1/qvf2).
    p = np.zeros((nz, ny, nx))
    qvf1 = qv3[nz - 1]
    qvf2 = 1.0 / (1.0 + qvf1)
    qvf1 = qvf1 * qvf2
    p[nz - 1] = (-0.5 * (c1f[nz] * mup + qvf1 * (c1f[nz] * mub + c2f[nz]))
                 / coord.rdnw[nz - 1] / qvf2)
    for kk in range(nz - 2, -1, -1):
        kw = kk + 1                                    # w level above cell kk
        qvf1 = 0.5 * (qv3[kk] + qv3[kk + 1])
        qvf2 = 1.0 / (1.0 + qvf1)
        qvf1 = qvf1 * qvf2
        p[kk] = p[kk + 1] - (c1f[kw] * mup
                             + qvf1 * (c1f[kw] * mub + c2f[kw])) \
            / qvf2 / coord.rdn[kw]

    # Moist EOS inverted for the dry specific volume; then the discrete
    # hydrostatic recurrence for the perturbation geopotential.
    qvf = 1.0 + c.RVOVRD * qv3
    pb3 = np.asarray(base.pb, dtype=np.float64)[:, None, None]
    alt = (c.RD / c.P0) * th * qvf * ((p + pb3) / c.P0) ** (-c.CV / c.CP)
    al = alt - np.asarray(base.alb, dtype=np.float64)[:, None, None]
    php = np.zeros((nz + 1, ny, nx))
    for k in range(nz):
        php[k + 1] = php[k] - coord.dnw[k] * (
            ((c1h[k] * mub + c2h[k]) + c1h[k] * mup) * al[k]
            + (c1h[k] * mup) * base.alb[k])

    s.thp[...] = cp.asarray(thp, dtype=DTYPE)
    s.php[...] = cp.asarray(php, dtype=DTYPE)
    s.qv[...] = cp.asarray(qv3, dtype=DTYPE)
    if cfg.use_theta_m:
        base_theta = s.thb[:, None, None] if s.thb.ndim == 1 else s.thb
        s.thp[...] = ((base_theta + s.thp)
                      * (DTYPE(1.0) + DTYPE(c.RVOVRD) * s.qv) - base_theta)
        s.thp0[...] = s.thp
    # Idealized cases always use hypsometric_opt=1, regardless of namelist
    # setting (WRF share/input_wrf.F:1038); the php recurrence above is the
    # opt-1 discrete hydrostatic inversion, so the default key matches.
    update_diagnostics(s)
    return s


@_ad_seam('moist.advance_tke_stage')
def advance_tke_stage(state: DomainState, cfg: RunConfig,
                      ru, rv, ww, dt_eff: float, final: bool,
                      fixed_tendency=None, implicit=None) -> None:
    """Advance km_opt=2/5 prognostic TKE one RK stage from ``tke0``.

    WRF advects tke through ``rk_scalar_tend``/``rk_update_scalar[_pd]``
    exactly like a moist scalar (solve_em.F:2362-2399, PD update at
    :2100-2119 under tke_adv_opt=1), with the once-per-step forward
    source (tke_rhs + self-diffusion, held in ``smag_rtke``) folded on
    every stage. Only km_opt=2 folds it into the final PD budget; WRF's
    km_opt=5 adds the held source after that transport budget.

    Two WRF steps follow every ``rk_update_scalar`` pass, in this order
    (solve_em.F:2432-2451):

    * ``bound_tke`` (module_em.F:2490-2520) clamps the carrier into
      ``[0, tke_upper_bound]`` over the whole mass grid -- on EVERY domain
      including doubly periodic ones, and on EVERY RK stage, not just the
      final one.  It replaces the plain zero clamp the moist rows use.
    * ``flow_dep_bdy`` (module_bc.F:2335-2456) fills the specified zone of
      a ``specified``/``nested`` domain from the flow direction: zero on
      inflow, zero-gradient from the first interior row/column on outflow.
      That is the WHOLE lateral-boundary treatment WRF gives TKE -- the
      Registry row (EM_COMMON:312) has no ``b`` flag, so no wrfbdy stream
      carries TKE and there is no spec/relax forcing to apply, and no
      ``i``/``f`` flag, so nests neither inherit nor feed it back.
      Radiative-open domains get no extra arm in WRF either: the open
      radiation lives in the advection operator and in ``set_physical_bc3d``,
      both already routed through ``launch_flux_div_scalar``'s ``open_x``/
      ``open_y`` and the diffusion tendencies' open-strip zeroing.

    ``tke_adv_opt`` picks the last stage as the moist rows' options do
    (solve_em.F:2105, module_em.F rk_scalar_tend): 1 the positive-definite
    transport, 4 the same limiter on WENO fluxes, both after the source fold,
    and 3 plain WENO, whose source joins the update as on the stages before.

    ``implicit`` is the substep's IEVA split, as in
    :func:`advance_scalars_stage` (WRF's tke call of ``rk_scalar_tend``).
    """
    if implicit is not None:
        ww = implicit[0]
    nz, ny, nx = state.p.shape
    c1h = state.c1h[:, None, None]
    c2h = state.c2h[:, None, None]
    mu0 = state.mub2d + state.mup0
    mu = state.mub2d + state.mup
    chm0 = c1h * mu0[None] + c2h
    chm = c1h * mu[None] + c2h
    tend = state.scratch((nz, ny, nx), "moist_rq_t")
    boundary_x = cfg.open_x or cfg.specified or cfg.nested
    boundary_y = cfg.open_y or cfg.specified or cfg.nested
    q = state.tke
    q0 = state.tke0
    option = int(getattr(cfg, "tke_adv_opt", 1))
    if option not in (1, *WENO_SCALAR_OPTIONS):
        raise ValueError(f"tke_adv_opt = {option}: the TKE transport carries WRF's positive-definite (1), "
                         "WENO (3) and positive-definite WENO (4) last stages")
    weno = final and option in WENO_SCALAR_OPTIONS
    pd = final and option in FOLDED_OPTIONS
    tend[...] = 0
    if pd:
        bufs = (state.scratch((nz, ny, nx + 1), "pd_fxl"),
                state.scratch((nz, ny, nx + 1), "pd_fxc"),
                state.scratch((nz, ny + 1, nx), "pd_fyl"),
                state.scratch((nz, ny + 1, nx), "pd_fyc"),
                state.scratch((nz + 1, ny, nx), "pd_fzl"),
                state.scratch((nz + 1, ny, nx), "pd_fzc"))
        # solve_em.F:2100 folds TKE sources before PD transport only for
        # km_opt=2. SMS-3DTKE keeps its source in rk_update_scalar instead.
        if cfg.km_opt == 5:
            q0_eff = q0
        elif WRF_EXACT:
            # rk_update_scalar_pd retains the coupled multiply and divide.
            # q0 + dt*source/chm0 loses that rounding once TKE is nonzero.
            q0_eff = state.scratch((nz, ny, nx), "moist_pd_q0")
            source = DTYPE(0) if fixed_tendency is None else fixed_tendency
            q0_eff[...] = (chm0 * q0 + DTYPE(dt_eff) * source) / chm0
        else:
            q0_eff = _pd_fold_sources(
                state, cfg, "tke", q0, chm0, dt_eff, None,
                fixed_tendency=fixed_tendency)
        pd_mu = mu
        if WRF_EXACT:
            # rk_scalar_tend consumes the acoustic MUTS carrier, whose
            # rounding can differ from mub + the finished mu perturbation.
            from woof.core.dycore import WRF_MUTS_SLOT
            muts = state.existing_scratch(WRF_MUTS_SLOT)
            if muts is not None:
                pd_mu = muts
        launch_pd_fluxes(q, q0_eff, ru, rv, ww, pd_mu, state,
                         cfg.dx, cfg.dy, dt_eff, *bufs,
                         msft=state.msft, has_msf=state.has_msf,
                         open_x=boundary_x, open_y=boundary_y,
                         vorder=vertical_orders(cfg)[0], horder=scalar_horizontal_order(cfg),
                         weno=weno)
        launch_pd_renorm_apply(q0_eff, mu0, *bufs, tend=tend,
                               coord=state,
                               dx=cfg.dx, dy=cfg.dy, dt=dt_eff,
                               msft=state.msft, has_msf=state.has_msf,
                               open_x=boundary_x, open_y=boundary_y)
        if _open_pd_edges(cfg):
            add_open_pd_boundary_terms(q, q0_eff, ru, rv, tend, cfg.dx, cfg.dy,
                                       open_x=cfg.open_x, open_y=cfg.open_y)
        if implicit is not None:
            _ieva_scalar(state, tend, q0_eff, implicit, mu0, mu, dt_eff)
        if state.has_msf:
            tend *= state.msft[None]
        # The source has either moved into q0_eff (km=2) or remains held
        # for the update below (km=5). This is pure advective divergence.
        _tke_budget_transport(state, cfg, tend, final=final)
        if cfg.km_opt == 5 and fixed_tendency is not None:
            tend += fixed_tendency
        q[...] = (chm0 * q0_eff + dt_eff * tend) / chm
    else:
        launch_flux_div_scalar(q, ru, rv, ww, tend, state,
                               cfg.dx, cfg.dy,
                               open_x=boundary_x, open_y=boundary_y,
                               msf=state.msft, has_msf=state.has_msf,
                               spec=(cfg.specified or cfg.nested),
                               vorder=vertical_orders(cfg)[0], horder=scalar_horizontal_order(cfg),
                               weno=weno)
        if implicit is not None:
            _ieva_scalar(state, tend, q0, implicit, mu0, mu, dt_eff)
        if state.has_msf:
            tend *= state.msft[None]
        _tke_budget_transport(state, cfg, tend, final=final)
        if fixed_tendency is not None:
            tend += fixed_tendency
        q[...] = (chm0 * q0 + dt_eff * tend) / chm

    # WRF bound_tke (module_em.F:2490-2520), called after EVERY
    # rk_update_scalar pass on EVERY domain (solve_em.F:2434-2440) over the
    # whole mass grid -- kts..kte-1 with kte = kpe = kde, i.e. every mass
    # level.  It subsumes the zero clamp the moist rows apply on the final
    # stage and adds the ceiling those rows have no analogue for.
    if final:
        raw = tke_budget.raw_carrier(state, cfg)
        if raw is not None:
            raw[...] = q
    # Resolved from module globals at call time, so a mutation control can
    # replace exactly this step (tests/test_tke_budget.py).
    bound_tke(q, cfg.tke_upper_bound)
    if WRF_EXACT and cfg.km_opt == 2:
        # WRF's MAX(tke, 0.) publishes positive zero after the PD update.
        cp.copyto(q, DTYPE(0), where=q == DTYPE(0))

    # WRF flow_dep_bdy (module_bc.F:2335-2456): the entire lateral-boundary
    # treatment TKE gets, applied every stage after the bound.  Nothing
    # forces it from a parent or a wrfbdy file -- the Registry row
    # (EM_COMMON:312) carries neither a ``b`` nor an ``i`` flag.
    if cfg.specified or cfg.nested:
        from woof.ingest import lateral_bc
        lateral_bc.apply_flow_dependent_boundaries(
            (q,), ru, rv, cfg.spec_zone)


@_ad_seam('moist.bound_tke')
def bound_tke(tke, upper_bound: float) -> None:
    """WRF ``bound_tke`` (dyn_em/module_em.F:2490-2520), in place.

    ``tke = min(tke_upper_bound, max(tke, 0))`` over the whole mass grid.
    Its own named function so a mutation control can remove exactly this
    step and nothing else.
    """
    cp.clip(tke, 0.0, DTYPE(upper_bound), out=tke)


def _tke_budget_transport(state, cfg, tend, *, final: bool) -> None:
    """File the final stage's advective tendency as the transport term.

    Only the final RK stage advances the carrier from ``tke0`` to the new
    step value, so it is the only stage whose tendency belongs in a
    per-step budget; stages 1-2 produce discarded provisional estimates.
    """
    if not final:
        return
    slot = tke_budget.term(state, cfg, "transport")
    if slot is not None:
        slot[...] = tend


def pbl_scalar_species(state: DomainState) -> tuple[str, ...]:
    """Directly updated EEPS scalars whose RK base follows the PBL call."""
    from woof.core.pbl_scalar_inventory import PBL_TRANSPORTED_SCALARS
    return tuple(name for names in PBL_TRANSPORTED_SCALARS.values()
                 for name in names if getattr(state, name, None) is not None)
