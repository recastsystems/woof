"""EXPERIMENTAL opt-in, off by default: a continuous ice-number entry for Thompson.

A departure from WRF v4.6.1.  ``module_mp_thompson.F`` :1855-1858 gives cloud ice
that arrives with mass but no number (``ni*rho <= R2 = 1e-6 m^-3``) 5-micron
crystals (up to 999 per litre), while ice that arrives with any number above R2,
however small, keeps it and the 300-micron clamp (:1865-1869) then gives it the
fewest crystals that mass allows.  Between "no number" and "a number of 1e-5 per
cubic metre" the crystal count therefore jumps by up to the factor (300/5)**3, and
with it every rate that reads the count (deposition, ice autoconversion, snow and
rain collecting ice, the rain frozen by that collection, the ice fall speed).

Advection leaves ice numbers of that size (0 or 1e-6..1e-2 per kg where ice mass
is present) as rounding residues, so ANY change to the forecast state, a 1e-7
relative perturbation or one flipped bit, decides in some cells which side of R2
they land on.  Measured on the 21 May 2024 Iowa 3 km case (200 x 200 x 49, dt
15 s): about ten such cells in the first step freeze up to 2 g/kg of rain into
graupel in one member and not in the other, so the response to a perturbation
stops shrinking below a relative size of about 1e-4.

With ``[physics_params] values = {"thompson.ice_entry_blend" = 1.0}`` the entry
number is instead a continuous function of the tracked number ``N``: for ``N``
below the 300-micron number ``n300`` of the cell's ice mass it goes linearly from
WRF's own 5-micron value ``n5`` at ``N = 0`` to ``n300`` at ``N = n300``; above
``n300`` it is WRF's.  Cells with no number are therefore unchanged; cells whose
tracked number is a residue far below what their mass implies are treated as
nearly no number instead of as a few giant crystals.  Values between 0 and 1 mix
WRF's number and the continuous one (and keep that fraction of the jump).

This is a source transformation of the ``thompson``, ``thompson_aerosol_cold`` and
``thompson_aerosol_sed`` CUDA units, applied only when the set is active
(``woof.physics_params.edit_kernel_source``); with no set each unit's source
string, and so every default kernel, is untouched.  It acts on the default kernels
of classic Thompson (mp_physics=8) and of aerosol-aware Thompson (mp_physics=28,
both its WRF v4.6.1 and its WRF 3.9 NOAA fork generation, whose seed crystal is
25 microns and ceiling 499 per litre).  Routes whose code it does not edit refuse
the set: strict mode (GPUWM_WRF_EXACT=1, WRF's own transcription), the WRF 4.4
classic column generation, and hail-aware mp=38 (check_schemes: no mp_physics 8
or 28 domain).
"""

from __future__ import annotations

PARAMETER = "thompson.ice_entry_blend"

#: The helper the rewritten sites call, put in front of the unit.
HELPER = r"""
// gpuwm opt-in thompson.ice_entry_blend (EXPERIMENTAL, a departure from WRF
// v4.6.1 :1855-1858 and the WRF 3.9 fork :1814-1817): the entry ice number as a
// continuous function of the tracked number (gpuwm/core/thompson_smooth_entry.py).
// seed_lambda and cap are the scheme's own no-number crystal (4/D) and ceiling.
static __device__ __forceinline__ float thompson_smooth_ice_entry(
        float tracked, float prefix, float blend, double seed_lambda, float cap)
{
    const double l300 = 4.0 / 300.0e-6;
    const float seeded = fminf(cap, (float)((double)prefix
        * (seed_lambda * seed_lambda * seed_lambda)));
    const float n300 = (float)((double)prefix * (l300 * l300 * l300));
    const float floored = fmaxf(1.0e-6f, tracked);
    const float wrf = floored <= 1.0e-6f ? seeded : floored;
    const float t = fmaxf(0.0f, tracked);
    if (!(t < n300) || !(n300 < seeded)) return wrf;
    const float smooth = seeded + (n300 - seeded) * (t / n300);
    const float wrf_effective = floored <= 1.0e-6f ? seeded : n300;
    return wrf_effective + blend * (smooth - wrf_effective);
}
"""

#: (unit, anchor, count, replacement template) per site.  ``{blend}`` is the
#: set's value as a C float literal.
_V461_ENTRY = ("        if (ice_number <= 1.0e-6f) {\n"
"            const double lambda5 = 4.0 / 5.0e-6;\n"
"            ice_number = fminf(999.0e3f,\n"
"                __fdiv_rn((1.0f / 6.0f) * ice_mass, am_i)\n"
"                * (float)(lambda5 * lambda5 * lambda5));\n"
"        }\n")
_V461_BLEND = ("        ice_number = thompson_smooth_ice_entry(ni[idx] * rho,\n"
"            __fdiv_rn((1.0f / 6.0f) * ice_mass, am_i), {blend}, 4.0 / 5.0e-6, 999.0e3f);\n")
_FORK_ENTRY = ("#if defined(THOMPSON_AA_WRF39)\n"
"        // fork :1814-1817: 25 micron crystals, at most 499.D3.\n"
"        if (ice_number <= 1.0e-6f) {\n"
"            const double lambda25 = 4.0 / THOMPSON_AA_WRF39_NI_SEED_D;\n"
"            ice_number = fminf(THOMPSON_AA_WRF39_NI_MAX,\n"
"                __fdiv_rn(0.16666667163372040f * ice_mass, am_i)\n"
"                * (float)(lambda25 * lambda25 * lambda25));\n"
"        }\n"
"#elif defined(THOMPSON_AA_HAIL)\n")
_FORK_BLEND = ("#if defined(THOMPSON_AA_WRF39)\n"
"        ice_number = thompson_smooth_ice_entry(ni[idx] * rho,\n"
"            __fdiv_rn(0.16666667163372040f * ice_mass, am_i), {blend},\n"
"            4.0 / THOMPSON_AA_WRF39_NI_SEED_D, THOMPSON_AA_WRF39_NI_MAX);\n"
"#elif defined(THOMPSON_AA_HAIL)\n")
SITES = (
    # Classic cold source network entry (thompson_frozen_vapor_*network: the
    # deposition, autoconversion and snow/rain-collect-ice rates read it).
    ("thompson", _V461_ENTRY, 1, _V461_BLEND),
    # Classic ice fallout entry (column and level-parallel kernels).
    ("thompson",
     "            float nn = fmaxf(1.0e-6f, ni[idx] * state_rho);\n"
"            if (nn <= 1.0e-6f) {\n"
"                const double lambda = 4.0 / 5.0e-6;\n"
"                const float prefix = __fdiv_rn(oig2 * ri, am_i);\n"
"                nn = fminf(999.0e3f,\n"
"                           (float)((double)prefix * pow(lambda, 3.0)));\n"
"            }\n",
     2,
     "            float nn = thompson_smooth_ice_entry(ni[idx] * state_rho,\n"
"                __fdiv_rn(oig2 * ri, am_i), {blend}, 4.0 / 5.0e-6, 999.0e3f);\n"),
    # Aerosol-aware (mp_physics=28) cold network: the WRF v4.6.1 arm and the
    # WRF 3.9 NOAA fork arm.  The hail-aware arm (mp_physics=38) is not edited
    # and check_schemes refuses a set with no mp_physics 8 or 28 domain.
    ("thompson_aerosol_cold", "#else\n" + _V461_ENTRY + "#endif\n", 1,
     "#else\n" + _V461_BLEND + "#endif\n"),
    ("thompson_aerosol_cold", _FORK_ENTRY, 1, _FORK_BLEND),
    # The WRF 3.9 fork's own ice fallout entry (thompson_aa_wrf39_ice_sediment_impl).
    ("thompson_aerosol_sed",
     "            float nn = fmaxf(1.0e-6f, ni[idx] * ice_state_rho);\n"
"            if (nn <= 1.0e-6f) {\n"
"                const double lambda = 4.0 / 5.0e-6;\n"
"                const float prefix = __fdiv_rn(oig2 * ri, am_i);\n"
"                nn = fminf(THOMPSON_AA_WRF39_NI_MAX,\n"
"                           (float)((double)prefix * thompson_aa_pow(lambda, 3.0)));\n"
"            }\n",
     1,
     "            float nn = thompson_smooth_ice_entry(ni[idx] * ice_state_rho,\n"
"                __fdiv_rn(oig2 * ri, am_i), {blend}, 4.0 / 5.0e-6,\n"
"                THOMPSON_AA_WRF39_NI_MAX);\n"),
)
UNITS = frozenset(unit for unit, *_ in SITES)


def transform(module: str, text: str, value: float) -> str:
    """``module``'s unit with every one of its sites rewritten for blend ``value``."""
    from woof.physics_params import PhysicsParamsError, c_float_literal
    if module not in UNITS:
        return text
    blend = c_float_literal(value)
    for unit, anchor, count, template in SITES:
        if unit != module:
            continue
        found = text.count(anchor)
        if found != count:
            raise PhysicsParamsError(
                f"{PARAMETER}: {unit}.cu holds {found} copies of an ice-entry "
                f"site, {count} expected; the kernel changed and the blend would "
                "not reach every site that reads the entry number")
        text = text.replace(anchor, template.format(blend=blend))
    return HELPER + text


def refuse_in_strict_mode(route: str = "GPUWM_WRF_EXACT=1 runs WRF's own "
                          "transcription (thompson_classic)") -> None:
    """A route other than the default kernels it edits would never apply the set."""
    from woof import physics_params as pp
    pset = pp.active()
    if pset is not None and PARAMETER in pset.changed():
        raise pp.PhysicsParamsError(
            f"{PARAMETER} is a departure from WRF v4.6.1 on the default "
            f"Thompson kernels (mp_physics 8 and 28); {route}, which it does not edit, so the run "
            "would be stamped with a set that never acted.")
