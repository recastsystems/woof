"""TEMPO as GFS v17 runs it (RunConfig tempo_profile = "gfs_v17"; woof.core.tempo_profile).

The column itself is proven word for word against ccpp-physics mp_tempo_run built unchanged
(tools/tempo_ref/gfs; 4,042 real 60 km columns, strict numerics, 0 ULP).  These host-side tests hold
what that proof rests on: the GFS-constant parameter records, the driver's inner-step rule, the
scalar set and the word's refusals.
"""
import math

import pytest

#: The 27 TEMPO parameter records that differ under the GFS physical constants, as the Fortran
#: (mp_tempo_init, ccpp-physics 8b1a00854f, TEMPO a62e2d66, hail-aware off) dumped them, float.hex.
FORTRAN_GFS_RECORDS = {
    'pi': ['0x1.921fb54442d18p+1'],
    'lsub': ['0x1.59e5600000000p+21'],
    'rdry': ['0x1.1f0cccccccccdp+8'],
    'roverrv': ['0x1.3e75ee94fef23p-1'],
    'r': ['0x1.1f0cccccccccdp+8'],
    'rho_not': ['0x1.2f3cc62992183p+0'],
    'rho_not0': ['0x1.4ad31a4390880p+0'],
    'cp': ['0x1.f64cccccccccdp+9'],
    'r_uni': ['0x1.0a102795703f3p+3'],
    'am_i': ['0x1.d200beba70197p+8'],
    'am_r': ['0x1.05cca4adc62b1p+9'],
    'am_g': ['0x1.a2e1077c7044fp+4', '0x1.a2e1077c7044fp+5', '0x1.a2e1077c7044fp+6', '0x1.3a28c59d5433bp+7', '0x1.a2e1077c7044fp+7', '0x1.05cca4adc62b1p+8', '0x1.3a28c59d5433bp+8', '0x1.6e84e68ce23c4p+8', '0x1.a2e1077c7044fp+8'],
    'lfus': ['0x1.45c3000000000p+18'],
    'olfus': ['0x1.925afe2dfd9cap-19'],
    'ar_volume': ['0x1.2dd58a7783dedp-54'],
    'd0i': ['0x1.b0ccbd5555f78p-17'],
    'xm0g': ['0x1.348a719315934p-26'],
    'oamg': ['0x1.38e94e446d4f8p-5', '0x1.38e94e446d4f8p-6', '0x1.38e94e446d4f8p-7', '0x1.a1371305e714bp-8', '0x1.38e94e446d4f8p-8', '0x1.f4a87d3a487f4p-9', '0x1.a1371305e714bp-9', '0x1.659cebbbeaa41p-9', '0x1.38e94e446d4f8p-9'],
    'ocmg': ['0x1.58dc590a245a4p-2', '0x1.11b75552bd5cep-2', '0x1.b27f4ee51a36bp-3', '0x1.7b917f761d002p-3', '0x1.58dc590a245a4p-3', '0x1.4023edb87f8a7p-3', '0x1.2d437b49760f5p-3', '0x1.1e2cb1bd48e3dp-3', '0x1.11b75552bd5cep-3'],
    't1_qr_qc': ['0x1.6567be93d3834p+14'],
    't1_qr_qi': ['0x1.6567be93d3834p+14'],
    't2_qr_qi': ['0x1.56a872438be96p+30'],
    't1_qs_qc': ['0x1.f6a7a2955385ep+4'],
    't1_qs_qi': ['0x1.f6a7a2955385ep+4'],
    't1_qs_me': ['0x1.461f1be7ccc79p-18'],
    't2_qs_me': ['0x1.20252c25ede42p-17'],
    't1_qg_me': ['0x1.0fc497412aa65p-16']
}


def test_gfs_host_constant_records_match_the_fortran_dump():
    from woof.core import tempo_runtime as tr
    from woof.tempo_assets import ensure_tempo_tables
    layout = tr.blob_layout((tr.kernel_dir("v3.2.5") / "tempo_common.cuh").read_text())
    root = ensure_tempo_tables()
    plain = tr.build_blob(root, hailaware=False, version="v3.2.5")
    gfs = tr.build_blob(root, hailaware=False, version="v3.2.5", host_constants="gfs")
    offset, o = {}, 0
    for name, n in layout:
        offset[name] = (o, n)
        o += n
    changed = {name for name, (o, n) in offset.items()
               if (plain[o:o + n].view("i8") != gfs[o:o + n].view("i8")).any()}
    assert changed == set(FORTRAN_GFS_RECORDS)
    for name, words in FORTRAN_GFS_RECORDS.items():
        o, n = offset[name]
        assert [float(x).hex() for x in gfs[o:o + n]] == words, name


def test_unknown_host_constants_are_refused():
    from woof.core import tempo_runtime as tr
    with pytest.raises(ValueError, match="host_constants"):
        tr.build_blob("/nonexistent", hailaware=False, version="v3.2.5", host_constants="ecmwf")


@pytest.mark.parametrize("dtp, inner, calls, seconds", [
    (360.0, 300.0, 1, 360.0),   # NOAA's 60 km case: nint(1.2) = 1
    (150.0, 300.0, 1, 300.0),   # the driver raises dt to dt_inner (mp_tempo.F90:497)
    (720.0, 300.0, 2, 360.0),
    (600.0, 300.0, 2, 300.0),
    (450.0, 300.0, 2, 300.0),   # nint(1.5) = 2, halves away from zero
    (360.0, 0.0, 1, 360.0),     # 0: dt_inner = the model step (GFS workflow with sedi_semi)
    (90.0, 0.0, 1, 90.0),
])
def test_gfs_inner_step_rule(dtp, inner, calls, seconds):
    from types import SimpleNamespace
    from woof.core.tempo_profile import gfs_inner_steps
    assert gfs_inner_steps(dtp, SimpleNamespace(tempo_inner_seconds=inner)) == (calls, seconds)


def test_profile_word_and_refusals():
    from dataclasses import replace
    from woof.config import RunConfig, validate_run_config
    base = RunConfig(nx=8, ny=8, nz=10, dx=12000.0, dy=12000.0, ztop=20000.0, dt=60.0, run_seconds=60.0, moist=True,
                     mp_physics=900, tempo_profile="gfs_v17")
    validate_run_config(base)
    with pytest.raises(ValueError, match="tempo_profile must be one of"):
        validate_run_config(replace(base, tempo_profile="gfs_v16"))
    with pytest.raises(ValueError, match="does not execute TEMPO"):
        validate_run_config(replace(base, mp_physics=8))
    with pytest.raises(ValueError, match="tempo_sedi_semi"):
        validate_run_config(replace(base, tempo_sedi_semi=1))
    with pytest.raises(ValueError, match="tempo_version"):
        validate_run_config(replace(base, tempo_version="v3.0.3"))


def test_gfs_v17_scalar_set():
    from woof.core.tempo_profile import GFS_V17_ABSENT, GFS_V17_SPECIES
    from woof.microphysics_schemes import TEMPO
    full = ("qv", "qc", "qr") + TEMPO.ice_mass_species + TEMPO.moment_species + TEMPO.aerosol_species
    assert set(full) - set(GFS_V17_ABSENT) == set(GFS_V17_SPECIES)
    assert set(GFS_V17_SPECIES) == {"qv", "qc", "qr", "qi", "qs", "qg", "ni", "nr"}
