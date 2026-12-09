"""The 3.0.12 reach of the regional fast physics switches, and the default sources they leave alone.

WOOF_REGIONAL_FAST_LIBM (and so GPUWM_FWD_SPEED) now also composes the fast forms of the MYNN,
WSM6, P3, Grell-Freitas and Tiedtke units from kernels/fast/*.diff (MYNN through the
loader's fast-libm hook, the others in woof.core.physics_fast and P3's own loader, so the shared
loader's bytes are unchanged) and makes the binary64 intermediates of MYNN, YSU and Noah binary32;
GPUWM_RRTMG_FAST composes RRTMGP's.  WOOF_THOMPSON_F32 now also covers the aerosol-aware scheme.
WOOF_FWD_SPEED_ALL turns every switch of docs/regional-fast.md on.

THE BREAKAGE THIS PREVENTS
--------------------------
* A default or strict forecast compiling a fast form: with the switches unset, and under strict
  numerics, no touched unit's composed source holds a fast define, a fast kernel or a binary32
  intermediate, and the ordinary files on disk are not the fast forms.
* A fast unit half composed after an edit to its ordinary file: every hunk of every fast diff
  matches exactly one place in today's ordinary file, and a moved anchor raises by name (a
  silent miss is how one YSU rewrite of an earlier form matched nothing: its anchor had two
  spaces more than the source).
* The fast diffs not shipping: the wheel's package data for woof.core.kernels names them.
* GPUWM_FWD_SPEED users getting binary32 Thompson: WOOF_THOMPSON_F32 stays its own switch.
* The umbrella reaching a strict proof run, or a part the user set to 0: it is refused by name
  under strict numerics, and ``0`` on a switch keeps that part off under it.
"""
from __future__ import annotations

import tomllib
from pathlib import Path

import pytest

import woof.wrf_exact as exact
from woof.core import kernels, physics_fast
from woof.core import regional_speed as rs

REPO = Path(__file__).resolve().parents[1]
KDIR = Path(kernels.__file__).resolve().parent

#: Unit -> text only its fast form holds.
FAST_MARKERS = {
    "gf": "GF_FAST_MATH",
    "mynn_pbl": "MYNN_FAST_MATH",
    "mynn_dmp_sibling": "MYNN_FAST_MATH",
    "tiedtke": "TIEDTKE_FAST_MATH",
    "wsm6": "wsm6_column_fast_dtptr",
    "rrtmgp_rte": "RRTMGP_FAST_MATH",
    "rrtmgp_mcica": "rrtmgp_mcica_maxran_bits",
}

_ENVS = (rs.MASTER_ENV, *rs.ALL_SUBSWITCH_ENVS, rs.ALL_FAST_ENV, rs.LES_FAST_LIBM_ENV,
         "WOOF_THOMPSON_F32", "WOOF_THOMPSON_FAST_POW", "GPUWM_RRTMG_FAST",
         "GPUWM_DYCORE_FAST_ACOUSTIC", "GPUWM_DYCORE_FAST_ADVECTION",
         "GPUWM_DYCORE_FAST_DEFORMATION", "GPUWM_WRF_EXACT")


def _clear(monkeypatch, mode="fast"):
    from woof import numerics
    monkeypatch.setattr(numerics, "_mode", None)
    for var in _ENVS:
        monkeypatch.delenv(var, raising=False)
    # Inside one of ArWen's own doors (regional_speed.arwen_door_scope), where the defaults apply.
    monkeypatch.setenv(rs.FAST_DEFAULTS_ENV, "1")
    if mode is None:
        monkeypatch.delenv("GPUWM_NUMERICS", raising=False)
    else:
        monkeypatch.setenv("GPUWM_NUMERICS", mode)
    monkeypatch.setattr(exact, "ENABLED", False)


# --- the fast diffs ------------------------------------------------------------------------


@pytest.mark.parametrize("file_name", sorted(rs.FAST_DIFF_UNITS))
def test_every_hunk_matches_one_place_in_todays_ordinary_file(file_name):
    ordinary = (KDIR / file_name).read_text(encoding="utf-8")
    diff = (KDIR / "fast" / rs.FAST_DIFF_UNITS[file_name]).read_text(encoding="utf-8")
    hunks = rs.parse_fast_diff(diff)
    assert hunks
    for n, (old, new) in enumerate(hunks, 1):
        assert ordinary.count(old) == 1, (file_name, n)
        assert old != new
    fast = rs.apply_fast_diff(file_name, ordinary)
    assert fast != ordinary
    # The diff only adds: every ordinary line survives (inside an #else branch when replaced).
    assert len(fast.splitlines()) > len(ordinary.splitlines())


def test_a_moved_anchor_is_refused_by_name():
    ordinary = (KDIR / "gf.cu").read_text(encoding="utf-8")
    old, _ = rs.parse_fast_diff((KDIR / "fast" / "gf.cu.diff").read_text(encoding="utf-8"))[0]
    # The hunk's last character before its final newline edited (as an edit to gf.cu would).
    edited = old[:-2] + ("X" if old[-2] != "X" else "Y") + old[-1]
    moved = ordinary.replace(old, edited, 1)
    assert moved != ordinary
    with pytest.raises(RuntimeError, match=r"fast hunk 1 of gf\.cu matches 0 places"):
        rs.apply_fast_diff("gf.cu", moved)


def test_the_fast_diffs_ship_in_the_wheel():
    data = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))
    patterns = data["tool"]["setuptools"]["package-data"]["woof.core.kernels"]
    assert "fast/*.diff" in patterns
    on_disk = sorted(p.name for p in (KDIR / "fast").glob("*.diff"))
    assert on_disk == sorted(rs.FAST_DIFF_UNITS.values())


def test_no_ordinary_file_on_disk_is_a_fast_form():
    for file_name in rs.FAST_DIFF_UNITS:
        text = (KDIR / file_name).read_text(encoding="utf-8")
        for marker in FAST_MARKERS.values():
            assert marker not in text, (file_name, marker)


# --- default, strict and fast composition ----------------------------------------------------


@pytest.mark.parametrize("strict", [False, True])
def test_default_and_strict_sources_hold_no_fast_form(monkeypatch, strict):
    _clear(monkeypatch, mode="strict" if strict else None)
    monkeypatch.setattr(exact, "ENABLED", strict)
    for unit, marker in FAST_MARKERS.items():
        source = kernels.module_source(unit)
        assert marker not in source, unit
    for unit in ("ysu", "noah", "mynn_pbl"):
        assert "#define AD_WIDE float" not in kernels.module_source(unit), unit
    from woof.core import p3_device
    assert "P3_FAST_F32" not in p3_device.p3_source()


def test_fast_libm_composes_every_fast_form(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setenv(rs.FAST_LIBM_ENV, "1")
    for unit, (_files, switch) in physics_fast.FAST_UNITS.items():
        source = physics_fast.unit_source(unit)
        assert FAST_MARKERS[unit] in source, unit
        # The shared loader composes the ordinary unit (fast libm aside) whatever the switch.
        assert FAST_MARKERS[unit] not in kernels.module_source(unit), unit
    for unit in ("mynn_pbl", "mynn_dmp_sibling"):
        assert FAST_MARKERS[unit] in kernels.module_source(unit), unit
        assert kernels._manifest_module_key(f"m:{unit}", unit).endswith(":fwd_speed_libm"), unit
    mynn = kernels.module_source("mynn_pbl")
    assert "#define AD_WIDE float" in mynn
    assert "real mynn_glibc_atanf(real x) { return atanf(x); }" in mynn
    v61 = kernels.module_source("mynn_pbl_v61")
    assert "#define MYNN_V61_FIXES 1" in v61 and "MYNN_FAST_MATH" in v61
    for unit in ("ysu", "noah"):
        source = kernels.module_source(unit)
        start = source.index("#ifndef AD_WIDE")
        assert source.index("#define AD_WIDE float") < start, unit
        # The unit's own block is skipped, so every macro it defines must be defined before it:
        # an undefined AD_NARROW is how the first form of this define failed to compile.
        ahead = source[:start]
        for line in source[start:source.index("#endif", start)].splitlines():
            if line.startswith("#define "):
                macro = line.split()[1].split("(")[0]
                assert f"#define {macro}" in ahead, (unit, macro)
    assert "return expf(x);" in physics_fast.unit_source("tiedtke")   # the support header
    from woof.core import p3_device
    fast = p3_device.p3_source(fast=True)
    assert "P3_FAST_F32" in fast and fast != p3_device.p3_source()
    with pytest.raises(ValueError, match="exclusive"):
        p3_device.p3_source(fast=True, native_gnu239=True)


def test_the_ordinary_v61_unit_holds_no_fast_marker(monkeypatch):
    _clear(monkeypatch)
    assert "MYNN_V61_FIXES" not in kernels.module_source("mynn_pbl_v61")


def test_morrison_has_no_fast_form():
    # woof/core/morrison.py and kernels/morrison.cu are frozen for mp=10
    # (tests/test_morrison_aero.py pins their bytes) and the shared loader is sealed, so no
    # route lays a fast form over Morrison: it keeps the fast libm words it had before.
    assert "morrison.cu" not in rs.FAST_DIFF_UNITS
    assert "morrison" not in physics_fast.FAST_UNITS
    assert "morrison" in rs.FAST_LIBM_MODULES


def test_the_new_units_take_fast_libm_and_kf_is_not_listed():
    for unit in ("kf_old", "tiedtke", "ntiedtke", "dudhia_sw", "rrtmg_legacy_solar",
                 "nest_microphysics"):
        assert unit in rs.FAST_LIBM_MODULES, unit
    # kernels/kf.cu compiles on kf.py's own route: the name would reach nothing.
    assert "kf" not in rs.FAST_LIBM_MODULES


def test_only_the_fast_wsm6_build_contracts(monkeypatch):
    _clear(monkeypatch)
    assert "--fmad=false" in kernels.module_options("wsm6")
    assert "--fmad=false" not in physics_fast._options("wsm6")
    for unit in ("gf", "tiedtke"):
        assert physics_fast._options(unit) == tuple(kernels.module_options(unit)), unit


# --- switches ----------------------------------------------------------------------------------


def test_umbrella_unset_reads_only_the_fast_defaults(monkeypatch):
    from woof import numerics
    from woof.core import dycore_fast, rrtmg_fast, thompson_f32, thompson_fast_pow
    _clear(monkeypatch, mode=None)
    assert rs.requested_by("WOOF_THOMPSON_F32") is None
    # 3.0.13: inside ArWen's doors, unset, the five fast numerics defaults are on and nothing else.
    assert thompson_fast_pow.enabled() and rrtmg_fast.enabled() and dycore_fast.acoustic_enabled()
    assert not (thompson_f32.enabled() or rrtmg_fast.enabled(rrtmgp=True) or dycore_fast.slow_enabled()
                or rs.fast_libm_enabled() or rs.les_fast_libm_enabled())
    assert numerics._mode is None
    monkeypatch.setenv(rs.FAST_DEFAULTS_ENV, "0")
    assert not (thompson_f32.enabled() or thompson_fast_pow.enabled() or rrtmg_fast.enabled()
                or dycore_fast.acoustic_enabled() or rs.fast_libm_enabled()
                or rs.les_fast_libm_enabled())
    assert numerics._mode is None


def test_umbrella_turns_every_experimental_switch_on(monkeypatch):
    from woof.core import dycore_fast, rrtmg_fast, thompson_f32, thompson_fast_pow
    _clear(monkeypatch)
    monkeypatch.setenv(rs.ALL_FAST_ENV, "1")
    assert all(rs.active_summary().values())
    assert rs.les_fast_libm_enabled()
    assert thompson_f32.enabled() and thompson_fast_pow.enabled() and rrtmg_fast.enabled()
    assert (dycore_fast.acoustic_enabled() and dycore_fast.advection_enabled()
            and dycore_fast.deformation_enabled())
    assert dycore_fast.requested(dycore_fast.ADVECTION_ENV)


def test_zero_keeps_a_part_off_under_the_umbrella(monkeypatch):
    from woof.core import rrtmg_fast, thompson_f32
    _clear(monkeypatch)
    monkeypatch.setenv(rs.ALL_FAST_ENV, "1")
    monkeypatch.setenv("WOOF_THOMPSON_F32", "0")
    monkeypatch.setenv("GPUWM_RRTMG_FAST", "off")
    monkeypatch.setenv(rs.FAST_LIBM_ENV, "0")
    assert not thompson_f32.enabled() and not rrtmg_fast.enabled()
    assert not rs.fast_libm_enabled()
    assert rs.dycore_fast_enabled()


def test_fwd_speed_alone_does_not_turn_on_binary32_thompson(monkeypatch):
    from woof.core import thompson_f32
    _clear(monkeypatch)
    monkeypatch.setenv(rs.MASTER_ENV, "1")
    assert rs.fast_libm_enabled()
    assert not thompson_f32.enabled()


@pytest.mark.parametrize("how", ["strict", "wrf_exact"])
def test_umbrella_refused_by_name_under_strict(monkeypatch, how):
    from woof.core import rrtmg_fast, thompson_f32
    _clear(monkeypatch, mode="strict" if how == "strict" else None)
    if how == "wrf_exact":
        monkeypatch.setenv("GPUWM_WRF_EXACT", "1")
    monkeypatch.setenv(rs.ALL_FAST_ENV, "1")
    for enabled in (rs.fast_libm_enabled, rs.les_fast_libm_enabled, thompson_f32.enabled,
                    rrtmg_fast.enabled):  # noqa: B023
        with pytest.raises(ValueError, match="WOOF_FWD_SPEED_ALL=1 is refused under strict"):
            enabled()


def test_aerosol_snow_graupel_column_fallout_is_default_on():
    from woof.core import thompson_aerosol_sed as sed
    assert sed.LEVEL_PARALLEL_FALLOUT is False


def test_mynn_driver_has_no_dead_delt_column_staged_branch():
    src = (Path(__file__).resolve().parents[1] / "woof" / "core" / "mynn_pbl_gpu.py").read_text(encoding="utf-8")
    assert "_delt_column_staged" not in src
