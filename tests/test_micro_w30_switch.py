"""WOOF_MICRO_W30 (experimental, opt-in): the wave-30 microphysics rewrite composed in memory.

Breakage these tests catch: the switch leaking into a default forecast (default sources must
carry none of the rewrite), a diff that no longer matches its ordinary file being applied half
way (it must refuse by name), the strict/WRF-exact routes taking it, and the diffs being left
out of the wheel.
"""
from __future__ import annotations

import tomllib
from pathlib import Path

import pytest

from woof.core import micro_w30, thompson_closed
from woof.core.kernels import module_source

ROOT = Path(__file__).resolve().parents[1]
KERNELS = ROOT / "woof" / "core" / "kernels"
#: a line only the rewrite carries, per unit
MARKERS = {
    "thompson": "const double bdt=(double)dt/rho;",
    "thompson_aerosol_cold": "const double bdt=",
    "thompson_aerosol_warm": "const double bdt=",
}
#: a line only the w30 sedimentation rewrite carries (on top of the closed limiter)
W30_ONLY = "nr_initial[k]=b_number[k]/((double)density[k]*dz[IDX3(k,j,i)]);"


def _fast(monkeypatch, value=None):
    from woof import numerics
    monkeypatch.setattr(numerics, "_mode", None)
    monkeypatch.delenv("GPUWM_WRF_EXACT", raising=False)
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    monkeypatch.delenv("WOOF_FAST_DEFAULTS", raising=False)
    monkeypatch.delenv(thompson_closed.ENV, raising=False)
    if value is None:
        monkeypatch.delenv(micro_w30.ENV, raising=False)
    else:
        monkeypatch.setenv(micro_w30.ENV, value)


def _ordinary(name: str) -> Path:
    return KERNELS / ("tempo325/" + name if name.startswith("tempo") else name)


@pytest.mark.parametrize("name", sorted(set(micro_w30.DIFF_UNITS) | set(thompson_closed.DIFF_UNITS)))
def test_every_diff_applies_to_its_ordinary_file(name):
    text = _ordinary(name).read_text(encoding="utf-8")
    closed = thompson_closed.patched(name, text)
    out = micro_w30.patched(name, closed)
    assert out != text
    if name in thompson_closed.DIFF_UNITS:
        assert closed != text


def test_a_moved_anchor_is_refused_by_name():
    text = _ordinary("thompson.cu").read_text(encoding="utf-8")
    lines = text.splitlines(keepends=True)
    diff = (KERNELS / "w30" / "thompson.cu.diff").read_text(encoding="utf-8")
    first_old = int(diff.split("\n@@ -", 1)[1].split(",", 1)[0])
    lines.insert(max(0, first_old - 2), "// moved\n")
    with pytest.raises(RuntimeError, match="hunk 1 of thompson.cu"):
        micro_w30.patched("thompson.cu", "".join(lines))
    diff = (KERNELS / "closed" / "thompson.cu.diff").read_text(encoding="utf-8")
    first_old = int(diff.split("\n@@ -", 1)[1].split(",", 1)[0])
    lines = text.splitlines(keepends=True)
    lines.insert(max(0, first_old - 2), "// moved\n")
    with pytest.raises(RuntimeError, match="WOOF_THOMPSON_CLOSED: hunk 1 of thompson.cu.*kernels/closed/"):
        thompson_closed.patched("thompson.cu", "".join(lines))


@pytest.mark.parametrize("name", sorted(MARKERS))
def test_default_sources_carry_none_of_it(monkeypatch, name):
    _fast(monkeypatch)
    assert MARKERS[name] not in module_source(name)
    _fast(monkeypatch, "1")
    assert MARKERS[name] in module_source(name)


@pytest.mark.parametrize("name", sorted(MARKERS))
def test_closed_limiter_is_the_door_default_of_fast_numerics_only(monkeypatch, name):
    _fast(monkeypatch)
    monkeypatch.delenv(thompson_closed.ENV, raising=False)
    monkeypatch.delenv("WOOF_FAST_DEFAULTS", raising=False)
    assert MARKERS[name] not in module_source(name)      # outside ArWen's doors: WRF's limiter
    monkeypatch.setenv("WOOF_FAST_DEFAULTS", "1")       # a forecast door, fast numerics
    assert MARKERS[name] in module_source(name)
    monkeypatch.setenv("WOOF_FAST_DEFAULTS", "0")       # still inside a door: a defect fix stays on
    assert MARKERS[name] in module_source(name)
    monkeypatch.setenv(thompson_closed.ENV, "0")
    assert MARKERS[name] not in module_source(name)
    monkeypatch.delenv(thompson_closed.ENV)
    monkeypatch.setenv("WOOF_FAST_DEFAULTS", "1")
    from woof import numerics
    monkeypatch.setattr(numerics, "_mode", None)         # a strict run is its own process
    monkeypatch.setenv("GPUWM_NUMERICS", "strict")
    assert thompson_closed.enabled() is False            # strict keeps WRF word for word
    monkeypatch.setenv(thompson_closed.ENV, "1")
    with pytest.raises(ValueError, match="refused under strict numerics"):
        thompson_closed.enabled()



def test_the_adjoint_tape_records_the_limiter_the_forecast_runs(monkeypatch):
    """Breakage this prevents (3.0.16 cut): the closed limiter was turned off while the regional adjoint's tape was
    attached, so the forward the adjoint recorded was not the forecast the same run gives without it, and its G1
    gate failed for every Thompson case (storm32-radstep, 6 steps: 354,737 bytes).  The tape now sees the same
    Thompson source, and the derivative handlers take the twin of that limiter; the transported-ice-number fix, which
    has no derivative, still stays off under a tape."""
    from woof.core import regional_speed
    pytest.importorskip("cupy")
    from woof.ad.regional.families.thompson_mp import handlers
    _fast(monkeypatch)
    monkeypatch.setenv("WOOF_FAST_DEFAULTS", "1")
    plain = module_source("thompson")
    assert MARKERS["thompson"] in plain and handlers._form() == "closed"
    assert thompson_closed.default_fix_holds() is True
    monkeypatch.setattr(regional_speed, "_adjoint_attached", lambda: True)
    assert module_source("thompson") == plain                   # the same forward with the tape attached
    assert thompson_closed.enabled() is True and handlers._form() == "closed"
    assert thompson_closed.default_fix_holds() is False          # no derivative: off under a tape
    monkeypatch.setenv(thompson_closed.ENV, "0")
    assert MARKERS["thompson"] not in module_source("thompson") and handlers._form() == "wrf"
    monkeypatch.delenv(thompson_closed.ENV)
    monkeypatch.setenv(micro_w30.ENV, "1")
    with pytest.raises(RuntimeError, match="WOOF_MICRO_W30=1.*no derivative"):
        handlers._form()

def test_w30_sits_on_the_closed_form(monkeypatch):
    _fast(monkeypatch)
    monkeypatch.setenv("WOOF_FAST_DEFAULTS", "1")
    closed = module_source("thompson")
    assert W30_ONLY not in closed
    _fast(monkeypatch, "1")
    monkeypatch.setenv(thompson_closed.ENV, "0")
    w30 = module_source("thompson")
    assert MARKERS["thompson"] in w30 and W30_ONLY in w30


def test_the_aerosol_schemes_say_they_do_not_read_the_rewrite(monkeypatch, capsys):
    """mp_physics 28 with the switch on gave the default run's forecast bit for bit and its history
    named the switch as if it had run."""
    from woof.core import regional_speed as rs
    monkeypatch.setattr(rs, "_NOT_READ", {})
    _fast(monkeypatch)
    monkeypatch.setenv("WOOF_FAST_DEFAULTS", "1")
    units = ("thompson_aerosol_cold", "thompson_aerosol_warm")
    default = [module_source(name) for name in units]
    assert rs._NOT_READ == {} and capsys.readouterr().err == ""
    monkeypatch.setenv(micro_w30.ENV, "1")
    assert [module_source(name) for name in units] == default
    assert "28 and 38" in rs._NOT_READ[micro_w30.ENV]
    assert "note: WOOF_MICRO_W30=1 is not read by this run" in capsys.readouterr().err


def test_tempo_headers_are_patched_only_in_a_copy(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    ordinary = KERNELS / "tempo325"
    before = (ordinary / "tempo_column.cuh").read_bytes()
    patched = micro_w30.tempo_directory(ordinary)
    assert patched != ordinary and tmp_path in patched.parents
    assert (ordinary / "tempo_column.cuh").read_bytes() == before
    assert "tempo_initial_ni" in (patched / "tempo_processes.cuh").read_text(encoding="utf-8")
    assert "tempo_initial_ni" not in (ordinary / "tempo_processes.cuh").read_text(encoding="utf-8")
    assert micro_w30.tempo_directory(ordinary) == patched
    # every header a TEMPO unit includes by "../" stands beside the copy: a missing one stopped the
    # opt-in at its first kernel build, twice (binary64's, then binary32's)
    import re
    core = ROOT / "woof" / "core"
    wanted = set()
    for path in (*ordinary.glob("*.cuh"), *core.glob("tempo*.py")):
        wanted |= set(re.findall(r'#include "\.\./([^"/]+)"', path.read_text(encoding="utf-8")))
    assert wanted == set(micro_w30.SHARED_HEADERS)
    for name in wanted:
        assert (patched.parent / name).read_bytes() == (KERNELS / name).read_bytes()


@pytest.mark.parametrize("moments", ["upstream", "mass"])
@pytest.mark.parametrize("column", ["tempo_fast", "tempo_mixed"])
def test_tempo_in_binary32_and_mixed_is_composed_from_the_copy(monkeypatch, tmp_path, column, moments):
    """THE BREAKAGE THIS PREVENTS (21 Dec 2026): the rule for a cloud frozen whole (tempo_fast.taken_whole) looked for two
    lines this switch rewrites, and TEMPO refused to start in 32 bits and in the mixed column with WOOF_MICRO_W30=1."""
    import importlib
    import re
    from woof.core import tempo_runtime
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    _fast(monkeypatch, "1")
    compose = importlib.import_module(f"woof.core.{column}").kernel_source
    with micro_w30.tempo_headers("v3.2.5"):
        text = compose(tempo_runtime.kernel_dir("v3.2.5"), moments)
    assert text.count("qi1d[k]+=xrc; qc1d[k]=0.0") == 1, "the copy's own form of the frozen cloud is not in the kernel"
    assert not re.search(r"q[ci]ten\[k\] *(\+=|-=|= *-?q[ci])", text), "a tendency of cloud or ice is left to round"


def test_the_tempo_runtime_is_built_from_the_copy_only_inside_the_context(monkeypatch, tmp_path):
    """tempo_runtime.py is pinned by the GFS adjoint, so the switch reaches it from outside; the GFS v17
    profile, whose fused kernel edits the ordinary headers by exact text, refuses it by name."""
    from types import SimpleNamespace
    from woof.core import tempo, tempo_runtime
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    ordinary = KERNELS / "tempo325"
    _fast(monkeypatch)
    with micro_w30.tempo_headers("v3.2.5") as on:
        assert on is False and tempo_runtime.kernel_dir("v3.2.5") == ordinary
    _fast(monkeypatch, "1")
    with micro_w30.tempo_headers("v3.2.5") as on:
        assert on is True and tmp_path in tempo_runtime.kernel_dir("v3.2.5").parents
    assert tempo_runtime.kernel_dir("v3.2.5") == ordinary
    with micro_w30.tempo_headers("v3.0.3") as on:
        assert on is False
    with pytest.raises(ValueError, match='WOOF_MICRO_W30=1 does not cover tempo_profile = "gfs_v17"'):
        tempo._runtime(SimpleNamespace(mp_physics=900, tempo_profile="gfs_v17"), 40)


def test_refused_under_strict_numerics_and_bad_values(monkeypatch):
    _fast(monkeypatch, "yes")
    with pytest.raises(ValueError, match="takes 1 or 0"):
        micro_w30.enabled()
    _fast(monkeypatch, "1")
    assert micro_w30.enabled() is True
    monkeypatch.setenv("GPUWM_NUMERICS", "strict")
    with pytest.raises(ValueError, match="refused under strict numerics"):
        micro_w30.enabled()


def test_diffs_ship_in_the_wheel():
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    patterns = data["tool"]["setuptools"]["package-data"]["woof.core.kernels"]
    assert "w30/*.diff" in patterns and "closed/*.diff" in patterns
