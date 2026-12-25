"""An unstable step ends: a loop whose count an infinite number sets is bounded (woof.core.pass_bound)."""
from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import requires_gpu
from woof.core import kernels, pass_bound

KERNELS = Path(kernels.__file__).parent
#: A loop's count the state sets: an integer made from the step over a layer's depth, or from the mean droplet size.
COUNT = re.compile(r"(?:\b(?:nstep|NSTEP|substeps|\*substeps_sedi|n|ns|nsub|steps|nlp|nsubmix|niter|mstepc?|NSTEP|ndfall|cloud_bin)|\bsubsteps_sedi) ?= ?"
                   r"[^;=]*(?:\(int\)|uw_int|ifix|udm_ceiling|k[fco]_nint|ms_nint|numdt)[^;]*(?:delta_tp|dz_by_vt|dz1d|DZ|dz\[|dzq|dzmin|pdel|"
                   r"dsigma|tfall|dtlim|dtmix|dtt|DTT|vtmax|mvd|courant|sedi_semi_cfl|numdt)[^;]*;", re.S)
UNITS = sorted({path.relative_to(KERNELS).as_posix()
                for path in [*KERNELS.glob("*.cu"), *KERNELS.glob("*.cuh"), *KERNELS.glob("tempo*/*.cuh")]
                if COUNT.search(path.read_text(encoding="utf-8"))})


BOUND = re.compile(rf"min\({pass_bound.MOST}, |< {pass_bound.MOST};")


def _unbounded(text):
    return [found.group(0) for found in COUNT.finditer(text) if not BOUND.search(found.group(0))]


@pytest.mark.parametrize("unit", UNITS)
def test_every_count_a_fall_speed_sets_is_bounded(unit):
    text = (KERNELS / unit).read_text(encoding="utf-8")
    assert _unbounded(text), "the file holds WRF's text"
    bounded = pass_bound._bounded(text)
    assert not _unbounded(bounded)
    assert bounded.count("\n") == text.count("\n")


#: The power of ten of a table row, from which a search over three powers starts: an integer made from a logarithm.
DECADE = re.compile(r"(?:\(int\)roundf?|\w*nint\w*)\((?:\w+_)?log10f?\([^;]*;")
SEARCHED = sorted({path.relative_to(KERNELS.parent).as_posix()
                   for path in [*KERNELS.glob("*.cu"), *KERNELS.glob("*.cuh"), *KERNELS.glob("tempo*/*.cuh"),
                                KERNELS.parent / "tempo_gfs_fast.py"] if DECADE.search(path.read_text(encoding="utf-8"))})


@pytest.mark.parametrize("unit", SEARCHED)
def test_every_search_for_a_power_of_ten_starts_from_a_bounded_one(unit):
    """For an infinite argument the power is 2^31 - 1 on a card and the search over the powers beside it never ends
    (Thompson's first call of a 3 km run with a 45 s step, 24 Dec 2026)."""
    text = pass_bound._bounded((KERNELS.parent / unit).read_text(encoding="utf-8"))
    starts = list(DECADE.finditer(text))
    assert starts
    for start in starts:
        assert text[:start.start()].endswith(f"min({pass_bound.MOST}, "), start.group(0)


def test_every_entry_of_the_table_is_a_count_of_some_unit():
    text = "".join(path.read_text(encoding="utf-8") for pattern in ("*.cu", "*.cuh", "tempo*/*.cuh", "w30/*.diff")
                   for path in KERNELS.glob(pattern))
    for count, _ in (*pass_bound.COUNTS, *pass_bound.LOOPS):
        assert count in text if isinstance(count, str) else count.search(text), count


@pytest.mark.parametrize("unit", ["thompson", "thompson_aerosol_sed", "thompson_classic", "morrison", "nssl2", "kessler", "deng"])
def test_strict_numerics_compiles_wrfs_text(unit, monkeypatch):
    monkeypatch.setattr(pass_bound, "applies", lambda: True)
    assert BOUND.search(kernels.module_source(unit))
    monkeypatch.setattr(pass_bound, "applies", lambda: False)
    source = kernels.module_source(unit)
    assert not BOUND.search(source) and (KERNELS / f"{unit}.cu").read_text(encoding="utf-8")[-200:] in source


@pytest.mark.parametrize("module, version", [("tempo_fast", "v3.2.5"), ("tempo_mixed", "v3.0.3"), ("tempo_mixed", "v3.2.5"),
                                             ("arwen_plus_tempo", "v3.2.5")])
def test_tempos_counts_are_bounded(module, version, monkeypatch):
    import importlib

    from woof.core.tempo_runtime import kernel_dir

    monkeypatch.setattr(pass_bound, "applies", lambda: True)
    source = importlib.import_module(f"woof.core.{module}").kernel_source(kernel_dir(version))
    assert COUNT.search(source) and not _unbounded(source)


def test_the_bound_does_not_hang_on_noahs_rain(monkeypatch):
    """WOOF_NOAH_RAIN_LIMIT=0 keeps WRF's freezing rain; an unstable step still ends."""
    from woof import numerics

    monkeypatch.setenv("WOOF_NOAH_RAIN_LIMIT", "0")
    monkeypatch.setattr(numerics, "peek", lambda: "fast")
    assert pass_bound.applies()


def test_the_forward_an_adjoint_records_is_bounded_as_the_forecast_is(monkeypatch):
    """Without this the tape compiled WRF's text of 27 units and the adjoint's reference process the bounded one."""
    from woof import numerics
    from woof.core import launch_observer

    monkeypatch.setattr(numerics, "peek", lambda: "fast")
    plain = kernels.module_source("thompson")
    monkeypatch.setattr(launch_observer, "OBSERVER", object())
    assert BOUND.search(plain) and kernels.module_source("thompson") == plain


CASE = """
import sys; sys.path[:0] = {paths!r}
from woof import numerics
numerics.select("fast")         # before the next import: it reads tests/conftest.py, which asks for strict
import cupy as cp
from test_thompson_aerosol_adapter import _FIXTURES, _build_case
from woof.core import pass_bound
assert pass_bound.applies(), "this step does not run a plain run's text"
from woof.core.microphysics_aerosol import _apply_thompson_aerosol
state, cfg, dt, *_ = _build_case(cp, sorted(_FIXTURES)[0])
cfg.thompson_version = {version!r}
if {version!r} == "wrf_39_noaa":
    cfg.thompson_fork_snow_fall = "wrf_39_noaa"
for name in ("qr", "qs", "qg", "qi"):
    getattr(state, name)[...] = 1e-3
state.php[4:] -= state.php[4] - state.php[3]
{poison}
_apply_thompson_aerosol(state, cfg, dt, refl_10cm_due=False)
cp.cuda.get_current_stream().synchronize()
print("the step ended")
"""


SEARCH = """
import sys; sys.path[:0] = {paths!r}
from woof import numerics
numerics.select("fast")
import cupy as cp
import numpy as np
from woof.core import thompson_f32
from woof.core.kernels import _KDIR, module_options
source = thompson_f32.rewrite_aerosol_source("thompson_aerosol_cold", _KDIR) + '''
extern "C" __global__ void rows(const float* x, int* row, int n) {{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {{ row[i] = thompson_aa_wrf_table_index(x[i], -6, 28); row[n + i] = thompson_aa_wrf_table_index_d(x[i], 6, 37); }}
}}
'''
module = cp.RawModule(code=source, options=tuple(module_options("thompson_aerosol_cold")))
x = np.array([1.5e-6, 9.6e-4, 3.2e-3, 4.0e7, np.inf], np.float32)
row = cp.zeros(2 * x.size, cp.int32)
module.get_function("rows")((1,), (32,), (cp.asarray(x), row, np.int32(x.size)))
print("rows", row.get().tolist())
"""


@requires_gpu
def test_the_search_for_a_table_row_ends_on_an_infinite_argument():
    """The rows of WRF's search on finite arguments, and the table's last row for an infinite one."""
    paths = [str(Path(__file__).parent), str(Path(__file__).parents[1])]
    env = {name: value for name, value in os.environ.items() if name != "GPUWM_NUMERICS"}
    done = subprocess.run([sys.executable, "-c", SEARCH.format(paths=paths)], env=env, capture_output=True, text=True,
                          timeout=240)
    assert "rows [1, 27, 28, 28, 28, 1, 1, 1, 13, 37]" in done.stdout, done.stdout + done.stderr[-2000:]


@requires_gpu
@pytest.mark.parametrize("poison", ["", "state.p[5] = cp.inf", "state.thp[5] = cp.nan", "state.qc[5] = cp.inf",
                                    "state.qc[5] = cp.inf; state.nc[5] = 0", "state.php[...] = cp.inf"],
                         ids=["a layer of no depth", "infinite pressure", "no temperature", "infinite cloud water",
                              "cloud water without droplets", "infinite depth"])
def test_a_step_on_a_broken_state_ends(poison, version="wrf_461"):
    from test_thompson_aerosol_adapter import _tables_or_skip

    _tables_or_skip()
    paths = [str(Path(__file__).parent), str(Path(__file__).parents[1])]
    env = {name: value for name, value in os.environ.items() if name != "GPUWM_NUMERICS"}  # a plain run's text
    done = subprocess.run([sys.executable, "-c", CASE.format(paths=paths, poison=poison, version=version)], env=env,
                          capture_output=True, text=True, timeout=240)
    assert "the step ended" in done.stdout or "FloatingPointError" in done.stderr, done.stderr[-2000:]


@requires_gpu
@pytest.mark.parametrize("poison", ["state.qc[5] = cp.inf", "state.qi[5] = cp.inf; state.qc[5] = cp.inf",
                                    "state.thp[5] = cp.inf"],
                         ids=["infinite cloud water", "infinite ice and cloud water", "infinite temperature"])
def test_a_step_of_the_noaa_thompson_on_a_broken_state_ends(poison):
    """The HRRR suite's Thompson (WRF 3.9 NOAA): with one cell of infinite cloud water the graupel fall-out held the
    card for minutes (21 Dec 2026); a 3 km run with a 45 s step held in the ice network."""
    test_a_step_on_a_broken_state_ends(poison, version="wrf_39_noaa")


def test_the_noaa_graupel_fall_out_leaves_a_column_that_is_not_a_number_as_it_is():
    """Read where the GPU cannot run it: the WRF 3.9 graupel fall-out skips a column with a non-finite cell before
    it counts its passes (the hold above)."""
    text = (KERNELS / "thompson_aerosol_sed.cu").read_text(encoding="utf-8")
    body = text[text.index("void thompson_aa_wrf39_graupel_sediment_impl("):]
    body = body[body.index("active_columns[column] == 0.0f) return;"):body.index("int nstep = 0;")]
    for field in ("qg", "temperature", "pressure", "qv", "melt_rain_qr", "melt_rain_nr", "melt_rain_density"):
        assert f"isfinite({field}[at])" in body, field
    assert ")) return;" in body


def test_the_ice_network_leaves_a_cell_that_is_not_a_number_as_it_is():
    """Read where the GPU cannot run it: the cold network's first statement after its bounds check skips a cell
    whose entry state is not finite (the hold above)."""
    text = (KERNELS / "thompson_aerosol_cold.cu").read_text(encoding="utf-8")
    body = text[text.index("void thompson_aa_cold_network("):]
    body = body[body.index("if (idx >= size) return;"):]
    guard = body[:body.index("const bool accumulate_rain_ice")]
    for field in ("qc", "qi", "qs", "qg", "qr", "nr", "ni", "temperature", "pressure", "qv",
                  "nc_entry", "nwfa_entry", "nifa_entry"):
        assert f"isfinite({field}[idx])" in guard, field
    assert "return;" in guard.split("if (idx >= size) return;", 1)[1]


@pytest.mark.parametrize("words", ["p8w must be finite", "RRTMGP input validation failed: temperature"])
def test_a_scheme_that_refuses_an_unstable_state_starts_the_recovery(words):
    """THE BREAKAGE: at 3 km with a 45 s step RUC saw the unstable state first and refused it with a ValueError.  The recovery of a
    nested run answers the ledger's own type alone, so the run ended there and was not taken back to a shorter step."""
    import pickle

    from woof.core import health_ledger
    from woof.stability_recovery import HEALTH_FAILURES

    class Ledger(health_ledger.HealthLedger):
        def __init__(self):
            self._index = {"ruc-fused": 0}

    def describe(_flags):
        raise ValueError(words)

    with pytest.raises(HEALTH_FAILURES) as stopped:
        Ledger()._raise_flags([1], {"ruc-fused": describe})
    for error in (stopped.value, pickle.loads(pickle.dumps(stopped.value))):          # a rank hands it on pickled
        assert isinstance(error, ValueError) and isinstance(error, FloatingPointError)
        assert str(error) == words and error.site == "ruc-fused" and type(error).__name__ == "DeferredHealthError"


def test_rucs_refusal_says_that_the_forecast_has_gone_unstable():
    pytest.importorskip("cupy")
    from woof.core import ruc_fused
    said = str(ruc_fused._unstable(ValueError("p8w must be finite"), " (note)"))
    assert "gone unstable" in said and "p8w must be finite" in said and "shorter time step" in said and said.endswith("(note)")
    category = ValueError("RUC ivgtyp is outside 1..20 for MODIFIED_IGBP_MODIS_NOAH")            # a fault of the start, not of the step
    assert ruc_fused._unstable(category) is category


def test_ruc_read_at_once_refuses_as_the_ledger_does(monkeypatch):
    """THE BREAKAGE: a domain's first land step, and every step with ARWEN_PLUS_LAND off, is read at once.  There the same unstable state
    ended a nested run with a bare "p8w must be finite", which the recovery does not answer."""
    pytest.importorskip("cupy")
    from woof.core import ruc_fused
    from woof.stability_recovery import HEALTH_FAILURES

    def refuse(words):
        def refusal(*_):
            raise ValueError(words)
        monkeypatch.setattr(ruc_fused, "_refusal", refusal)

    refuse("p8w must be finite")
    with pytest.raises(HEALTH_FAILURES, match="gone unstable.*p8w must be finite.*shorter time step") as stopped:
        ruc_fused._refuse_now(None, None, None)
    assert isinstance(stopped.value, ValueError) and stopped.value.site == "ruc-fused"
    refuse("RUC ivgtyp is outside 1..20 for MODIFIED_IGBP_MODIS_NOAH")          # a fault of the start, not of the step
    with pytest.raises(ValueError, match="ivgtyp") as stopped:
        ruc_fused._refuse_now(None, None, None)
    assert not isinstance(stopped.value, HEALTH_FAILURES)
