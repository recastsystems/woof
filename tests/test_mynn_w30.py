"""EXPERIMENTAL, opt-in (3.0.16): ``WOOF_MYNN_W30=1``, the rewritten MYNN transport and plume.

Off, nothing of it is compiled: the ordinary and fast units are what they were.  On, the form runs
for wrf_461 and gsd_41 in fast numerics, keeps the column's water, and is refused by name
everywhere a run promises the source's MYNN.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from conftest import requires_gpu

ROOT = Path(__file__).resolve().parents[1]


def _clean(monkeypatch, **env):
    for name in [k for k in os.environ if k.startswith(("GPUWM_", "WOOF_"))]:
        monkeypatch.delenv(name)
    for name, value in {"GPUWM_NUMERICS": "fast", **env}.items():
        monkeypatch.setenv(name, value)
    from woof import numerics          # the test process itself runs strict
    monkeypatch.setattr(numerics, "_mode", "fast")


def test_off_by_default_and_the_diffs_still_fit(monkeypatch):
    """The breakage: an edit to mynn_pbl.cu that moves a hunk's text would leave a half-applied form."""
    from woof.core import mynn_w30
    _clean(monkeypatch)
    assert mynn_w30.enabled() is False
    ordinary = (ROOT / "woof" / "core" / "kernels" / "mynn_pbl.cu").read_text(encoding="utf-8")
    assert mynn_w30.unit_source(ordinary) is ordinary
    text = mynn_w30.fast_source(ordinary)
    assert "Equilibrium phase partition at fixed moist enthalpy" in text
    assert "mynn_wrapper_from_specific" not in text and "mynn_wrapper_from_specific" in ordinary
    with pytest.raises(RuntimeError, match="regenerate the diff"):
        mynn_w30.fast_source(ordinary.replace("rhoinv[base] = 1.0f / rho[base];", "rhoinv[base] = 0.0f;"))


def test_refusals_name_their_reason(monkeypatch):
    from woof.core import mynn_w30
    _clean(monkeypatch, WOOF_MYNN_W30="1", WOOF_REGIONAL_FAST_LIBM="1", GPUWM_WRF_EXACT="1")
    with pytest.raises(ValueError, match="word for word"):
        mynn_w30.enabled()
    _clean(monkeypatch, WOOF_MYNN_W30="yes")
    with pytest.raises(ValueError, match="takes 1 or 0"):
        mynn_w30.enabled()
    with pytest.raises(ValueError, match="another source"):
        mynn_w30.check_version("wrf_471")


@requires_gpu
@pytest.mark.parametrize("fast_libm", ["0", "1"])
@pytest.mark.parametrize("version", ["wrf_461", "gsd_41"])
def test_on_it_runs_both_generations_and_keeps_the_columns_water(version, fast_libm):
    """In its own process: the kernel cache of this one holds the ordinary form."""
    code = (
        "import json, sys; sys.path.insert(0, 'tests')\n"
        "import numpy as np\n"
        "from test_mynn_column_mass_gpu import _run\n"
        "import os; os.environ['GPUWM_NUMERICS'] = 'fast'\n"      # conftest.py makes test processes strict
        "from woof import numerics; numerics._mode = 'fast'\n"
        f"r = _run({version!r}" + (", mynn_fixes_v61=True" if version == "wrf_461" else "") + ")\n"
        "print(json.dumps(dict(water=float(np.abs(r['water']).mean()/r['flux'].mean()),\n"
        "  qke_min=float(r['fields']['qke'].min()), qke_max=float(r['fields']['qke'].max()),\n"
        "  finite=bool(all(np.isfinite(v).all() for v in r['out'].values())),\n"
        "  plumes=float((r['fields']['maxmf'] != 0).mean()))))\n")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("GPUWM_", "WOOF_"))}
    env.update(GPUWM_NUMERICS="fast", WOOF_REGIONAL_FAST_LIBM=fast_libm, WOOF_MYNN_W30="1")
    run = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True)
    assert run.returncode == 0, run.stderr[-3000:]
    got = json.loads(run.stdout.splitlines()[-1])
    assert got["finite"] and got["qke_min"] > 0 and got["qke_max"] > 0.5 and got["plumes"] > 0.5
    assert got["water"] < 1e-3, got


def test_every_stop_of_the_kernels_has_a_cause(monkeypatch):
    """The breakage: the form marked a failed column with a NaN that named nothing."""
    import re
    from woof.core import mynn_w30
    _clean(monkeypatch)
    diff = (ROOT / "woof" / "core" / "kernels" / "w30" / "mynn_pbl.cu.diff").read_text(encoding="utf-8")
    assert "nanf(" not in diff
    used = {int(n) for n in re.findall(r"mynn_w30_stop\((\d+)\)", diff)}
    assert used == set(range(1, len(mynn_w30.STOPS)))
    assert mynn_w30.QKE_LIMITS == {"wrf_461": (1.0e-3, 150.0), "gsd_41": (1.0e-4, None)}


@requires_gpu
@pytest.mark.parametrize("version,held", [("wrf_461", 150.0), ("gsd_41", None)])
def test_turbulence_energy_keeps_the_limits_of_the_scheme_it_replaces(version, held):
    """The breakage: an outside run of this form died in the boundary layer with a turbulence energy of 152.6,
    just over the ceiling wrf_461 has and the form had dropped.  A 45 m/s wind over rough ground drives it there."""
    code = (
        "import json, sys; sys.path.insert(0, 'tests')\n"
        "import numpy as np, os, test_mynn_column_mass_gpu as t\n"
        "os.environ['GPUWM_NUMERICS'] = 'fast'\n"
        "from woof import numerics; numerics._mode = 'fast'\n"
        "c0 = t._columns\n"
        "def strong(seed=11):\n"
        "    a, s = c0(seed); a['u'] = a['u'] * 12; a['v'] = a['v'] * 12\n"
        "    s['wspd'] = s['wspd'] * 12; s['ust'] = s['ust'] * 10; return a, s\n"
        "t._columns = strong\n"
        f"r = t._run({version!r}" + (", mynn_fixes_v61=True" if version == "wrf_461" else "") + ")\n"
        "from woof.core import mynn_w30\n"
        "q = r['fields']['qke']\n"
        "print(json.dumps(dict(lo=float(q.min()), hi=float(q.max()), n=mynn_w30.limits_record())))\n")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("GPUWM_", "WOOF_"))}
    env.update(GPUWM_NUMERICS="fast", WOOF_MYNN_W30="1")
    run = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True)
    assert run.returncode == 0, run.stderr[-3000:]
    got = json.loads(run.stdout.splitlines()[-1])
    from woof.core import mynn_w30
    assert got["lo"] >= 0.999 * mynn_w30.QKE_LIMITS[version][0]
    if held is None:
        assert got["hi"] > 150.0 and got["n"]["tke_ceiling_cell_steps"] == 0
    else:
        assert got["hi"] == held and got["n"]["tke_ceiling_cell_steps"] > 0


@requires_gpu
@pytest.mark.parametrize("spoil,cause", [
    ("a['qv'][4] = -0.02", "less water than its sinks"),
    ("a['theta'][3] = np.nan", "not a number|not finite"),
])
def test_a_column_that_cannot_go_on_stops_with_its_cause(spoil, cause):
    code = (
        "import sys; sys.path.insert(0, 'tests')\n"
        "import numpy as np, os, test_mynn_column_mass_gpu as t\n"
        "os.environ['GPUWM_NUMERICS'] = 'fast'\n"
        "from woof import numerics; numerics._mode = 'fast'\n"
        "import woof.core.mynn_pbl_gpu as g; g._first_refusal = lambda *a, **k: None\n"   # the driver's own input checks come first
        "c0 = t._columns\n"
        "def bad(seed=11):\n"
        f"    a, s = c0(seed); {spoil}; return a, s\n"
        "t._columns = bad\n"
        "t._run('gsd_41', calls=2)\n")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("GPUWM_", "WOOF_"))}
    env.update(GPUWM_NUMERICS="fast", WOOF_MYNN_W30="1")
    run = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True)
    assert run.returncode != 0
    last = run.stderr.strip().splitlines()[-1]
    import re
    assert "WOOF_MYNN_W30=1 stopped: " in last and re.search(cause, last), run.stderr[-2000:]
