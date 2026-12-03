"""Run a test module's identity tests in a child process under one numerics mode.

``tests/conftest.py`` pins ``GPUWM_NUMERICS=strict`` before woof loads, and a
process fixes its mode at the first compile, so a byte-identity claim checked
only by the battery is a strict-numerics claim.  Production runs fast: fast
mode drops ``--fmad=false``, so a restructured kernel can contract a product
into a sum its reference kept apart.  (Method from jacobbieker/woof, Apache-2.0:
a lever that stored Smagorinsky stresses passed every strict test and moved a
quarter of a 3 km step's w words in fast numerics.)

``run(test_file, names, numerics, exact)`` starts a child, selects the mode
after the module's import and before its first compile, then calls each named
test once per combination of its own ``pytest.mark.parametrize`` marks, with
``monkeypatch`` / ``tmp_path`` supplied when the test asks for them.  The child
prints one line per failing case; the parent asserts on its output.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

#: (GPUWM_NUMERICS, GPUWM_WRF_EXACT) per child: the production default, the
#: battery's strict, and WRF-exact (strict numerics plus WRF's controls).
MODES = ("numerics,exact", [
    pytest.param("fast", "0", id="fast"),
    pytest.param("strict", "0", id="strict"),
    pytest.param("strict", "1", id="wrf_exact"),
])

_CHILD = r'''
import inspect, itertools, os, sys, tempfile, traceback
from pathlib import Path
sys.path.insert(0, {here!r})
import pytest
import conftest
import {module} as t
os.environ["GPUWM_NUMERICS"] = {numerics!r}
from woof import numerics
numerics.select({numerics!r})
assert numerics.mode() == {numerics!r}, numerics.mode()

def cases(fn):
    marks = [m for m in getattr(fn, "pytestmark", []) if m.name == "parametrize"]
    axes = []
    for m in marks:
        names = [n.strip() for n in (m.args[0].split(",") if isinstance(m.args[0], str) else m.args[0])]
        values = []
        for v in m.args[1]:
            v = v.values if hasattr(v, "values") and hasattr(v, "marks") else v
            values.append(dict(zip(names, v if len(names) > 1 else (v,))))
        axes.append(values)
    for combo in itertools.product(*axes):
        kw = {{}}
        for part in combo:
            kw.update(part)
        yield kw

ran = failed = skipped = 0
for name in {names!r}:
    fn = getattr(t, name)
    wants = inspect.signature(fn).parameters
    for kw in cases(fn):
        with pytest.MonkeyPatch.context() as mp, tempfile.TemporaryDirectory() as tmp:
            if "monkeypatch" in wants:
                kw["monkeypatch"] = mp
            if "tmp_path" in wants:
                kw["tmp_path"] = Path(tmp)
            label = name + str({{k: v for k, v in kw.items() if k not in ("monkeypatch", "tmp_path")}})
            try:
                fn(**kw)
                ran += 1
            except pytest.skip.Exception as exc:
                skipped += 1
                print("SKIP", label, exc, flush=True)
            except BaseException:
                failed += 1
                print("FAIL", label, flush=True)
                traceback.print_exc(limit=6, file=sys.stdout)
print("SUMMARY ran=%d failed=%d skipped=%d" % (ran, failed, skipped), flush=True)
'''


def run(test_file, names, numerics, exact, *, env=None, timeout=1800):
    """Run ``names`` from ``test_file`` in a child under ``numerics``/``exact``."""
    if numerics == "fast" and exact == "1":
        pytest.skip("GPUWM_WRF_EXACT=1 is strict numerics")
    path = Path(test_file).resolve()
    child_env = dict(os.environ)
    child_env["GPUWM_WRF_EXACT"] = exact
    # A diagnostic contraction override would make the fast row compile with
    # --fmad=false and test nothing production runs.
    child_env.pop("WOOF_FMAD_OFF", None)
    for name in [n for n in child_env if n.startswith("WOOF_WRF_EXACT_")]:
        child_env.pop(name)
    child_env.update(env or {})
    code = _CHILD.format(here=str(path.parent), module=path.stem, numerics=numerics,
                         names=list(names))
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                            env=child_env, timeout=timeout, cwd=str(path.parent.parent))
    out = result.stdout + result.stderr
    summary = [line for line in result.stdout.splitlines() if line.startswith("SUMMARY ")]
    assert result.returncode == 0 and summary, out[-8000:]
    fields = dict(part.split("=") for part in summary[-1].split()[1:])
    assert fields["failed"] == "0", out[-8000:]
    if fields["ran"] == "0":
        pytest.skip("every case skipped in the child: " + out[-500:])
