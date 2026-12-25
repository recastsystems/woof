"""A tool run by hand to write a stored test value runs in the arithmetic of the test that reads the value.

THE BREAKAGE THIS PREVENTS: tests/conftest.py runs every test in strict numerics and a plain process runs in fast
numerics, so a value written by hand came from other arithmetic than the test's.  tools/certified_surface_identity.py
wrote such values until 23 December 2026, and its test could never pass on them.  Read the same day on an RTX 5070 Ti at one
commit, tools/recapture_phase2_pin.py gives other words in fast than in strict numerics in 13 of its 27 entries.

Each tool below is started as a person starts it, in an environment that names no mode, and is stopped at its first import
of the engine; the mode it had set by then is what the engine would have run in.
"""
import os
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]

#: tool -> its arguments (enough to reach the engine).  A tool that writes a value a test compares has a row here.
TOOLS = {
    "tools/certified_surface_identity.py": [],
    "tools/mynn_noah_surface_identity.py": [],
    "tools/recapture_phase2_pin.py": [],
    "tools/recapture_card_pins.py": ["--pin", "coriolis_map_sina0_pin"],
    "tools/chem_wrf461_verify/regen_sulfur_baseline.py": [],
    "tools/kernel_ptx_identity/refresh_stack_pins.py": ["--out", "unused.json"],
    "tools/mp8_freeze_receipt.py": [],
    "tools/regenerate_wrfout_global_attribute_set.py": ["--check"],
    "tools/release/refresh_checkpoint_identity_pins.py": ["--capture-tree", str(ROOT), "--capture-out", "out"],
    "tools/cuda_rounding_check.py": [],
    "tools/advect_wrf471_oracle/validate_advect_oracle.py": [],
    "tools/rrtmg_lw_speed_gate.py": ["prepare", "in", "out", "--expected-import", ""],
    "proof/node-reds-276/regen_estimator_baseline.py": [str(ROOT), "50"],
}

STOP_AT_THE_ENGINE = """
import os, runpy, sys
class Stop:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in ("woof", "cupy"):
            print("MODE", os.environ.get("GPUWM_NUMERICS", "not named"), flush=True)
            os._exit(0)
sys.meta_path.insert(0, Stop())
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
"""


@pytest.mark.parametrize("named", (None, "fast"))
@pytest.mark.parametrize("tool", TOOLS)
def test_a_tool_that_writes_a_stored_value_runs_as_the_test_that_reads_it(tool, named, tmp_path):
    if not (ROOT / tool).is_file():
        pytest.skip(f"{tool} is not in this tree")
    env = {key: value for key, value in os.environ.items() if not key.startswith(("GPUWM_", "WOOF_"))}
    env.update(GPUWM_NO_LOCAL_GPU="1", CUDA_VISIBLE_DEVICES="", GPUWM_WRF_EXACT="0", PYTHONPATH=str(ROOT),
               PYTHONDONTWRITEBYTECODE="1")
    if named:
        env["GPUWM_NUMERICS"] = named  # A mode the person names is kept.
    done = subprocess.run([sys.executable, "-c", STOP_AT_THE_ENGINE, str(ROOT / tool), *TOOLS[tool]], cwd=tmp_path, env=env,
                          capture_output=True, text=True, timeout=120)
    assert done.stdout.strip().splitlines()[-1:] == [f"MODE {named or 'strict'}"], done.stdout + done.stderr[-2000:]
