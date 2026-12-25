"""The card sizing reaches woof.core.physics on a host with no CuPy (CPU tier).

`woof domain` prices a YSU suite's reused output planes through woof.core.physics, which imports
woof.core.joined_planes.  That module's top-level ``import cupy`` made the wizard refuse with "this command
needs cupy" on a CPU-only host for any YSU suite, the lighter GFS default at 12 km among them.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_physics_and_the_ysu_plan_import_without_cupy():
    code = ("import sys; sys.modules['cupy'] = None; sys.modules['cupyx'] = None\n"
            "from woof.core.physics import ysu_reused_output_plan\n"
            "print(len(list(ysu_reused_output_plan((50, 20, 20)))))\n")
    done = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, done.stderr[-2000:]
    assert int(done.stdout.split()[-1]) > 0
