"""Regenerating woof.ad's derivative kernels with the generator gives the committed bytes.

Breakage this prevents: generated kernels edited by hand, or a generator
change whose output nobody regenerated, would ship derivatives that no
command in the repository makes.  Builds tools/ad/cuda-ad-gen with cargo
(no external crates; --locked --offline) and runs tools/ad/regen.py --check.
Runs where the native toolchain is (tools/battery/stage1_native_files.txt).
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_regenerating_gives_the_committed_bytes():
    # Found as regen.py finds it (CARGO, PATH, then rustup's home): a gate host may export CARGO_HOME without
    # putting its bin on PATH, and cargo is still there.
    from woof.bridges import cargo_executable
    assert cargo_executable(), "cargo is needed to build tools/ad/cuda-ad-gen for this check"
    proc = subprocess.run([sys.executable, str(ROOT / "tools" / "ad" / "regen.py"), "--check"],
                          capture_output=True, text=True, cwd=ROOT, timeout=600)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "match the committed bytes" in proc.stdout
