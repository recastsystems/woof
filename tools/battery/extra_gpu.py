"""Optional device gate for cases outside the regular device list.

From the checkout root, use python -m tools.battery.extra_gpu to inspect
the selection without executing tests. Add --run only on reserved hardware
with the required fixtures. This includes slow tests. Live network cases
remain on their separate gates.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pytest


def selection(manifest: Path) -> list[str]:
    """Use pytest's final gpu mark, including those inferred by conftest."""
    listed = [line.split("#", 1)[0].strip()
              for line in manifest.read_text(encoding="utf-8").splitlines()]
    paths = [name for name in listed if name.endswith(".py")]
    if not paths:
        raise ValueError(f"empty device test list in {manifest}")
    return ["-m", "gpu and not network", *(f"--ignore={name}" for name in paths)]


class _Executed:
    passed = False

    def pytest_runtest_logreport(self, report):
        if report.when == "call" and report.passed:
            self.passed = True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="execute on reserved devices")
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    if Path.cwd().resolve() != here.parents[1]:
        parser.error("run from the checkout root")
    options = ["-q", "-rs", *selection(here / "gpu_shard_files.txt")]
    if not args.run:
        options.append("--collect-only")
    executed = _Executed()
    status = pytest.main(options, plugins=[executed])
    if args.run and status == 0 and not executed.passed:
        print("No additional device test passed. Check device access and fixture skips.")
        return int(pytest.ExitCode.NO_TESTS_COLLECTED)
    return int(status)


if __name__ == "__main__":
    raise SystemExit(main())
