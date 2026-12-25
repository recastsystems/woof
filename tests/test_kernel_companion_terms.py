"""The kernel companions carry the repository's own terms, whole.

The breakage this prevents: ``gpuwm-kernels`` and ``gpuwm-kernels-startup`` hold
compiled forms of the kernels the root NOTICE describes, and each keeps a tracked
copy of LICENSE, NOTICE and licenses/ for its wheel.  At 3.0.19 the
copies were 17 KB behind the root's, so a kernel wheel of 3.1 would have carried
compiled SHARPpy and NOAA CCPP code without the notices those licences ask for.
After a change of NOTICE or licenses/, copy them into both folders.
"""
from pathlib import Path
import tomllib

import pytest

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skip(reason="(WOOF) the kernel companions are gpuwm's own packages, built and checked there; "
                                     "WOOF asks for the published ones and builds none")


def _terms(folder: Path) -> dict:
    files = [folder / "LICENSE", folder / "NOTICE"]
    files += [path for path in (folder / "licenses").rglob("*") if path.is_file()]
    return {path.relative_to(folder).as_posix(): path.read_bytes().replace(b"\r\n", b"\n")
            for path in files}


@pytest.mark.parametrize("companion", ["gpuwm-kernels", "gpuwm-kernels-startup"])
def test_companion_terms_are_the_repositorys(companion):
    want, have = _terms(ROOT), _terms(ROOT / companion)
    assert sorted(name for name in want if want[name] != have.get(name)) == []
    assert sorted(set(have) - set(want)) == []


@pytest.mark.parametrize("companion", ["gpuwm-kernels", "gpuwm-kernels-startup"])
def test_the_wheel_takes_every_licence_file(companion):
    project = tomllib.loads((ROOT / companion / "pyproject.toml").read_text(encoding="utf-8"))
    taken = {path.relative_to(ROOT / companion).as_posix()
             for pattern in project["project"]["license-files"]
             for path in (ROOT / companion).glob(pattern) if path.is_file()}
    assert sorted(set(_terms(ROOT / companion)) - taken) == []
