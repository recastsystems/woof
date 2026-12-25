import os
from pathlib import Path
import shutil

import pytest

from tools.battery import wheel_size
from tools.battery.wheel_size import MAX_BYTES, main, measure


@pytest.mark.parametrize('size', [
    pytest.param(MAX_BYTES, id='100000000'),
])
def test_size_boundary_names_file_and_measured_bytes(tmp_path, size):
    wheel = tmp_path / "gpuwm-platform.whl"
    with wheel.open("wb") as stream:
        stream.truncate(size)
    if size > MAX_BYTES:
        with pytest.raises(ValueError, match=f"gpuwm-platform.whl is {size} bytes"):
            measure([wheel])
    else:
        assert measure([wheel]) == [{"path": str(wheel), "bytes": size}]


def test_no_wheel_is_not_a_pass():
    with pytest.raises(ValueError, match="no wheels"):
        measure([])


def test_cli_failure_happens_before_later_files(tmp_path, capsys):
    wheel = tmp_path / "oversize.whl"
    with wheel.open("wb") as stream:
        stream.truncate(MAX_BYTES + 1)
    assert main([str(wheel), str(tmp_path / "missing.whl")]) == 2
    assert f"oversize.whl is {MAX_BYTES + 1} bytes" in capsys.readouterr().err


def _kernel_projects(root, heavy):
    """The two kernel distributions as small projects; ``heavy`` holds 40,000 bytes that no archive makes smaller.

    gpuwm-kernels has the tree's own build script, which also packs the engine's WRF captures from ../woof/data."""
    captures = root / "woof" / "data" / "scheme" / "oracle"
    captures.mkdir(parents=True)
    (root / "woof" / "data_assets.py").write_text('VERIFY_ORACLE_TREES: tuple = ("scheme/oracle",)\n', encoding="utf-8")
    (captures / "wrf.bin").write_bytes(os.urandom(40_000 if heavy == "captures" else 100))
    for name in wheel_size.COMPANIONS:
        package = name.replace("-", "_")
        (root / name / package).mkdir(parents=True)
        (root / name / "pyproject.toml").write_text(
            '[build-system]\nrequires = ["setuptools"]\nbuild-backend = "setuptools.build_meta"\n'
            f'[project]\nname = "{name}"\nversion = "1"\n[tool.setuptools]\npackages = ["{package}"]\n'
            f'[tool.setuptools.package-data]\n{package} = ["*.xz", "verify_oracles/**/*"]\n', encoding="utf-8")
        (root / name / package / "__init__.py").write_text("", encoding="utf-8")
        (root / name / package / "pack.xz").write_bytes(os.urandom(40_000 if name == heavy else 100))
    shutil.copy(Path(__file__).resolve().parents[1] / "gpuwm-kernels" / "setup.py", root / "gpuwm-kernels")


@pytest.mark.parametrize("heavy", (*wheel_size.COMPANIONS, "captures"))
def test_a_kernel_distribution_that_is_too_large_is_found_before_the_build(tmp_path, monkeypatch, capsys, heavy):
    """Breakage: only woof's own wheel was measured before a cut's builds; gpuwm-kernels was refused 40 minutes later."""
    root = tmp_path / "tree"
    _kernel_projects(root, heavy)
    before = sorted(root.rglob("*"))
    monkeypatch.setattr(wheel_size, "MAX_BYTES", 30_000)
    assert main(["--companions", "--root", str(root), "--output", str(tmp_path / "a")]) == 2
    said = capsys.readouterr().err
    built = "gpuwm_kernels" if heavy == "captures" else heavy.replace("-", "_")
    assert built + "-1" in said and "above the 30000-byte per-file limit" in said
    monkeypatch.setattr(wheel_size, "MAX_BYTES", 90_000)
    assert main(["--companions", "--root", str(root), "--output", str(tmp_path / "b")]) == 0
    assert capsys.readouterr().out.count("gpuwm_kernels") == 4  # a wheel and a source archive of each
    assert sorted(root.rglob("*")) == before and not (tmp_path / "b" / "dist").exists()


def test_a_kernel_distribution_that_does_not_build_says_why(tmp_path, capsys):
    root = tmp_path / "tree"
    _kernel_projects(root, None)
    shutil.rmtree(root / "woof" / "data" / "scheme")
    assert main(["--companions", "--root", str(root), "--output", str(tmp_path / "a")]) == 2
    assert "verification oracle tree woof/data/scheme/oracle is missing" in capsys.readouterr().err
