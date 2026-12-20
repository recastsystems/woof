"""The managed Earth2Studio environment `woof setup --with-earth2` builds; no network or GPU."""

import re
import sys

import pytest

from woof import earth2_env

# earth2studio 0.19.0's extras (Provides-Extra of its wheel), and those that name a distribution PyPI
# gives to another project (makani) or to nobody (weathernext, earth2grid, cbottle).
EARTH2STUDIO_EXTRAS = set("""ace2 aifs aifs2 aifs2ens aifsens all atlas aurora camulator cbottle climatenet
    corrdiff corrdiff-era5-hrrr cosmo cyclone da-cosmo da-healda da-interp da-stormcast data derived dlesym dlwp
    fcn fcn3 fengwu fuxi gencast graphcast interp-modafno orbit pangu perturbation precip-afno precip-afno-v2
    samudrace serve sfno solarradiation-afno statistics stormcast stormcast-conus stormscope ucast utils
    weathernext windgust-afno""".split())
NAMES_A_STRANGER = {"fcn3", "sfno", "gencast", "graphcast", "weathernext", "dlesym", "utils", "cbottle",
                    "da-healda", "stormscope", "all"}


def _built_argv(monkeypatch, tmp_path, recipe, extras=None):
    monkeypatch.setenv(earth2_env.ROOT_ENV, str(tmp_path / "env"))
    monkeypatch.setattr(earth2_env, "recipe_name", lambda: recipe)
    monkeypatch.setattr(earth2_env, "_uv", lambda base, log: "uv")
    calls = []
    envs = []

    def run(argv, log, env=None):
        calls.append([str(a) for a in argv])
        envs.append(env)

    monkeypatch.setattr(earth2_env, "_run", run)
    receipt = earth2_env._build_python(extras or earth2_env.table()["default_extras"], lambda line: None,
                                       tmp_path / "build.log")
    return calls, receipt, envs


def test_setup_builds_the_default_models_extra(monkeypatch, tmp_path):
    # Defect (2.9.4 landing, test host 2026-10-20): `woof setup --with-earth2` built
    # earth2studio[cyclone,windgust-afno,precip-afno] only, so the environment had no
    # torch_harmonics or makani and every FCN3 run (the table's default model) died at import.
    from woof.earth2_run import model_table
    table = model_table()
    default_extra = table["models"][table["runtime"]["default_model"]]["earth2studio_extra"]
    assert default_extra == "fcn3"
    assert default_extra in earth2_env.table()["default_extras"]
    assert {"torch_harmonics", "makani.models"} <= set(earth2_env.required_modules(["fcn3"]))
    for recipe in ("cu12", "cu13"):
        calls, receipt, envs = _built_argv(monkeypatch, tmp_path, recipe)
        install = next(argv for argv in calls if any(a.startswith("earth2studio") for a in argv))
        spec = next(a for a in install if a.startswith("earth2studio"))
        # PyPI's makani is another project, so the pinned sources install in the extra's place.
        assert "fcn3" not in spec, (recipe, spec)
        assert "--no-build-isolation" in install
        pins = [a for a in install if " @ git+" in a]
        assert any(a.startswith("torch-harmonics @ git+") and
                   a.endswith("@a632ca748a12bd9f74dbc1e00653317810991f74") for a in pins), recipe
        assert any(a.startswith("makani @ git+") and
                   a.endswith("@b38fcb2799d7dbc146fa60459f3f9823394a8bf1") for a in pins), recipe
        # makani builds with setuptools-scm, and --no-build-isolation needs it installed first.
        before = calls[:calls.index(install)]
        assert any("setuptools-scm" in argv for argv in before), recipe
        assert "fcn3" in receipt["extras"]


def test_cu13_builds_fcn3_extensions_against_its_private_compiler(monkeypatch, tmp_path):
    # Defect (test host 2026-10-21, the first real setup of this branch): torch-harmonics built against
    # the box's /usr/local/cuda 12.8 under the cu13 torch and refused (CUDA 12.8 vs 13.0).
    from woof.earth2_env import runtime
    recipe = runtime()["install_recipes"]["cu13"]
    calls, _receipt, envs = _built_argv(monkeypatch, tmp_path, "cu13")
    install = next(i for i, argv in enumerate(calls) if any(a.startswith("earth2studio") for a in argv))
    assert all(p in calls[install - 1] for p in recipe["compiler_packages"])
    from pathlib import Path
    home = str(Path(recipe["cuda_home"].replace("ENV", str(tmp_path / "env" / "venv"))))
    assert envs[install]["CUDA_HOME"] == home
    assert envs[install]["PATH"].startswith(home)
    calls, _receipt, envs = _built_argv(monkeypatch, tmp_path, "cu12")
    assert all(env is None for env in envs)


def test_cu13_private_compiler_header_takes_glibc_rsqrt_noexcept(tmp_path):
    # Defect (2.9.4 R15, Ubuntu 26.04 / glibc 2.43, 2026-10-22): nvcc 13.0.88 failed torch-harmonics on
    # "exception specification is incompatible with that of previous function rsqrt" (bits/mathcalls.h).
    from woof.earth2_env import _glibc_rsqrt_compat
    header = tmp_path / "include" / "crt" / "math_functions.h"
    header.parent.mkdir(parents=True)
    header.write_text(
        "/* doc */\n"
        "extern __DEVICE_FUNCTIONS_DECL__ __device_builtin__ double                 rsqrt(double x);\n"
        "extern __DEVICE_FUNCTIONS_DECL__ __device_builtin__ float                  rsqrtf(float x);\n",
        encoding="utf-8")
    assert _glibc_rsqrt_compat(tmp_path) is True
    text = header.read_text(encoding="utf-8")
    assert "rsqrt(double x) _NV_RSQRT_SPECIFIER;" in text and "rsqrtf(float x) _NV_RSQRT_SPECIFIER;" in text
    assert text.index("#if !defined(_NV_RSQRT_SPECIFIER)") < text.index("rsqrt(double x)")
    assert _glibc_rsqrt_compat(tmp_path) is False  # a guarded header (13.2+, or a second build) is left alone
    assert header.read_text(encoding="utf-8") == text


def test_setup_with_earth2_fails_when_the_earth2_build_fails(monkeypatch, capsys):
    # Defect (2.9.4 R15, RTX 4090 2026-10-22): "FAILED earth2" and still exit 0 through the
    # estate-complete note, so the FCN3 fetch after it failed on "earth2studio is not installed".
    import argparse
    from woof import doctor, earth2_env, setup_cli

    def broken(**_kwargs):
        raise RuntimeError("building the managed Earth2Studio environment failed")

    monkeypatch.setattr(setup_cli, "_STEPS", [])
    monkeypatch.setattr(earth2_env, "ensure", broken)
    monkeypatch.setattr(doctor, "collect_checks", lambda: [])
    monkeypatch.setattr(doctor, "blocking_gaps", lambda checks: [])
    monkeypatch.setattr(doctor, "format_brief", lambda checks: "")
    args = argparse.Namespace(with_earth2=True, with_geog=False, from_dir=None, explain=False)
    assert setup_cli.setup_main(args) == 2
    assert "FAILED  earth2" in capsys.readouterr().out


def _rows():
    from woof.earth2_run import model_table
    return model_table()["models"]


@pytest.mark.parametrize("recipe", ["cu12", "cu13"])
def test_no_line_or_build_takes_a_package_pypi_gives_to_another_project(monkeypatch, tmp_path, recipe):
    # Defect (2026-12-19): earth2studio[fcn3] and [sfno] name makani. PyPI's makani is a package of Dubai
    # addresses, so the printed remedy, and a managed environment built for sfno alone, installed that.
    # Some rows also named an extra earth2studio does not have, which pip skips with a warning.
    monkeypatch.setattr(earth2_env, "recipe_name", lambda: recipe)
    source = {name: row["requirement"] for name, row in earth2_env.table()["own_source"].items() if name != "note"}
    asked = [earth2_env.model_extras(row) for row in _rows().values()] + [["transformers"], ["cyclone"], []]
    asked += [[e] for e in sorted(NAMES_A_STRANGER & set(earth2_env.table()["extra_substitutes"][recipe]))]
    for extras in asked + [list(earth2_env.table()["default_extras"]) + ["sfno"]]:
        calls, _receipt, _envs = _built_argv(monkeypatch, tmp_path, recipe, extras or ["cyclone"])
        build = next(" ".join(argv) for argv in calls if any(a.startswith("earth2studio") for a in argv))
        for line in (earth2_env.install_line(extras), build):
            named = set(",".join(re.findall(r"earth2studio\[([^\]]*)\]", line)).split(",")) - {""}
            assert named <= EARTH2STUDIO_EXTRAS - NAMES_A_STRANGER, (extras, line)
            for name, requirement in source.items():
                assert name not in line.replace(requirement, ""), (extras, line)
    for extra in ("fcn3", "sfno"):
        line = earth2_env.install_line([extra])
        assert source["makani"] in line and "--no-build-isolation" in line
        assert line.index("torch==") < line.index("setuptools-scm") < line.index("torch-harmonics @ git+")
    assert "'transformers==" in earth2_env.install_line(["transformers"])


def _site(tmp_path, *modules, **distributions):
    site = tmp_path / "site"
    for module in modules:
        folder = site.joinpath(*module.split("."))
        folder.mkdir(parents=True, exist_ok=True)
        for level in (folder, *folder.parents):
            if level == site:
                break
            # A check reads what is there; importing a package of unknown origin would run it.
            (level / "__init__.py").write_text("raise RuntimeError('imported')\n", encoding="utf-8")
    for name, version in dict(distributions, earth2studio=earth2_env.pinned_version()).items():
        info = site / f"{name}-{version}.dist-info"
        info.mkdir(parents=True)
        (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n", encoding="utf-8")
    return site


@pytest.mark.parametrize("extra", ["fcn3", "sfno"])
def test_the_check_refuses_another_projects_makani_and_names_it(monkeypatch, tmp_path, extra):
    # Defect (2026-12-19): the check asked whether a module called makani exists, and PyPI's does.
    needed = [m for m in earth2_env.required_modules([extra]) if not m.startswith("makani")]
    monkeypatch.setenv("PYTHONPATH", str(_site(tmp_path / "pypi", *needed, "makani.address", makani="1.0.0")))
    ok, why = earth2_env.probe(sys.executable, [extra], exact=True)
    assert not ok
    assert "makani 1.0.0 is not NVIDIA's makani" in why and "uninstall" in why
    assert "makani @ git+https://github.com/NVIDIA/makani.git@" in why
    monkeypatch.setenv(earth2_env.PYTHON_ENV, sys.executable)
    from woof.earth2_run import earth2_python
    with pytest.raises(ValueError, match="is not NVIDIA's makani"):
        earth2_python(_rows()[extra])
    monkeypatch.setenv("PYTHONPATH", str(_site(tmp_path / "nvidia", *needed, "makani.models", makani="0.2.0")))
    assert earth2_env.probe(sys.executable, [extra], exact=True) == (
        True, f"earth2studio {earth2_env.pinned_version()}")
    assert earth2_python(_rows()[extra]) == sys.executable


def test_the_check_names_a_missing_nested_module(monkeypatch, tmp_path):
    # find_spec("ecmwf.opendata") raises when there is no ecmwf, and the check printed that traceback.
    needed = [m for m in earth2_env.required_modules(["transformers"]) if not m.startswith("ecmwf")]
    monkeypatch.setenv("PYTHONPATH", str(_site(tmp_path, *needed)))
    ok, why = earth2_env.probe(sys.executable, ["transformers"], exact=True)
    if not ok:  # an interpreter that itself holds ecmwf.opendata answers yes
        assert why.startswith("lacks ecmwf.opendata")


@pytest.mark.parametrize("model", ["fcn3", "sfno"])
def test_a_run_without_an_interpreter_prints_the_pinned_sources(monkeypatch, tmp_path, model):
    # Defect (2026-12-19): it pointed at runtime.install_recipes, whose command with the row's extra
    # in it installs PyPI's makani.
    from woof.earth2_run import model_python
    monkeypatch.setattr(earth2_env, "recipe_name", lambda: "cu13")
    monkeypatch.setattr(earth2_env, "find_python", lambda *a, **k: (None, ["python: earth2studio is not installed"]))
    with pytest.raises(ValueError) as refused:
        model_python(_rows()[model])
    text = str(refused.value)
    assert earth2_env.SETUP_COMMAND in text and earth2_env.install_line([model]) in text
    assert "install_recipes" not in text
