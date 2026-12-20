"""The run stages the monthly aerosol climatology its suite reads, or refuses by name.

THE BREAKAGE (3.0.11 fresh-install walk, 5 Dec 2026): since 3.0.11 a plain run
finer than 4 km takes the HRRR route's suite, aerosol-aware Thompson
(mp_physics = 28), which reads WRF's monthly water- and ice-friendly aerosol
climatology (QNWFA_QNIFA_SIGMA_MONTHLY.dat, 225 MB).  `woof domain` and
`woof check` warned that without it the aerosol drains through zero-inflow
boundaries and told the user to run `woof fetch-tables --wif` by hand; the
README never named that command; `woof go` fetched it inside its fetch stage
with every line kept in the stage log, after the run folder was claimed; and
`woof fetch --prefetch` did not list it.  These hold the fix: the door stages
it in its own process with a line on the terminal, before the folder claim;
a failed download is a refusal before the start that names the breakage, the
command and the offline ways in; `woof check` says what the run will do in a
note; prefetch lists it; `woof prep` refuses at once too.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from woof import go_cli, preparation_assets
from woof.ingest import wif_climatology
from woof.ingest.wif_dataset import WIF_DATASET_FILE

# The real door, put back over the suite-wide pin (tests/conftest.py) by each
# test that drives it.
_REAL_STAGE_WIF_FOR_RUN = getattr(preparation_assets, "stage_wif_for_run", None)
_HRRR_PROFILE = "thompson-mp28-mynn-gsd41-mynn-ruc-rrtmg-legacy-v1"


@pytest.fixture
def empty_cache(tmp_path, monkeypatch):
    for key in ("WOOF_WIF_CLIMATOLOGY", "WOOF_WIF_CLIMATOLOGY_ROOT"):
        monkeypatch.delenv(key, raising=False)
    cache = tmp_path / "wif-cache"
    monkeypatch.setenv("WOOF_WIF_DATA_ROOT", str(cache))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(preparation_assets, "stage_wif_for_run", _REAL_STAGE_WIF_FOR_RUN,
                        raising=False)
    return cache


def _download_that_stages(calls):
    def download(root):
        calls.append(Path(root))
        Path(root).mkdir(parents=True, exist_ok=True)
        (Path(root) / WIF_DATASET_FILE).write_bytes(b"staged by the run")
        return 0
    return download


def test_a_missing_dataset_is_staged_by_the_door_with_its_line(empty_cache, monkeypatch):
    calls, said = [], []
    monkeypatch.setattr(wif_climatology, "_download_wif_dataset", _download_that_stages(calls))
    assert preparation_assets.stage_wif_for_run((1,), say=said.append) is None
    assert calls == [empty_cache]
    assert (empty_cache / WIF_DATASET_FILE).is_file()
    assert len(said) == 1
    assert said[0].startswith("aerosol: d01 runs aerosol-aware Thompson (mp_physics=28)")
    assert WIF_DATASET_FILE in said[0] and "225 MB" in said[0] and str(empty_cache) in said[0]


def test_a_staged_dataset_costs_nothing_and_says_nothing(empty_cache, monkeypatch):
    empty_cache.mkdir()
    (empty_cache / WIF_DATASET_FILE).write_bytes(b"already here")
    monkeypatch.setattr(wif_climatology, "_download_wif_dataset",
                        lambda root: pytest.fail("a staged dataset was downloaded again"))
    said = []
    assert preparation_assets.stage_wif_for_run((1,), say=said.append) is None
    assert said == []
    assert preparation_assets.stage_wif_for_run((), say=said.append) is None


def test_a_failed_download_is_a_refusal_that_names_the_breakage_and_the_ways_in(
        empty_cache, monkeypatch):
    monkeypatch.setattr(wif_climatology, "_download_wif_dataset", lambda root: 2)
    refusal = preparation_assets.stage_wif_for_run((1,), say=lambda line: None)
    assert refusal is not None
    assert refusal.startswith(f"d01: {WIF_DATASET_FILE} could not be staged into {empty_cache}")
    assert "the run stops before the forecast starts" in refusal
    # The breakage it prevents, in the precondition's one spelling.
    assert "aerosol-free air drains the domain's aerosol" in refusal
    # The command, the offline ways in, and the deliberate way to run without it.
    assert "`woof fetch-tables --wif`" in refusal
    assert "`woof fetch-tables --wif --wif-only --from DIR`" in refusal
    assert "$WOOF_WIF_DATA_ROOT" in refusal and "$WOOF_TABLE_ASSET_URL_BASE" in refusal
    assert "mp28_aerosol_source='synthetic'" in refusal


def test_the_run_door_refusal_names_the_mirror_variable_too(empty_cache, monkeypatch):
    """`woof run` acquires the dataset at its door (``acquire_wif_climatology``).

    THE BREAKAGE: its refusal named `woof fetch-tables --wif`, the offline copy
    and the path settings, but not ``$WOOF_TABLE_ASSET_URL_BASE``, the one way
    in for a machine that reaches a mirror and not UCAR, which the `go` and
    `prep` doors' refusal names.
    """
    monkeypatch.setattr(wif_climatology, "_download_wif_dataset", lambda root: 2)
    with pytest.raises(wif_climatology.MissingWifClimatologyDataset) as refused:
        wif_climatology.acquire_wif_climatology(cwd=empty_cache.parent)
    said = str(refused.value)
    assert "The pinned download into" in said and "failed as well" in said
    assert "`woof fetch-tables --wif`" in said
    assert "$WOOF_TABLE_ASSET_URL_BASE at a mirror that holds the raw file" in said
    assert "mp28_aerosol_source='synthetic'" in said


# ---------------------------------------------------------------------------
# woof go, the GFS stage composer: staged before the folder claim and the fetch
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def mp28_gfs_config(tmp_path_factory):
    """The plain 3 km config a fresh install writes: no physics named, so the default suite."""
    from woof.cli import main

    out = tmp_path_factory.mktemp("aerosol-go") / "plain3.toml"
    assert main(["domain", "--point", "39.0,-98.0", "--root-dx", "3", "--source", "gfs",
                 "--cycle", "2026-07-29T18", "--hours", "3", "--card", "24gb",
                 "--point-extent-km", "600", "--out", str(out)]) == 0
    text = out.read_text(encoding="utf-8")
    assert _HRRR_PROFILE in text and "\nmp_physics = 28\n" in text
    return out


def test_go_stages_the_dataset_before_its_first_stage(
        tmp_path, monkeypatch, capsys, empty_cache, mp28_gfs_config):
    from tests.test_go_disk_admission import _go
    from test_go_chain import _staged_geog_tree

    calls = []
    monkeypatch.setattr(wif_climatology, "_download_wif_dataset", _download_that_stages(calls))
    geog = _staged_geog_tree(tmp_path / "geog")
    stages, refused = _go(tmp_path, monkeypatch, mp28_gfs_config, geog, free=10 ** 15)
    assert refused is None
    assert calls == [empty_cache]
    assert stages == ["authority"]
    out = capsys.readouterr().out
    assert "go: aerosol: d01 runs aerosol-aware Thompson (mp_physics=28)" in out


def test_go_refuses_before_the_folder_and_the_fetch_when_it_cannot_stage_it(
        tmp_path, monkeypatch, empty_cache, mp28_gfs_config):
    from tests.test_go_disk_admission import _go
    from test_go_chain import _staged_geog_tree

    monkeypatch.setattr(wif_climatology, "_download_wif_dataset", lambda root: 2)
    geog = _staged_geog_tree(tmp_path / "geog")
    stages, refused = _go(tmp_path, monkeypatch, mp28_gfs_config, geog, free=10 ** 15)
    assert stages == []
    assert refused is not None and "could not be staged" in refused
    assert "woof fetch-tables --wif" in refused
    assert not (tmp_path / "case").exists()


def test_the_synthetic_profile_is_the_deliberate_way_to_run_without_it(
        tmp_path, monkeypatch, empty_cache, mp28_gfs_config):
    from tests.test_go_disk_admission import _go
    from test_go_chain import _staged_geog_tree

    text = mp28_gfs_config.read_text(encoding="utf-8")
    assert "\n[shared]\n" in text
    config = tmp_path / "synthetic.toml"
    config.write_text(text.replace("\n[shared]\n", "\n[shared]\nmp28_aerosol_source = \"synthetic\"\n", 1),
                      encoding="utf-8")
    for companion in mp28_gfs_config.parent.glob(mp28_gfs_config.stem + ".*"):
        if companion.suffix != ".toml":
            (tmp_path / ("synthetic" + companion.name[len(mp28_gfs_config.stem):])).write_bytes(
                companion.read_bytes())
    monkeypatch.setattr(wif_climatology, "_download_wif_dataset",
                        lambda root: pytest.fail("a synthetic-aerosol run fetched the dataset"))
    geog = _staged_geog_tree(tmp_path / "geog")
    stages, refused = _go(tmp_path, monkeypatch, config, geog, free=10 ** 15)
    assert refused is None and stages == ["authority"]


# ---------------------------------------------------------------------------
# woof go, the registered routes (HRRR, NAM 218, staged)
# ---------------------------------------------------------------------------

def test_a_registered_route_stages_it_before_its_chain(tmp_path, monkeypatch, empty_cache):
    from woof import runplan
    from woof.cli import main
    from test_go_prepare_only import _hrrr_config

    calls, seen = [], []
    monkeypatch.setattr(wif_climatology, "_download_wif_dataset", _download_that_stages(calls))
    monkeypatch.setattr(go_cli, "_require_forecast_device", lambda: None)

    def chain(plan, *, config_path, exp, observer, run_dir, prepare_only):
        seen.append((empty_cache / WIF_DATASET_FILE).is_file())
        return {"prepared_root": str(run_dir / "prepared"), "forecast_started": False}

    monkeypatch.setattr(runplan, "_hrrr_chain", chain)
    rc = main(["go", str(_hrrr_config(tmp_path)), "--prepare-only",
               "--outdir", str(tmp_path / "out")])
    assert rc == 0
    assert calls == [empty_cache] and seen == [True]


def test_a_registered_route_refuses_before_its_chain(tmp_path, monkeypatch, capsys, empty_cache):
    from woof import runplan
    from woof.cli import main
    from test_go_prepare_only import _hrrr_config

    monkeypatch.setattr(wif_climatology, "_download_wif_dataset", lambda root: 2)
    monkeypatch.setattr(go_cli, "_require_forecast_device", lambda: None)
    monkeypatch.setattr(runplan, "_hrrr_chain",
                        lambda *a, **k: pytest.fail("the chain started without the dataset"))
    rc = main(["go", str(_hrrr_config(tmp_path)), "--prepare-only",
               "--outdir", str(tmp_path / "out")])
    assert rc != 0
    assert "could not be staged" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_a_registered_launch_stages_it_before_the_run_folder(tmp_path, monkeypatch, empty_cache):
    """The launch that forecasts (not --prepare-only), with the plan executor standing in."""
    from woof import runplan
    from woof.cli import main
    from test_go_chain import _staged_geog_tree
    from test_go_prepare_only import _hrrr_config

    calls, seen = [], []
    monkeypatch.setattr(wif_climatology, "_download_wif_dataset", _download_that_stages(calls))
    monkeypatch.setattr(go_cli, "_require_forecast_device", lambda: None)
    monkeypatch.setattr(go_cli.capabilities, "require_for_command", lambda *a, **k: None)
    monkeypatch.setattr(go_cli, "render_extra_missing", lambda: None)

    def execute(plan, *, events):
        seen.append((empty_cache / WIF_DATASET_FILE).is_file())
        events.emit("completed", dry_run=False, summary={"status": "PASS"})
        return 0

    monkeypatch.setattr(runplan, "execute_plan", execute)
    rc = main(["go", str(_hrrr_config(tmp_path)), "--outdir", str(tmp_path / "out"),
               "--geog-root", str(_staged_geog_tree(tmp_path / "geog")), "--no-memory-gate"])
    assert rc == 0
    assert calls == [empty_cache] and seen == [True]


# ---------------------------------------------------------------------------
# woof check / woof domain: a note saying what the run will do
# ---------------------------------------------------------------------------

def _check_lines(config, capsys):
    from woof.core import preflight
    from woof.experiment import load_experiment

    preflight._warn_unmet_run_preparation(load_experiment(config), config)
    return capsys.readouterr().err


def test_check_says_the_run_stages_it_rather_than_warning(empty_cache, mp28_gfs_config, capsys):
    said = _check_lines(mp28_gfs_config, capsys)
    assert "warning:" not in said
    assert said.startswith("note: d01: mp_physics=28 reads WRF's monthly aerosol climatology")
    assert "the run stages it into" in said and "woof fetch-tables --wif" in said


def test_check_keeps_the_warning_when_the_config_turns_the_acquisition_off(
        tmp_path, empty_cache, mp28_gfs_config, capsys):
    text = mp28_gfs_config.read_text(encoding="utf-8")
    config = tmp_path / "no-wif.toml"
    config.write_text(text.replace("\n[fetch]\n", "\n[fetch]\nwif = false\n", 1), encoding="utf-8")
    said = _check_lines(config, capsys)
    assert "warning: d01: mp_physics=28 on a domain with external lateral boundaries" in said
    assert "note:" not in said


def test_check_says_nothing_once_it_is_staged(empty_cache, mp28_gfs_config, capsys):
    empty_cache.mkdir()
    (empty_cache / WIF_DATASET_FILE).write_bytes(b"x")
    assert "mp_physics=28" not in _check_lines(mp28_gfs_config, capsys)


# ---------------------------------------------------------------------------
# woof fetch --prefetch and woof prep
# ---------------------------------------------------------------------------

def test_prefetch_lists_the_dataset_for_the_default_3km_suite(empty_cache, mp28_gfs_config):
    from woof import prefetch

    jobs = prefetch.plan(mp28_gfs_config, gpuwm_argv0=["woof"])
    assert "aerosol climatology (fetch-tables --wif --wif-only)" in [job.label for job in jobs]


def test_prefetch_leaves_it_out_for_a_suite_that_does_not_read_it(tmp_path, empty_cache):
    from woof import prefetch
    from test_go_chain import _emit

    config = _emit(tmp_path, "morrison")
    labels = [job.label for job in prefetch.plan(config, gpuwm_argv0=["woof"])]
    assert not any("aerosol" in label for label in labels)


def test_prep_refuses_at_once_when_it_cannot_stage_it(empty_cache, mp28_gfs_config, monkeypatch):
    import argparse

    from woof import source_cli

    monkeypatch.setattr(wif_climatology, "_download_wif_dataset", lambda root: 2)
    refusal = source_cli._stage_configuration_wif(argparse.Namespace(
        experiment_config=str(mp28_gfs_config), source="gfs"))
    assert refusal is not None and "could not be staged" in refusal
    calls = []
    monkeypatch.setattr(wif_climatology, "_download_wif_dataset", _download_that_stages(calls))
    assert source_cli._stage_configuration_wif(argparse.Namespace(
        experiment_config=str(mp28_gfs_config), source="gfs")) is None
    assert calls == [empty_cache]


def test_a_prep_dry_run_stages_nothing_and_says_the_run_will(empty_cache, mp28_gfs_config,
                                                             monkeypatch, capsys):
    """`woof prep --dry-run` downloads nothing and refuses nothing, as go's dry run.

    It downloaded the dataset and, offline, stopped with exit 78, so the
    `woof prep ... --dry-run` lines the HRRR wizard prints failed
    (tests/test_hrrr_wizard_door.py, 3.0.16 run of 15 Dec 2026).
    """
    import argparse

    from woof import source_cli

    calls = []
    monkeypatch.setattr(wif_climatology, "_download_wif_dataset",
                        lambda root: calls.append(root) or 2)
    capsys.readouterr()
    assert source_cli._stage_configuration_wif(argparse.Namespace(
        experiment_config=str(mp28_gfs_config), source="gfs", dry_run=True)) is None
    assert calls == []
    said = capsys.readouterr().err
    assert "prep: note:" in said and "the run stages it into" in said
    assert "prep: staging" not in said
