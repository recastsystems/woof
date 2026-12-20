"""``woof go`` on a machine with no geography fetches what its configuration reads, and says so first.

THE BREAKAGE THIS PREVENTS (WOOF 1.2.10, 20 Dec 2026): a first ``woof go`` stopped before its first stage until
``woof fetch-geog --config CONFIG`` had been run by hand. ``woof check`` and ``go --dry-run`` only read: they say what
the run will fetch. The commands that still stop (``woof run``, ``woof downscale``, ensembles) name the command that
fetches what is missing, with its datasets and folder.
"""
import shlex
from types import SimpleNamespace

import pytest

from woof import geog_assets, go_cli, run_geography
from woof.cli import main
from woof.geog_assets import archive_for, geography_for_run, size_phrase

#: The battery's conftest answers the default root as staged; these tests ask the real question.
REAL_REFUSAL = go_cli.geography_refusal
pytestmark = pytest.mark.usefixtures("_posted_gfs_cycle")


@pytest.fixture()
def bare(tmp_path, monkeypatch):
    """A configuration, and a machine whose default geography folder does not exist."""
    config = tmp_path / "area.toml"
    assert main(["domain", "--point=39,-98", "--card", "16gb", "--ladder", "12", "--source", "gfs",
                 "--cycle", "2026-08-18T06", "--hours", "3", "--out", str(config)]) == 0
    root = tmp_path / "geography"
    monkeypatch.setattr(go_cli, "geography_refusal", REAL_REFUSAL)
    monkeypatch.delenv(run_geography.FETCH_ENV, raising=False)
    monkeypatch.setenv("GPUWM_WPS_GEOG", str(root))
    monkeypatch.setattr(run_geography, "free_bytes", lambda where: 500_000_000_000)
    return config, root


@pytest.fixture()
def fetched(monkeypatch):
    """Stands in for woof.geog_assets.fetch_geog: puts each dataset's index files in place."""
    calls = []

    def fetch(*, root, datasets, source, progress):
        calls.append((root, tuple(datasets)))
        for name in datasets:
            for child in archive_for(name).index_subdirs or ("",):
                (root / name / child).mkdir(parents=True, exist_ok=True)
                (root / name / child / "index").write_text("type=continuous\n", encoding="utf-8")
        return len(datasets)
    monkeypatch.setattr(geog_assets, "fetch_geog", fetch)
    return calls


def test_the_launch_fetches_the_configurations_datasets_once_and_says_the_size_first(bare, fetched, capsys):
    config, root = bare
    wanted = go_cli.geography_to_fetch(root, config=config)
    assert list(wanted) == geography_for_run(config)["datasets"] and fetched == []
    capsys.readouterr()
    go_cli.fetch_run_geography(root, wanted, config=config)
    assert fetched == [(root, wanted)]
    line, = capsys.readouterr().out.splitlines()
    assert line.startswith("go: geography: fetching ") and size_phrase(wanted) in line and str(root) in line
    assert go_cli.geography_to_fetch(root, config=config) == ()


def test_only_what_is_missing_is_fetched(bare, fetched):
    config, root = bare
    first, *rest = geography_for_run(config)["datasets"]
    geog_assets.fetch_geog(root=root, datasets=(first,), source="hf", progress=print)
    assert list(go_cli.geography_to_fetch(root, config=config)) == rest


def test_a_named_folder_and_the_switch_keep_the_stop(bare, fetched, monkeypatch, tmp_path):
    config, root = bare
    with pytest.raises(go_cli.GoRefusal, match="woof fetch-geog --config"):
        go_cli.geography_to_fetch(tmp_path / "mine", config=config)
    monkeypatch.setenv(run_geography.FETCH_ENV, "off")
    with pytest.raises(go_cli.GoRefusal, match="woof fetch-geog --config"):
        go_cli.geography_to_fetch(root, config=config)
    assert fetched == [] and not root.exists()


def test_a_full_disk_is_refused_before_the_download(bare, fetched, monkeypatch):
    config, root = bare
    monkeypatch.setattr(run_geography, "free_bytes", lambda where: 12_000_000_000)
    with pytest.raises(go_cli.GoRefusal, match=r"12\.0 GB free .*Nothing was downloaded"):
        go_cli.fetch_run_geography(root, go_cli.geography_to_fetch(root, config=config), config=config)
    assert fetched == []


@pytest.mark.parametrize("command", [("go", "--dry-run"), ("check",)])
def test_a_command_that_only_reads_says_what_the_run_fetches_and_fetches_nothing(bare, fetched, capsys, tmp_path, command):
    config, root = bare
    capsys.readouterr()
    word, *flags = command
    flags += ["--outdir", str(tmp_path / "out")] if word == "go" else ["--vram-gib", "16", "--free-gib", "15"]
    code = main([word, str(config), *flags])
    said = capsys.readouterr()
    text = said.out + said.err
    assert code == 0, text
    assert "not on this machine yet; the run fetches" in text and size_phrase(geography_for_run(config)["datasets"]) in text
    assert "BLOCKER" not in text and fetched == [] and not root.exists()


def test_the_launch_fetches_before_any_stage(bare, fetched, monkeypatch, tmp_path):
    """The geography is there when the first stage starts, and the forcing download is a stage."""
    config, root = bare

    class Started(Exception):
        pass

    def stage(label, command, **_):
        raise Started(label, (root / "topo_gmted2010_30s" / "index").is_file())
    monkeypatch.setattr(go_cli, "_run_stage", stage)
    monkeypatch.setattr(go_cli, "resolve_bridge", lambda: tmp_path / "gfs_grib2_bridge")
    monkeypatch.setattr(go_cli, "_require_forecast_device", lambda: None)
    monkeypatch.setattr(go_cli, "render_extra_missing", lambda: None)
    with pytest.raises(Started) as started:
        main(["go", str(config), "--outdir", str(tmp_path / "out"), "--products", "none", "--no-memory-gate"])
    assert started.value.args[1] is True and len(fetched) == 1


def named_fetch(text):
    """``(root, datasets)`` of the ``woof fetch-geog`` command a stop names, read as the command reads them."""
    line = text[text.index("woof fetch-geog"):].splitlines()[0].split("`")[0]
    words = shlex.split(line)
    return words[words.index("--root") + 1], geog_assets.parse_datasets(words[words.index("--datasets") + 1])


def test_an_ensemble_stop_names_datasets_and_not_a_member_file_that_is_gone(bare, fetched, capsys, tmp_path):
    """Its remedy was ``--config <temporary folder>/member-000/experiment.toml``, deleted before it could be read."""
    config, root = bare
    capsys.readouterr()
    code = main(["ensemble", str(config), "--members", "2", "--outdir", str(tmp_path / "e"), "--prepare-only"])
    said = capsys.readouterr().err
    assert code == 2 and "missing geography indexes" in said, said
    assert named_fetch(said) == (str(root), tuple(geography_for_run(config)["datasets"]))
    assert "gpuwm-recipe" not in said and fetched == []


def test_a_case_data_config_whose_folder_is_absent_names_the_fetch(tmp_path, monkeypatch):
    from woof.case_data import load_experiment_case
    monkeypatch.setenv("GPUWM_CASE_DATA_ROOT", str(tmp_path / "cases"))
    config = tmp_path / "era.toml"
    assert main(["domain", "--point=39,-98", "--card", "16gb", "--ladder", "12", "--source", "era5",
                 "--cycle", "2026-08-18T06", "--hours", "1", "--out", str(config)]) == 0
    import tomllib
    table = tomllib.loads(config.read_text(encoding="utf-8"))["case_data"]
    with pytest.raises(ValueError, match="does not exist") as stopped:
        load_experiment_case(config, require_met_inputs=False)
    assert "geog_root" in table and f"woof fetch-geog --config {config}" in str(stopped.value)


def test_a_downscale_stop_names_the_fetch_for_the_folder_it_read(tmp_path):
    from woof.offline_child_geography import (CHILD_TERRAIN_OWN, ChildGeographyError,
                                               ChildStaticPolicy, require_geog_tree)
    root = tmp_path / "my geography"
    policy = ChildStaticPolicy(terrain=CHILD_TERRAIN_OWN, geog_root=root)
    with pytest.raises(ChildGeographyError, match="is not a directory") as stopped:
        require_geog_tree(policy)
    assert named_fetch(str(stopped.value)) == (str(root), geog_assets.parse_datasets("wrf"))
    root.mkdir()
    with pytest.raises(ChildGeographyError, match="lacks the datasets") as stopped:
        require_geog_tree(policy)
    where, names = named_fetch(str(stopped.value))
    assert where == str(root) and {"topo_gmted2010_30s", "soilgrids", "soiltemp_era5_1deg"} <= set(names)
    for name in geog_assets.parse_datasets("wrf"):
        for child in archive_for(name).index_subdirs or ("",):
            (root / name / child).mkdir(parents=True, exist_ok=True)
            (root / name / child / "index").write_text("type=continuous\n", encoding="utf-8")
    require_geog_tree(policy)
    with pytest.raises(ChildGeographyError, match="terrain drag") as stopped:
        require_geog_tree(policy, cfg=SimpleNamespace(topo_wind=0, gwd_opt=1))
    assert named_fetch(str(stopped.value)) == (str(root), ("orogwd_10m",))


def test_a_drag_stop_names_the_fetch_and_not_a_web_page(tmp_path):
    from woof.static import orographic
    with pytest.raises(FileNotFoundError) as stopped:
        orographic._refuse_missing(["VAR"], tmp_path, ("default",))
    assert named_fetch(str(stopped.value))[0] == str(tmp_path) and "ucar.edu" not in str(stopped.value)
