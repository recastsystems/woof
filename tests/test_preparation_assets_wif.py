"""Fetch acquisition closes the default-physics input dependency."""
import argparse
import bz2
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime
import hashlib
import json
import time

import pytest


def _empty_cache(tmp_path, monkeypatch):
    for key in ("WOOF_WIF_CLIMATOLOGY", "WOOF_WIF_CLIMATOLOGY_ROOT"):
        monkeypatch.delenv(key, raising=False)
    cache = tmp_path / "cache"
    monkeypatch.setenv("WOOF_WIF_DATA_ROOT", str(cache))
    return cache


def _experiment(tmp_path):
    from test_runplan_hrrr_tree import _plan
    from woof.runplan import resolve_plan

    return resolve_plan(_plan(tmp_path), require_inputs=False)


def test_default_plan_declares_the_asset_without_acquiring_it(tmp_path, monkeypatch):
    from woof import table_assets

    cache = _empty_cache(tmp_path, monkeypatch)
    monkeypatch.setattr(table_assets, "stage_wif_dataset", lambda: pytest.fail("planning downloaded data"))
    document, experiment, _ = _experiment(tmp_path)
    pending = next(row for row in document["automatic_resolutions"]
                   if row["key"] == "wif_climatology")
    assert pending["bytes"] == 225443520
    assert pending["sha256"] == "2f828eabd96a45f3872390f901240ea2259a1e9a629247010f42ce7a31cc46be"
    assert not cache.exists()
    assert experiment.root.run.mp_physics == 28
    assert experiment.root.run.bl_mynn_version == "gsd_41"
    assert experiment.root.run.mp28_aerosol_source != "synthetic"


def test_the_chain_passes_the_acquisition_flag_to_its_fetch(tmp_path, monkeypatch):
    from test_runplan_hrrr_tree import _drive, _stage

    _empty_cache(tmp_path, monkeypatch)
    stages, _, _, _ = _drive(tmp_path, monkeypatch)
    assert "--wif" in _stage(stages, "fetch")


def _staged_case(tmp_path, source):
    from woof.domain_wizard import render_config
    from woof.runplan import PLAN_SCHEMA, build_plan

    cycle = "1999-05-03T12" if source == "20crv3" else "2024-05-03T12"
    config = tmp_path / "case.toml"
    config.write_text(render_config(
        name="staged-wif", start_time=datetime.fromisoformat(cycle), hours=6,
        projection={"map_proj": "lambert", "ref_lat": 38.5, "ref_lon": -97.5,
                    "stand_lon": -97.5, "truelat1": 38.5, "truelat2": 38.5},
        dims=[(50, 50)], ratios=(), root_dx_m=3000.0,
        profile="thompson-mp28-mynn-gsd41-mynn-ruc-rrtmg-legacy-v1",
        fetch_hints={"source": source, "cycle": cycle, "hours": 6}, case_data=None),
        encoding="utf-8")
    # Dispatch stops at its captured fetch before reading these preparation inputs.
    config.with_suffix(".namelist.wps").write_text("&share /\n", encoding="utf-8")
    document = {"schema": PLAN_SCHEMA, "name": "staged-wif", "route": "prepared",
                "config": {"path": str(config)}, "output_root": str(tmp_path / "run"),
                "run_options": {"geog_root": str(tmp_path / "GEOG")}}
    plan = build_plan(document, source="synthetic staged WIF acquisition gate", base_dir=tmp_path,
                      sha256=hashlib.sha256(json.dumps(document, sort_keys=True).encode()).hexdigest())
    return plan, config


def _intercept_transfers(monkeypatch, transfer):
    """Route the table fetch's transfers (Rust rw_fetch ``asset`` and
    ``encoded-asset`` calls) to ``transfer(url, output)``; a hash of a file
    already on disk still runs the real tool."""
    from woof import table_assets

    real = table_assets._rw_asset

    def routed(kind, *, on_progress=None, **options):
        if kind in ("asset", "encoded-asset"):
            return transfer(options["url"], options["output"])
        return real(kind, on_progress=on_progress, **options)
    monkeypatch.setattr(table_assets, "_rw_asset", routed)


def _forbid_acquisition(monkeypatch):
    from woof import table_assets

    def unexpected(*args, **kwargs):
        pytest.fail("planning or dispatch acquired an actual asset")
    monkeypatch.setattr(table_assets, "stage_wif_dataset", unexpected)
    _intercept_transfers(monkeypatch, unexpected)


@pytest.mark.parametrize("source", ("hrrr-prs", "hrrr-native", "rap-native", "ecmwf-open-data"))
def test_mapped_plan_declares_the_asset_without_acquiring_it(tmp_path, monkeypatch, source):
    from woof.runplan import resolve_plan

    cache = _empty_cache(tmp_path, monkeypatch)
    _forbid_acquisition(monkeypatch)
    plan, _ = _staged_case(tmp_path, source)
    document, experiment, _ = resolve_plan(plan, require_inputs=False)
    pending = next(row for row in document["automatic_resolutions"]
                   if row["key"] == "wif_climatology")
    assert pending["value"] == str(cache / "QNWFA_QNIFA_SIGMA_MONTHLY.dat")
    assert pending["domains"] == [experiment.root.grid_id]
    assert experiment.root.run.mp_physics == 28 and experiment.root.run.specified
    assert not cache.exists()


@pytest.mark.parametrize("source", ("hrrr-prs", "hrrr-native", "rap-native"))
def test_mapped_dispatch_passes_the_acquisition_flag_before_preparation(tmp_path, monkeypatch, source):
    from test_runplan_hrrr_tree import _Observer
    from woof import runplan

    cache = _empty_cache(tmp_path, monkeypatch)
    _forbid_acquisition(monkeypatch)
    plan, config = _staged_case(tmp_path, source)
    plan = replace(plan, run_options={**plan.run_options, "as_posted": False})
    experiment = runplan.resolve_plan(plan, require_inputs=False)[1]
    captured = []
    class CapturedFetch(Exception):
        pass
    def capture(arguments, run_dir, **kwargs):
        captured.extend(arguments)
        raise CapturedFetch()
    monkeypatch.setattr(runplan, "_run_fetch", capture)
    # Since 99637fb89c the chain fetches the geography tiles under the domains
    # before the forcing; this case's namelist names no grid, and the question
    # here is the forcing fetch's arguments.
    monkeypatch.setattr(runplan, "_stage_geography", lambda config_path, geog_root: geog_root)
    with pytest.raises(CapturedFetch):
        runplan._staged_chain(plan, config_path=config, exp=experiment,
                             observer=_Observer(), run_dir=plan.run_dir)
    assert captured[captured.index("--source") + 1] == source
    assert "--wif" in captured and "--whole-cycle" in captured
    assert not cache.exists()


@pytest.mark.parametrize("choice", ("config", "file_env", "root_env"))
def test_mapped_plan_keeps_a_missing_named_dataset_refusal(tmp_path, monkeypatch, choice):
    from woof.runplan import resolve_plan

    _empty_cache(tmp_path, monkeypatch)
    _forbid_acquisition(monkeypatch)
    plan, config = _staged_case(tmp_path, "hrrr-native")
    missing = tmp_path / "chosen.dat"
    if choice == "config":
        config.write_text(config.read_text(encoding="utf-8").replace(
            "[shared]\n", "[shared]\nwif_climatology_path = " + json.dumps(str(missing)) + "\n"),
            encoding="utf-8")
    else:
        key = "WOOF_WIF_CLIMATOLOGY" if choice == "file_env" else "WOOF_WIF_CLIMATOLOGY_ROOT"
        monkeypatch.setenv(key, str(missing))
    with pytest.raises(ValueError, match="chosen.dat"):
        resolve_plan(plan, require_inputs=False)


def test_mapped_offline_opt_out_keeps_the_missing_dataset_refusal(tmp_path, monkeypatch):
    from woof.runplan import resolve_plan

    _empty_cache(tmp_path, monkeypatch)
    _forbid_acquisition(monkeypatch)
    plan, config = _staged_case(tmp_path, "hrrr-native")
    config.write_text(config.read_text(encoding="utf-8").replace(
        "[fetch]\n", "[fetch]\nwif = false\n"), encoding="utf-8")
    with pytest.raises(ValueError, match="fetch-tables --wif"):
        resolve_plan(plan, require_inputs=False)


def test_mapped_local_inputs_cannot_defer_the_missing_dataset(tmp_path, monkeypatch):
    from woof import local_preparation
    from woof.runplan import resolve_plan

    _empty_cache(tmp_path, monkeypatch)
    _forbid_acquisition(monkeypatch)
    plan, config = _staged_case(tmp_path, "20crv3")
    root = tmp_path / "local-inputs"
    config.write_text(config.read_text(encoding="utf-8").replace(
        "[fetch]\n", "[fetch]\nsource_root = " + json.dumps(str(root)) + "\n"), encoding="utf-8")
    monkeypatch.setattr(local_preparation, "review_local_inputs", lambda *args, **kwargs: {
        "source_root": str(root), "sha256": "0" * 64, "files": [], "file_count": 0})
    with pytest.raises(ValueError, match="fetch-tables --wif"):
        resolve_plan(plan, require_inputs=False)


def test_named_dataset_is_not_replaced_by_an_automatic_download(tmp_path, monkeypatch):
    from woof.config import validate_experiment_preparation
    from woof.preparation_assets import wif_fetch_domains

    _empty_cache(tmp_path, monkeypatch)
    _, experiment, _ = _experiment(tmp_path)
    missing = tmp_path / "chosen.dat"
    experiment = replace(experiment, domains=tuple(
        replace(domain, run=replace(domain.run, wif_climatology_path=str(missing)))
        for domain in experiment.domains))
    assert wif_fetch_domains(experiment, {"source": "hrrr"}) == ()
    with pytest.raises(ValueError, match="chosen.dat"):
        validate_experiment_preparation(experiment)


def test_a_pending_dataset_does_not_suppress_other_preconditions(tmp_path, monkeypatch):
    from woof import config
    from woof.preparation_assets import wif_fetch_domains

    _empty_cache(tmp_path, monkeypatch)
    _, experiment, _ = _experiment(tmp_path)
    pending = wif_fetch_domains(experiment, {"source": "hrrr"})
    monkeypatch.setattr(config, "RUN_PREPARATION_PRECONDITIONS",
                        config.RUN_PREPARATION_PRECONDITIONS + (lambda cfg: "another input is absent",))
    with pytest.raises(ValueError, match="another input"):
        config.validate_experiment_preparation(experiment, pending_wif_domains=pending)


def test_an_offline_opt_out_keeps_the_actionable_refusal(tmp_path, monkeypatch):
    from woof.config import validate_experiment_preparation
    from woof.preparation_assets import wif_fetch_domains

    _empty_cache(tmp_path, monkeypatch)
    _, experiment, _ = _experiment(tmp_path)
    assert wif_fetch_domains(experiment, {"source": "hrrr", "wif": False}) == ()
    with pytest.raises(ValueError, match="fetch-tables --wif"):
        validate_experiment_preparation(experiment)


def test_fetch_stops_before_forcing_when_the_asset_cannot_be_acquired(tmp_path, monkeypatch, capsys):
    from woof import fetch, table_assets

    parser = argparse.ArgumentParser()
    fetch.register_cli(parser.add_subparsers(dest="command"))
    args = parser.parse_args(["fetch", "--source", "hrrr", "--cycle", "2024-05-03T12",
                              "--hours", "1", "--out", str(tmp_path), "--wif"])
    monkeypatch.setattr(table_assets, "stage_wif_dataset", lambda: 2)
    monkeypatch.setattr(fetch, "fetch_hrrr", lambda **kwargs: pytest.fail("forcing started after asset failure"))
    assert fetch.fetch_main(args) == 2
    message = capsys.readouterr().err
    assert "zero-inflow" in message and "fetch-tables --wif --from DIR" in message


def test_a_shared_asset_cache_downloads_only_once(tmp_path, monkeypatch):
    from woof import table_assets
    from woof.core.thompson_contract import TableAsset

    payload = b"pinned input transaction"
    asset = TableAsset("asset.dat", len(payload), hashlib.sha256(payload).hexdigest())
    calls = []
    def transfer(url, temp):
        calls.append(url)
        time.sleep(0.05)
        temp.write_bytes(payload)
        return {"bytes": len(payload)}
    _intercept_transfers(monkeypatch, transfer)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: table_assets.fetch_asset_from_url(tmp_path, asset, "https://example.invalid/asset"), range(2)))
    assert results == [tmp_path / asset.filename] * 2
    assert calls == ["https://example.invalid/asset"]


def test_a_corrupt_cached_asset_is_refused_and_preserved(tmp_path, monkeypatch):
    from woof import table_assets
    from woof.core.thompson_contract import TableAsset

    payload = b"correct"
    asset = TableAsset("asset.dat", len(payload), hashlib.sha256(payload).hexdigest())
    file = tmp_path / asset.filename
    file.write_bytes(b"changed")
    _intercept_transfers(monkeypatch, lambda *args: pytest.fail("corrupt cache overwritten"))
    with pytest.raises(table_assets.TableAssetError, match="SHA-256"):
        table_assets.fetch_asset_from_url(tmp_path, asset, "https://example.invalid/asset")
    assert file.read_bytes() == b"changed"


def test_compressed_acquisition_verifies_the_raw_bytes_before_install(tmp_path):
    from woof import table_assets
    from woof.core.thompson_contract import TableAsset

    payload = b"monthly input transport" * 30
    source = tmp_path / "published.bz2"
    source.write_bytes(bz2.compress(payload))
    cache = tmp_path / "cache"
    cache.mkdir()
    asset = TableAsset("monthly.dat", len(payload), hashlib.sha256(payload).hexdigest())
    landed = table_assets.fetch_asset_from_url(cache, asset, source.as_uri(), compression="bz2")
    assert landed.read_bytes() == payload
    assert list(cache.glob("*fetch-partial*")) == []


def test_a_bad_compressed_download_leaves_no_installed_or_partial_file(tmp_path):
    from woof import table_assets
    from woof.core.thompson_contract import TableAsset

    source = tmp_path / "published.bz2"
    source.write_bytes(bz2.compress(b"incorrect bytes"))
    cache = tmp_path / "cache"
    cache.mkdir()
    asset = TableAsset("monthly.dat", 15, "0" * 64)
    with pytest.raises(table_assets.TableAssetError, match="SHA-256"):
        table_assets.fetch_asset_from_url(cache, asset, source.as_uri(), compression="bz2")
    assert not (cache / asset.filename).exists()
    assert list(cache.glob("*fetch-partial*")) == []


# -- 2.8.8 acceptance D-01: the prepared:go chain (GFS, ECMWF and every other
# -- global source) acquires the dataset through its own fetch, as the HRRR
# -- and staged chains do, instead of refusing on a box nobody hand-staged.

def _go_chain_sources():
    """Every source whose registry row puts it on the prepared:go chain."""
    from woof.runplan import prepared_chain_for_source
    from woof.source_drivability import intent_drivability

    sources = []
    for source in sorted(intent_drivability()):
        try:
            chain = prepared_chain_for_source(source)
        except Exception:  # a source with no launch route has no chain
            continue
        if chain == "prepared:go":
            sources.append(source)
    return tuple(sources)


_GO_CHAIN_SOURCES = _go_chain_sources()
assert "gfs" in _GO_CHAIN_SOURCES, _GO_CHAIN_SOURCES


def _go_chain_mp28_config(tmp_path, source):
    """The wizard's own emission for ``source``, switched to mp=28."""
    from woof.cli import main as cli_main
    from woof.runplan import prepared_chain_for_source

    assert prepared_chain_for_source(source) == "prepared:go"
    cycle = "2026-07-29T12"
    emitted = tmp_path / f"{source}-emitted.toml"
    assert cli_main([
        "domain", "--point=47.5,-111.3", "--card", "24gb", "--ladder", "12",
        "--source", source, "--cycle", cycle, "--hours", "6",
        "--physics-profile", "morrison-mp10-ysu-mm5-noah-kf-rte-rrtmgp-v1",
        "--out", str(emitted)]) == 0
    written = emitted.read_text(encoding="utf-8")
    assert "\nspecified = true\n" in written, written
    mp28 = written.replace("\nmp_physics = 10\n", "\nmp_physics = 28\n")
    assert mp28 != written
    config = tmp_path / f"{source}-mp28.toml"
    config.write_text(mp28, encoding="utf-8", newline="\n")
    return config


@pytest.mark.parametrize("source", _GO_CHAIN_SOURCES)
def test_go_chain_defers_the_asset_to_its_fetch_stage(tmp_path, monkeypatch, source):
    from woof import go_cli

    cache = _empty_cache(tmp_path, monkeypatch)
    _forbid_acquisition(monkeypatch)
    monkeypatch.chdir(tmp_path)
    config = _go_chain_mp28_config(tmp_path, source)
    plan = go_cli.plan_from_config(config, outdir=tmp_path / "out")
    assert plan["wif_domains"] == (1,)
    command = go_cli.fetch_command(plan)
    assert command[command.index("--source") + 1] == source
    assert "--wif" in command
    # Planned, not acquired: nothing is downloaded or created at this door.
    assert not cache.exists()
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("source", _GO_CHAIN_SOURCES)
def test_go_chain_plan_review_names_the_pending_asset(tmp_path, monkeypatch, source):
    from woof.runplan import PLAN_SCHEMA, build_plan, resolve_plan

    cache = _empty_cache(tmp_path, monkeypatch)
    _forbid_acquisition(monkeypatch)
    monkeypatch.chdir(tmp_path)
    config = _go_chain_mp28_config(tmp_path, source)
    document = {"schema": PLAN_SCHEMA, "name": "go-wif", "route": "prepared",
                "config": {"path": str(config)}, "output_root": str(tmp_path / "run"),
                "run_options": {"geog_root": str(tmp_path / "GEOG")}}
    plan = build_plan(document, source="go-chain WIF acquisition gate", base_dir=tmp_path,
                      sha256=hashlib.sha256(json.dumps(document, sort_keys=True).encode()).hexdigest())
    resolved, experiment, _ = resolve_plan(plan, require_inputs=False)
    pending = next(row for row in resolved["automatic_resolutions"]
                   if row["key"] == "wif_climatology")
    assert pending["value"] == str(cache / "QNWFA_QNIFA_SIGMA_MONTHLY.dat")
    assert pending["domains"] == [experiment.root.grid_id]
    assert not cache.exists()


def test_go_chain_offline_opt_out_keeps_the_refusal(tmp_path, monkeypatch):
    from woof import go_cli

    _empty_cache(tmp_path, monkeypatch)
    _forbid_acquisition(monkeypatch)
    monkeypatch.chdir(tmp_path)
    config = _go_chain_mp28_config(tmp_path, "gfs")
    text = config.read_text(encoding="utf-8")
    assert "\n[fetch]\n" in text
    config.write_text(text.replace("\n[fetch]\n", "\n[fetch]\nwif = false\n"),
                      encoding="utf-8", newline="\n")
    with pytest.raises(go_cli.GoRefusal, match="fetch-tables --wif"):
        go_cli.plan_from_config(config, outdir=tmp_path / "out")


def test_every_preparing_chain_acquires_the_asset():
    from woof import runplan

    preparing = {chain for chain in runplan._STREAMING_DELIVERY
                 if chain.startswith("prepared:") and chain != "prepared:existing"}
    assert preparing <= runplan._WIF_ACQUIRING_CHAINS
