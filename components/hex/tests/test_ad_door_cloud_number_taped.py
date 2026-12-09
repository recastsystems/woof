# SPDX-License-Identifier: Apache-2.0
"""The opt-in number-taped TEMPO route changes precisely the two tested runner selections."""
from pathlib import Path
from types import SimpleNamespace
import argparse

import pytest
from woof.hex import ad_doors as d

ROW = "hrrrv5-q3.96.38278.n40.60w91.30"
BLOCK = "AD_TEMPO_BLOCK_CUBIN"
TANGENT = "AD_WIN_TEMPO_TLF_CUBIN"


def _args(cloud=None, layer=None):
    return SimpleNamespace(row=ROW, mesh=None, init=None, plan=None, steps=59,
                           checked_forward=False, keep_forward=None,
                           boundary_layer=layer, cloud_derivative=cloud)


@pytest.mark.parametrize("door", ["adjoint-test", "sensitivity", "tangent"])
@pytest.mark.parametrize("layer", [None, "taped", "guarded"])
def test_experimental_pair_changes_only_the_two_tempo_choices(tmp_path, monkeypatch, door, layer):
    table = d.load_table()
    row = table["rows"][ROW]
    monkeypatch.setenv(BLOCK, "inherited-block")
    monkeypatch.setattr(d, "library_path", lambda: "/same-libraries")

    def command(cloud):
        selected, receipt = d.route_row(row, _args(cloud, layer))
        files = {key: tmp_path / rel for key, rel in selected["assets"].items()}
        for path in files.values():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        argv, env = d.window_command(table, selected, files, door, Path("ad-binder"), 59, tmp_path, [])
        child, cmd = d.runner_launch(argv, env, "0")
        return argv, child, cmd, receipt

    default = command(None)
    stock = command("number")
    assert default == stock
    argv, child, cmd, receipt = command("number-taped")
    assert argv == stock[0]
    assert "--tempo-cubin" in argv and argv[argv.index("--tempo-cubin") + 1].endswith("/cloud-number/split2-0x06-rd3600n100-nfr-nfc-ts-dg200.cubin")
    assert argv[argv.index("--fct-frozen") + 1] == "0"
    assert child == {**{k: v for k, v in stock[1].items() if k != BLOCK}, TANGENT: str(tmp_path / "latest/aux/cloud-number/tlfd64-0x06-rd3600n100-nfr-nfc-ts-dg200.cubin")}
    assert cmd.startswith("env -u AD_TEMPO_BLOCK_CUBIN ") and "AD_TEMPO_BLOCK_CUBIN=" not in cmd
    pins = {item["asset"]: item["sha256"] for item in receipt if item["option"] == "--cloud-derivative"}
    assert pins == {"tempo_tlf_cubin": "6fb6043551d41db2b1f64882d4bb5818227797325fb960aa98923a84941a7265",
                    "tempo_cubin": "2b80d55bd75280612078a7a5526afa7d738e76f42e1c19040e46c0ed5088e515"}
    # Checked in this order deliberately: running the opt-in must not mutate the source row.
    assert command(None) == default
    for other in ("gated", "shipped"):
        _, legacy, line, _ = command(other)
        assert BLOCK in legacy and not line.startswith("env -u")


def test_experimental_pair_is_row_specific_and_keeps_the_live_limiter_requirement():
    table = d.load_table()
    offered = [key for key, row in table["rows"].items() if
               "number-taped" in (row.get("gradient_line") or {}).get("cloud_derivative", {}).get("routes", {})]
    assert offered == [ROW]
    args = _args("number-taped")
    d.cloud_route_for_window(args, table)
    args.steps = int(table["rows"][ROW]["fct_live_max_s"] / table["rows"][ROW]["dt_s"]) + 1
    with pytest.raises(d.AdDoorError, match="--cloud-derivative gated"):
        d.cloud_route_for_window(args, table)


def test_public_parsers_select_experimental_pair_and_reapplying_the_route_is_safe():
    parser = argparse.ArgumentParser()
    d.add_ad_parsers(parser.add_subparsers(dest="door"))
    for door in ("adjoint-test", "sensitivity", "tangent"):
        args = parser.parse_args([door, "--row", ROW, "--steps", "59", "--cloud-derivative", "number-taped",
                                  "--out", "paired-route-test"])
        assert args.cloud_derivative == "number-taped"
        row = d.load_table()["rows"][ROW]
        selected, _ = d.route_row(row, args)
        assert d.route_row(selected, args)[0] == selected
        reads = d.example_reads(selected, args)
        assert any(path.endswith("/tlfd64-0x06-rd3600n100-nfr-nfc-ts-dg200.cubin") for path in reads)


def test_test_window_receipt_names_the_pair_and_explicitly_unset_variable(monkeypatch):
    row = d.load_table()["rows"][ROW]
    args = _args("number-taped")
    selected, pins = d.route_row(row, args)
    ctx = SimpleNamespace(row=selected, args=args, route_assets=pins)
    monkeypatch.setattr(d, "route_image_paths", lambda *args: {})
    monkeypatch.setattr(d, "route_error_words", lambda *args: ("test fixture", False))
    _, block = d.route_window_words(ctx, "adjoint-test")
    assert block["cloud_derivative"]["route"] == "number-taped"
    assert block["cloud_derivative"]["unset_env"] == [BLOCK]
    assert block["route_assets"] == pins
