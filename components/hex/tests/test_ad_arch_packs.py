# SPDX-License-Identifier: Apache-2.0
"""Another card family's derivative images: a table pack (``arch_packs``) admits that family for the rows and doors
proven on it, and refuses every other row and door by name, before any download.

THE BREAKAGE: the derivative commands (adjoint-test, tangent, sensitivity, param-grad) refused every card of compute
capability 9.0 because each row names its sm_120 images by path; images built and proven for 9.0 had no way in, so the
door refused the family the images were made for.
"""
import argparse
import copy
import json

import pytest

from woof.hex import ad_doors as d
from woof.hex.ad import assets, rows

ROW = "hrrrv5-x1.40962"


def _parse(argv):
    parser = argparse.ArgumentParser()
    d.add_ad_parsers(parser.add_subparsers(dest="command"))
    return parser.parse_args(argv)


def _pack(proven=None):
    return {"pinned_in": ["ad-arch-sm90-test-v1.tar.gz"],
            "paths": {"latest/": "sm_90/latest/", "rows/hrrrv5-any/bundle-params": "sm_90/rows/hrrrv5-any/bundle-params",
                      "plans/hrrrv5-x1.40962-20230331T12-e4": "sm_90/plans/hrrrv5-x1.40962-20230331T12-e4"},
            "proven": {ROW: {"card": "a 140 GB card", "doors": {"adjoint-test": "PASS (test receipt)",
                                                                "tangent": "PASS (test receipt)"}}}
            if proven is None else proven}


@pytest.fixture
def card90(monkeypatch, tmp_path):
    """A 9.0 card that fits, a host that fits, a runner, an empty row cache, and an asset root that must not be resolved."""
    for name in d.NO_LOCAL_GPU_ENV:
        monkeypatch.delenv(name, raising=False)
    fetched = []

    def asset_root(cache=None, **kw):
        fetched.append("asset_root")
        raise AssertionError("the asset root was resolved")

    monkeypatch.setattr(assets, "asset_root", asset_root)
    monkeypatch.setattr(assets, "_fetch", lambda *a, **k: fetched.append("_fetch"))
    for name in ("WOOF_HEX_AD_ASSETS", rows.IMAGE_BUILDER_ENV):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(rows.ROWS_ENV, str(tmp_path / "rows"))
    monkeypatch.setattr(d, "resolve_runner", lambda explicit: tmp_path / "runner")
    monkeypatch.setattr(d, "compute_capability", lambda card: "9.0")
    monkeypatch.setattr(d, "total_mib", lambda card: 143771)
    monkeypatch.setattr(d, "free_mib", lambda card: 143000)
    monkeypatch.setattr(d, "host_available_mib", lambda meminfo=None: 500000)
    monkeypatch.setattr(d, "refuse_plan_libraries_missing", lambda *a, **k: None)
    return fetched


class Reached(Exception):
    pass


def _with_pack(monkeypatch, pack):
    shipped = copy.deepcopy(d.load_table())
    if pack is not None:
        shipped["arch_packs"] = {"sm_90": pack}   # the table key (data), not the module constant
    else:
        shipped.pop("arch_packs", None)           # the table as it is with no pack for any family
    monkeypatch.setattr(d, "load_table", lambda path=None: copy.deepcopy(shipped))


def test_a_proven_pack_admits_the_family_and_the_row_runs_its_files(card90, monkeypatch, tmp_path):
    _with_pack(monkeypatch, _pack())
    seen = {}

    def stop(row_name, row, keys, explicit):   # the first step after every card-family refusal
        seen.update(row=row)
        raise Reached

    monkeypatch.setattr(d, "refuse_row_not_in_pinned_assets", stop)
    with pytest.raises(Reached):
        d.Context(_parse(["adjoint-test", "--out", str(tmp_path / "o")]), "adjoint-test")
    row = seen["row"]
    assert row["image_archs"] == ["sm_120", "sm_90"]
    assert row["assets"]["cubins"] == "sm_90/latest/kset/kset-d12/cubins"
    assert row["assets"]["tempo_cubin"] == "sm_90/latest/aux/split2.cubin"
    assert row["assets"]["bundle_params"] == "sm_90/rows/hrrrv5-any/bundle-params"
    assert row["assets"]["refuse"] == "rows/hrrrv5-any/refuse.txt"            # not an image: the shared file
    assert row["assets"]["grid"] == "meshes/x1.40962.grid.nc"
    assert row["example_plan"] == "sm_90/plans/hrrrv5-x1.40962-20230331T12-e4"
    assert row["arch_pack"]["proven_row"] == ROW and card90 == []


def test_no_pack_for_the_family_is_still_refused_by_name(card90, monkeypatch, tmp_path):
    _with_pack(monkeypatch, None)
    with pytest.raises(d.AdDoorError, match=r"runs on NVIDIA Blackwell cards of compute capability 12\.0 .*a Hopper "
                                            r"card \(compute capability 9\.0\).*names no image "
                                            r"recipe for sm_90"):
        d.Context(_parse(["adjoint-test", "--out", str(tmp_path / "o")]), "adjoint-test")
    assert card90 == []


def test_a_row_the_pack_was_not_proven_for_is_refused_by_name(card90, monkeypatch, tmp_path):
    _with_pack(monkeypatch, _pack(proven={"hrrrv5-q12.96.2890.n40.60w91.30": {"doors": {"adjoint-test": "PASS"}}}))
    with pytest.raises(d.AdDoorError, match=r"sm_90 derivative images were proven on such a card for "
                                            r"hrrrv5-q12\.96\.2890\.n40\.60w91\.30 only, and row hrrrv5-x1\.40962 was "
                                            r"not run there"):
        d.Context(_parse(["adjoint-test", "--out", str(tmp_path / "o")]), "adjoint-test")
    assert card90 == []


def test_a_door_the_proof_did_not_run_is_refused_by_name(card90, monkeypatch, tmp_path):
    _with_pack(monkeypatch, _pack())
    with pytest.raises(d.AdDoorError, match=r"proven for row hrrrv5-x1\.40962 on such a card by adjoint-test, "
                                            r"tangent; the sensitivity door was not run there"):
        d.Context(_parse(["sensitivity", "--out", str(tmp_path / "o")]), "sensitivity")
    assert card90 == []


def test_the_shipped_family_is_untouched_and_a_made_row_counts_its_template():
    table = d.load_table()
    table[rows.ARCH_PACKS_KEY] = {"sm_90": _pack(proven={"hrrrv5-any": {"doors": {"tangent": "PASS"}}})}
    row = table["rows"][ROW]
    assert rows.arch_row(table, ROW, row, "12.0", "tangent") is row          # the family it ships: the same object
    assert rows.arch_row(table, ROW, row, None, "tangent") is row            # an unreadable card: refused elsewhere
    assert rows.arch_row(table, ROW, row, "8.9", "tangent") is row           # no pack: the existing refusal names it
    made = dict(table["rows"]["hrrrv5-any"], mesh="x1.163842", generated={"from_row": "hrrrv5-any"})
    out = rows.arch_row(table, "hrrrv5-x1.163842", made, "9.0", "tangent")
    assert out["assets"]["kernels"] == "sm_90/latest/kset/kset-d12/kernels.json" and out["image_archs"][-1] == "sm_90"


def test_an_image_the_pack_does_not_hold_keeps_its_family():
    table = d.load_table()
    storm = "hrrrv5-q3.96.38278.n40.60w91.30"
    row = table["rows"][storm]
    before = copy.deepcopy(row)
    pack = _pack(proven={storm: {"doors": {"adjoint-test": "PASS"}}})
    pack["paths"] = {"latest/kset/": "sm_90/latest/kset/", "latest/aux/bl-closure/": "sm_90/latest/aux/bl-closure/"}
    table[rows.ARCH_PACKS_KEY] = {"sm_90": pack}
    out = rows.arch_row(table, storm, row, "9.0", "adjoint-test")
    free = out["gradient_line"]["boundary_layer"]["routes"]["tape-free"]
    was = before["gradient_line"]["boundary_layer"]["routes"]["tape-free"]["images"]["AD_P3_DIRECT_IMAGE"]
    assert free["images"]["AD_P3_DIRECT_IMAGE"] == dict(was, path="sm_90/latest/aux/bl-closure/direct120.cubin",
                                                        arch="sm_90")
    assert free["assets"]["cubins"]["arch"] == "sm_90"
    # the radiation step's images are not in this pack: they stay sm_120, so the route that needs them is refused
    assert free["scheme_bundle"]["images"]["p7/taumol.sm_120.cubin"]["arch"] == "sm_120"
    assert out["assets"]["tempo_cubin"] == "latest/aux/split2.cubin"          # not mapped: unchanged
    assert row == before                                                       # the table's row is not changed


def test_every_shipped_pack_is_pinned_and_proven():
    """A pack in the shipped table names pinned files that hold every path it maps to, and each proven row names the
    card it ran on and a receipt for each door; a family with no proof ships no pack (the refusal stands)."""
    table = d.load_table()
    pins = json.loads(assets.PINS.read_text())["assets"]
    for arch, pack in (table.get(rows.ARCH_PACKS_KEY) or {}).items():
        if arch == "what":
            continue
        assert rows.arch_of(rows.capability_of(arch)) == arch
        assert pack["proven"], f"{arch}: a pack with no proven row"
        holds = [h for name in pack["pinned_in"] for h in pins[name]["holds"]]
        for target in pack["paths"].values():
            assert any(target.startswith(h) or h.startswith(target) for h in holds), (arch, target)
        for row, proof in pack["proven"].items():
            assert row in table["rows"] and proof.get("card") and proof.get("doors"), (arch, row)
            assert all(isinstance(v, str) and v for v in proof["doors"].values()), (arch, row)
            # no shipped pack admits a window longer than its proof ran
            assert set(proof.get("steps_max") or {}) == set(proof["doors"]), (arch, row)


def _shipped(tmp_path):
    """An empty shipped asset root: nothing for the identity check to compare."""
    like = tmp_path / "shipped"
    like.mkdir(exist_ok=True)
    return like


def _pack_tool():
    import importlib.util
    from pathlib import Path
    path = Path(__file__).resolve().parents[1] / "tools" / "ad_arch_pack.py"
    spec = importlib.util.spec_from_file_location("ad_arch_pack", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_pack_tool_repeats_its_bytes_and_a_family_fetches_only_its_own(tmp_path, capsys):
    """tools/ad_arch_pack.py packs the images and each plan apart, byte for byte the same on a second run, and the
    door's fetch rule takes a pack only when a row it runs reads under it: a 12.0 card never downloads the 9.0 files."""
    src = tmp_path / "built"
    for rel, data in {"sm_90/latest/kset/kset-d12/cubins/a.fatbin": b"A", "sm_90/latest/aux/split2.cubin": b"S",
                      "sm_90/latest/bundle/gen-B9/p8-sm_120.cubin": b"B",
                      "sm_90/plans/hrrrv5-x1.40962-20230331T12-e4/plan.json": b"{}"}.items():
        (src / rel).parent.mkdir(parents=True, exist_ok=True)
        (src / rel).write_bytes(data)
    proof = tmp_path / "proof.json"
    proof.write_text(json.dumps({ROW: {"card": "a 140 GB card", "doors": {"adjoint-test": "PASS"}}}))
    tool = _pack_tool()
    runs = []
    for out in ("o1", "o2"):
        assert tool.main(["--arch", "sm_90", "--from", str(src), "--like", str(_shipped(tmp_path)), "--out", str(tmp_path / out), "--proof", str(proof)]) == 0
        runs.append(json.loads(capsys.readouterr().out))
    assert runs[0] == runs[1]
    pins, entry = runs[0]["pins"], runs[0]["arch_packs"]["sm_90"]
    assert sorted(pins) == ["ad-arch-sm90-images-v1.tar.gz", "ad-arch-sm90-plan-hrrrv5-x1.40962-20230331T12-e4-v1.tar.gz"]
    assert entry["paths"]["latest/kset/kset-d12/"] == "sm_90/latest/kset/kset-d12/"
    assert entry["paths"]["latest/aux/split2.cubin"] == "sm_90/latest/aux/split2.cubin"
    all_pins = {"assets": {**json.loads(assets.PINS.read_text())["assets"], **pins}}
    table = d.load_table()
    table[rows.ARCH_PACKS_KEY] = {"sm_90": entry}
    row = table["rows"][ROW]
    reads = [v for k, v in row["assets"].items() if k not in ("grid", "oro")] + [row["example_plan"]]
    assert not [n for n in assets.wanted(all_pins, reads) if n in pins]                # the 12.0 card
    packed = rows.arch_row(table, ROW, row, "9.0", "adjoint-test")
    reads90 = [v for k, v in packed["assets"].items() if k not in ("grid", "oro")] + [packed["example_plan"]]
    assert set(pins) <= set(assets.wanted(all_pins, reads90))                          # the 9.0 card
    # a family with no proof is not packed at all: its refusal stands
    proof.write_text("{}")
    with pytest.raises(SystemExit):
        tool.main(["--arch", "sm_90", "--from", str(src), "--like", str(_shipped(tmp_path)), "--out", str(tmp_path / "o3"), "--proof", str(proof)])


# ---- the pack's own pins, image names and window lengths ------------------------------------------------------------
STORM = "hrrrv5-q3.96.38278.n40.60w91.30"


def _storm_pack(**proof):
    return {"pinned_in": ["ad-arch-sm90-test-v1.tar.gz"], "paths": {"latest/": "sm_90/latest/"},
            "proven": {STORM: dict({"card": "a 140 GB card", "doors": {"adjoint-test": "PASS (test receipt)"}}, **proof)}}


def test_a_window_longer_than_the_proof_is_refused_by_name_and_the_proven_one_runs(card90, monkeypatch, tmp_path):
    """THE BREAKAGE: a pack proven over one step admitted any window, and two steps read +355.9 roundings on the
    whole-state dot against a bar of 4 on a 9.0 card."""
    pack = _storm_pack(steps_max={"adjoint-test": 1}, steps_why={"adjoint-test": "two steps read over the bar there"})
    _with_pack(monkeypatch, pack)
    plan = ["--row", STORM, "--plan", str(tmp_path / "plan"), "--out", str(tmp_path / "o")]
    with pytest.raises(d.AdDoorError, match=r"proven for row hrrrv5-q3\S+ on such a card by adjoint-test over 1 step at "
                                            r"most \(two steps read over the bar there\); a window of 2 steps was not "
                                            r"proven there, so it is refused on this card\. Run it with --steps 1\. "
                                            r"Nothing was downloaded"):
        d.Context(_parse(["adjoint-test", "--steps", "2"] + plan), "adjoint-test")
    with pytest.raises(d.AdDoorError, match=r"a window of 3 steps was not proven there"):   # the row's default window
        d.Context(_parse(["adjoint-test"] + plan), "adjoint-test")
    monkeypatch.setattr(d, "refuse_row_not_in_pinned_assets", lambda *a, **k: (_ for _ in ()).throw(Reached()))
    with pytest.raises(Reached):
        d.Context(_parse(["adjoint-test", "--steps", "1"] + plan), "adjoint-test")
    assert card90 == []


def test_a_row_with_no_plan_recorded_on_the_family_is_refused_before_the_example_plan_is_fetched(card90, monkeypatch,
                                                                                               tmp_path):
    """THE BREAKAGE: the row's example plan (recorded on a 12.0 card) would be downloaded and only then refused."""
    _with_pack(monkeypatch, _storm_pack(steps_max={"adjoint-test": 1}))
    with pytest.raises(d.AdDoorError, match=r"hold no plan of row hrrrv5-q3\S+ recorded on such a card.*record one on "
                                            r"this card with --init \(this row's own start, under the asset root: "
                                            r"--init cases/q3\S+/init\.nc --case cases/q3\S+/case\.env\), or name one "
                                            r"recorded on such a card with --plan\. Nothing was downloaded"):
        d.Context(_parse(["adjoint-test", "--row", STORM, "--steps", "1", "--out", str(tmp_path / "o")]), "adjoint-test")
    assert card90 == []


def test_the_pack_gives_its_own_pins_and_image_names():
    """THE BREAKAGE: the mapped image kept the sm_120 file's sha256, so the 9.0 file was refused as "not the build the
    table pins"; and the radiation images were laid over names the 9.0 bundle does not hold."""
    table = d.load_table()
    row = table["rows"][STORM]
    before = copy.deepcopy(row)
    free = before["gradient_line"]["boundary_layer"]["routes"]["tape-free"]
    direct = free["images"]["AD_P3_DIRECT_IMAGE"]
    pack = _storm_pack()
    pack["paths"] = {"latest/": "sm_90/latest/", direct["path"]: "sm_90/latest/aux/bl-closure/direct90.cubin"}
    pack["pins"] = {direct["sha256"]: "9" * 64, before["param_bundle"]["sha256sums_sha256"]: "8" * 64}
    pack["image_names"] = {"p7/taumol.sm_120.cubin": "p7/taumol.sm_90.cubin"}
    table[rows.ARCH_PACKS_KEY] = {"sm_90": pack}
    out = rows.arch_row(table, STORM, row, "9.0", "adjoint-test")
    got = out["gradient_line"]["boundary_layer"]["routes"]["tape-free"]
    assert got["images"]["AD_P3_DIRECT_IMAGE"] == dict(direct, path="sm_90/latest/aux/bl-closure/direct90.cubin",
                                                       arch="sm_90", sha256="9" * 64)
    assert out["param_bundle"]["sha256sums_sha256"] == "8" * 64
    images = got["scheme_bundle"]["images"]
    assert "p7/taumol.sm_90.cubin" in images and "p7/taumol.sm_120.cubin" not in images
    assert images["p7/taumol.sm_90.cubin"]["path"] == "sm_90/latest/aux/rad-step/taumol.sm_120.cubin"
    # a pin the pack does not name stays the row's: the file is refused where it is read, never run unpinned
    assert images["p7/taumol.sm_90.cubin"]["sha256"] == free["scheme_bundle"]["images"]["p7/taumol.sm_120.cubin"]["sha256"]
    assert row == before


def test_the_pack_tool_writes_pins_and_refuses_a_door_without_its_window(tmp_path, capsys):
    table = d.load_table()
    free = table["rows"][STORM]["gradient_line"]["boundary_layer"]["routes"]["tape-free"]
    direct = free["images"]["AD_P3_DIRECT_IMAGE"]
    src = tmp_path / "built"
    for rel, data in {"sm_90/latest/aux/bl-closure/direct90.cubin": b"D90",
                      "sm_90/rows/hrrrv5-any/bundle-params/SHA256SUMS": b"sums"}.items():
        (src / rel).parent.mkdir(parents=True, exist_ok=True)
        (src / rel).write_bytes(data)
    extra = tmp_path / "extra.json"
    extra.write_text(json.dumps({"paths": {direct["path"]: "sm_90/latest/aux/bl-closure/direct90.cubin"},
                                 "image_names": {"p7/taumol.sm_120.cubin": "p7/taumol.sm_90.cubin"}}))
    proof = tmp_path / "proof.json"
    proof.write_text(json.dumps({STORM: {"card": "a 140 GB card", "doors": {"adjoint-test": "PASS"},
                                         "steps_max": {"adjoint-test": 1}}}))
    tool = _pack_tool()
    assert tool.main(["--arch", "sm_90", "--from", str(src), "--like", str(_shipped(tmp_path)), "--out", str(tmp_path / "o"), "--proof", str(proof),
                      "--extra", str(extra)]) == 0
    entry = json.loads(capsys.readouterr().out)["arch_packs"]["sm_90"]
    import hashlib
    assert entry["pins"][direct["sha256"]] == hashlib.sha256(b"D90").hexdigest()
    assert entry["pins"][table["rows"][STORM]["param_bundle"]["sha256sums_sha256"]] == hashlib.sha256(b"sums").hexdigest()
    assert entry["paths"][direct["path"]] == "sm_90/latest/aux/bl-closure/direct90.cubin"
    assert entry["image_names"] == {"p7/taumol.sm_120.cubin": "p7/taumol.sm_90.cubin"}
    table[rows.ARCH_PACKS_KEY] = {"sm_90": entry}
    assert rows.arch_row(table, STORM, table["rows"][STORM], "9.0", "adjoint-test", steps=1)["arch_pack"]["steps_max"] \
        == {"adjoint-test": 1}
    # a table entry is never written for a door that does not say how long a window it was proven over
    proof.write_text(json.dumps({STORM: {"card": "a 140 GB card", "doors": {"adjoint-test": "PASS"}}}))
    with pytest.raises(SystemExit, match="steps_max"):
        tool.main(["--arch", "sm_90", "--from", str(src), "--like", str(_shipped(tmp_path)), "--out", str(tmp_path / "o2"), "--proof", str(proof),
                   "--write"])


def test_a_folder_a_pack_pins_with_its_slash_holds_the_row_that_names_it_without(monkeypatch):
    """THE BREAKAGE: on a 9.0 card the front door (no --assets) refused the proven row: the pack pins each bundle as a
    folder with its slash, the row names the bundle without it."""
    monkeypatch.delenv("WOOF_HEX_AD_ASSETS", raising=False)
    monkeypatch.setattr(assets, "pinned_holds", lambda pins=None: ["meshes/m.grid.nc", "sm_90/latest/bundle/gen-B9/",
                                                                    "sm_90/latest/kset/k/"])
    row = {"assets": {"bundle": "sm_90/latest/bundle/gen-B9", "cubins": "sm_90/latest/kset/k/cubins",
                      "kernels": "sm_90/latest/kset/k/kernels.json"}}
    d.refuse_row_not_in_pinned_assets("r", row, {"bundle", "cubins", "kernels"}, None)   # held: not refused
    other = {"assets": {"bundle": "sm_90/latest/bundle/gen-B", "cubins": "sm_90/latest/kset/k/cubins"}}
    with pytest.raises(d.AdDoorError, match=r"reads sm_90/latest/bundle/gen-B from the asset root"):
        d.refuse_row_not_in_pinned_assets("r", other, {"bundle", "cubins"}, None)        # a neighbour is not held


def test_the_pack_tool_refuses_one_family_file_standing_in_for_shipped_images_that_differ(tmp_path, capsys):
    """THE BREAKAGE: the first 9.0 set held ONE MYNN-EDMF image set in every bundle while the shipped bundles hold two
    (the A bundles' source, the B9 bundles' source); the 120 km row ran another source's images under its own rows and
    its reverse stopped at 'P3 mode 1 failure slots: overflow 9' and 'oracle_ice_ruc_ice adjoint refused (failure code
    1)'. The pack tool refuses a family file that stands in for shipped images that differ, and packs nothing."""
    like, src = tmp_path / "shipped", tmp_path / "built"

    def put(path, data):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)

    for b, data in (("gen-A", b"A source, 12.0"), ("genA-gfrz", b"A source, 12.0"), ("gen-B9", b"B9 source, 12.0"),
                    ("genB9-gfrz", b"B9 source, 12.0")):
        put(like / f"latest/bundle/{b}/p3/rel.1.cubin", data)
        put(like / f"latest/bundle/{b}/p6/p6_seaice_sm_120.cubin", b"sea ice, 12.0")       # one file everywhere
        put(src / f"sm_90/latest/bundle/{b}/p3/rel.1.cubin", b"one set, 9.0")              # the 9.0 mistake
        put(src / f"sm_90/latest/bundle/{b}/p6/p6_seaice_sm_90.cubin", b"sea ice, 9.0")
    put(src / "sm_90/latest/aux/only90.cubin", b"no twin")
    proof = tmp_path / "proof.json"
    proof.write_text(json.dumps({ROW: {"card": "a 140 GB card", "doors": {"adjoint-test": "PASS"}}}))
    argv = ["--arch", "sm_90", "--from", str(src), "--like", str(like), "--out", str(tmp_path / "o"),
            "--proof", str(proof)]
    tool = _pack_tool()
    with pytest.raises(SystemExit) as stop:
        tool.main(argv)
    words = str(stop.value.code)
    assert "sm_90/latest/bundle/genB9-gfrz/p3/rel.1.cubin" in words
    assert "sm_90/latest/bundle/gen-A/p3/rel.1.cubin" in words
    assert "p6_seaice" not in words                       # one shipped file, one family file: right
    assert not (tmp_path / "o").exists()                  # nothing packed
    # each bundle's own source built for 9.0: packed, and the output says what was compared
    for b, data in (("gen-A", b"A, 9.0"), ("genA-gfrz", b"A, 9.0"), ("gen-B9", b"B9, 9.0"), ("genB9-gfrz", b"B9, 9.0")):
        put(src / f"sm_90/latest/bundle/{b}/p3/rel.1.cubin", data)
    capsys.readouterr()
    assert tool.main(argv) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["identity"] == {"checked": 8, "unpaired": ["latest/aux/only90.cubin"]}


def test_the_pack_tool_takes_a_named_stand_in_and_refuses_one_that_does_not_hold(tmp_path, capsys):
    """THE BREAKAGE: the 3 km kernel set ships rewritten reverse rows whose source and PTX are not kept (the image is
    machine code for one family), so no 9.0 code can be made from them; the set's record names, for each, the base
    image the rewrite reproduces word for word, and that one can be built for 9.0. Laid at the row's path it is another
    image's build: unnamed, the tool refuses it (the base image is one file under several rows). Named in EXTRA.json
    ``stand_ins`` with both shipped images' sha256, it is packed and the table entry says so; a stand-in whose shipped
    images are not the ones it names, or one for a path the pack does not hold, is refused and nothing is packed."""
    import hashlib
    like, src = tmp_path / "shipped", tmp_path / "built"

    def put(path, data):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)

    put(like / "latest/kset/k/cubins/flux.fatbin", b"rewritten row, 12.0")
    put(like / "latest/kset/k/cubins/scale.fatbin", b"base image, 12.0")
    put(like / "latest/kset/base/cubins/flux.fatbin", b"base image, 12.0")
    put(src / "sm_90/latest/kset/k/cubins/flux.fatbin", b"base image, 9.0")
    put(src / "sm_90/latest/kset/k/cubins/scale.fatbin", b"base image, 9.0")
    proof = tmp_path / "proof.json"
    proof.write_text(json.dumps({ROW: {"card": "a 140 GB card", "doors": {"adjoint-test": "PASS"}}}))
    extra = tmp_path / "extra.json"
    tool = _pack_tool()

    def run(stand_ins, out):
        extra.write_text(json.dumps({"stand_ins": stand_ins} if stand_ins is not None else {}))
        return tool.main(["--arch", "sm_90", "--from", str(src), "--like", str(like), "--out", str(tmp_path / out),
                          "--proof", str(proof), "--extra", str(extra)])

    with pytest.raises(SystemExit, match="stands in for shipped images that differ"):
        run(None, "o0")                                                   # unnamed: refused as before
    named = {"sm_90/latest/kset/k/cubins/flux.fatbin": {
        "for": hashlib.sha256(b"rewritten row, 12.0").hexdigest(), "is": hashlib.sha256(b"base image, 12.0").hexdigest(),
        "twin": "latest/kset/base/cubins/flux.fatbin", "why": "the set's record: every output word equal to the base"}}
    capsys.readouterr()
    assert run(named, "o1") == 0
    out = json.loads(capsys.readouterr().out)
    assert out["identity"]["stand_ins"] == [dict(named["sm_90/latest/kset/k/cubins/flux.fatbin"],
                                                 path="sm_90/latest/kset/k/cubins/flux.fatbin")]
    assert out["arch_packs"]["sm_90"]["stand_ins"] == out["identity"]["stand_ins"]
    for wrong, word in (({"is": "0" * 64}, "does not hold"), ({"for": "0" * 64}, "does not hold"),
                        ({"why": ""}, "does not hold"), ({"twin": "latest/kset/base/cubins/none.fatbin"}, "does not hold")):
        bad = {"sm_90/latest/kset/k/cubins/flux.fatbin": dict(named["sm_90/latest/kset/k/cubins/flux.fatbin"], **wrong)}
        with pytest.raises(SystemExit, match=word):
            run(bad, "o2")
        assert not (tmp_path / "o2").exists()
    with pytest.raises(SystemExit, match="the pack does not hold"):
        run(dict(named, **{"sm_90/latest/kset/k/cubins/other.fatbin": named["sm_90/latest/kset/k/cubins/flux.fatbin"]}), "o3")
    assert not (tmp_path / "o3").exists()


def test_a_route_whose_kernel_set_the_pack_serves_from_another_set_says_which_set_runs():
    """THE BREAKAGE: on a compute capability 9.0 card the 3 km row's default route printed 'this route runs the kernel
    set storm-bs5-lean2-astra2-dynE5-sp74-ddr (..., 27 rewritten backward kernels ...)' while the pack handed that
    route the images of storm-bs5-lean2-astra2-dyn6: the run's own line named kernels that did not run there."""
    paths = {"latest/kset/a-ddr/cubins": "sm_90/latest/kset/base/cubins",
             "latest/kset/a-ddr/kernels.json": "sm_90/latest/kset/base/kernels.json",
             "latest/kset/a/cubins": "sm_90/latest/kset/base/cubins", "latest/kset/base/": "sm_90/latest/kset/base/",
             "latest/aux/x.cubin": "sm_90/latest/aux/x.cubin"}
    assert rows.pack_kernel_sets(paths) == {"a": "base", "a-ddr": "base"}
    row = {"arch_pack": {"arch": "sm_90", "kernel_sets": rows.pack_kernel_sets(paths)}}
    words = rows.served_kernel_set_words(row, "this route runs the kernel set a-ddr (a, 27 rewritten backward kernels)")
    assert "kernel sets a, a-ddr from kernel set base" in words and "sm_90" in words
    one = rows.served_kernel_set_words(row, "this route runs the kernel set a-ddr")       # 'a' is not named there
    assert "kernel set a-ddr from kernel set base" in one
    assert rows.served_kernel_set_words(row, "this route runs the kernel set base") is None
    assert rows.served_kernel_set_words({"assets": {}}, "this route runs the kernel set a-ddr") is None   # shipped family
    # the row as it runs on such a card carries the map
    table = d.load_table()
    pack = _pack()
    pack["paths"]["latest/kset/another-set/cubins"] = "sm_90/latest/kset/kset-d12/cubins"
    table[rows.ARCH_PACKS_KEY] = {"sm_90": pack}
    out = rows.arch_row(table, ROW, table["rows"][ROW], "9.0", "adjoint-test", steps=1)
    assert out["arch_pack"]["kernel_sets"] == {"another-set": "kset-d12"}


def test_a_family_whose_proof_runs_held_more_card_memory_asks_for_what_they_held():
    """THE BREAKAGE: on a 143,771 MiB card of compute capability 9.0 the 3 km row's adjoint-test held 129,568 MiB over
    one step, 136,300 MiB over two and 141,818 MiB over fifteen, while the door admitted the card on the row's 12.0
    figure (96,600 MiB free): a 96 GB card of that family would have been admitted and run out of memory inside the
    window. The proof names what each run held, and the row as it runs on that family asks for it."""
    table = d.load_table()
    pack = _pack()
    proof = pack["proven"][ROW]
    proof["steps_max"] = {"adjoint-test": 15, "tangent": 2}
    proof["card_peak_mib"] = {"adjoint-test": {"1": 129568, "2": 136300, "15": 141818}, "tangent": {"1": 1000}}
    table[rows.ARCH_PACKS_KEY] = {"sm_90": pack}
    row = table["rows"][ROW]
    base = int(row["need_free_mib"])
    assert base < 129568

    def need(door, steps):
        return rows.arch_row(table, ROW, row, "9.0", door, steps=steps)["need_free_mib"]

    assert need("adjoint-test", 1) == 129568 and need("adjoint-test", 2) == 136300
    assert need("adjoint-test", 3) == 141818 and need("adjoint-test", 15) == 141818     # the next longer run's figure
    assert need("tangent", 1) == base            # a run that held less than the row's own figure does not lower it
    assert need("tangent", 2) == base            # no run of that length or longer was measured: the row's figure
    assert rows.arch_row(table, ROW, row, "12.0", "adjoint-test", steps=15) is row     # the shipped family: unchanged
    said = rows.arch_row(table, ROW, row, "9.0", "adjoint-test", steps=15)["arch_pack"]
    assert said["card_held_mib"] == {"mib": 141818, "steps": 15}
    assert rows.pack_card_need(None, 3) is None and rows.pack_card_need({"2": 5}, 3) is None

