"""`--source rap` and `--source ifs` mean the model's finest files on the dates that have them."""
from datetime import datetime
from types import SimpleNamespace

import pytest

from woof import fetch, source_adapters
from woof.source_adapters import canonical_source_token, typed_source, written_source_name


@pytest.mark.parametrize("name,cycle,source", [
    ("rap", "2026-12-14T18", "rap13"), ("RAP", "latest", "rap13"), ("rap", "2020-05-01T00", "rap"),
    ("rap-awip32", "2026-12-14T18", "rap"), ("rap13", "2026-12-14T18", "rap13"),
    ("ifs", "2026-12-18T12", "ecmwf-open-data-0p1"), ("ecmwf", datetime(2026, 12, 18), "ecmwf-open-data-0p1"),
    ("ifs", "2026-10-20T06", "ecmwf-open-data"), ("ecmwf-open-data", "2026-12-18T12", "ecmwf-open-data"),
    ("gfs", "2026-12-18T12", "gfs")])
def test_a_typed_name_means_the_finest_files_of_its_date(name, cycle, source, monkeypatch):
    assert canonical_source_token(typed_source(name, cycle)[0]) == source
    seen = []
    monkeypatch.setattr(fetch, "_fetch_main", lambda args: seen.append(args.source) or 0)
    fetch.fetch_main(SimpleNamespace(source=fetch.source_argument(name), cycle=cycle))
    assert seen == [source]


def test_the_choice_is_said_and_names_the_other_files():
    _, said = typed_source("rap", "2026-12-14T18")
    assert "13 km" in said and "--source rap-awip32" in said
    _, said = typed_source("ifs", "2026-10-01T00")
    assert "0.25 degree" in said and "2026-10-20 12Z" in said
    assert typed_source("gfs", "2026-10-01T00")[1] is None


def test_a_saved_source_keeps_its_files():
    """A configuration that says rap was prepared from the 32 km files."""
    from woof.go_cli import fetch_command, fetch_request
    assert fetch_request({"source": "rap", "cycle": "2026-12-14T18"})["source"] == "rap"
    for source in ("rap", "rap13", "ecmwf-open-data", "gfs"):
        typed = written_source_name(source)
        assert canonical_source_token(typed_source(typed, "2026-12-14T18")[0]) == source


def test_every_name_leads_to_two_runnable_rows():
    for name, row in source_adapters._publication_names().items():
        for key in ("source", "otherwise"):
            assert source_adapters.get_source_adapter(row[key]).runnable, name
        assert canonical_source_token(name) == canonical_source_token(row["otherwise"])


def test_the_wizard_writes_the_sharp_source(tmp_path, capsys):
    from woof.cli import main
    out = tmp_path / "a.toml"
    common = ["domain", "--point=38.5,-97.5", "--hours", "3", "--root-dx", "3", "--ladder", "auto", "--vram-gib", "24", "--cycle", "2026-12-14T18", "--out", str(out)]
    main([*common, "--source", "rap"])
    assert 'source = "rap13"' in out.read_text() and "rap-awip32" in capsys.readouterr().out
