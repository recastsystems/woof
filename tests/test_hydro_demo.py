"""``woof hydro demo`` runs the river route every user has; through 3.0.19 its only demo always refused."""
import json
from pathlib import Path
import tomllib

import pytest

from woof import hydro_demo


def test_the_river_data_of_every_demo_has_a_verified_licence():
    from woof.hydro.door import covered_fraction
    providers = json.loads((hydro_demo.TABLE.parent / "fabric-providers.v1.json").read_text(encoding="utf-8"))["providers"]
    for row in hydro_demo.examples().values():
        lat, lon = row["center"]
        half = row["extent_km"] / 2 / 111.
        points = [(lat + a * half, lon + b * half * 1.2) for a in (-1, 0, 1) for b in (-1, 0, 1)]
        ready = [p["id"] for p in providers if p["data_licence"]["status"] == "verified"
                 and covered_fraction(p["coverage"], points) == 1.0]
        assert "conus-nhdplus-v21" in ready and "hydro-world-global" in ready


def _demo(tmp_path, monkeypatch, *options):
    from woof import cli
    seen, real = [], cli.main

    def main(argv):
        seen.append(list(argv))
        return real(argv) if argv[0] == "domain" or argv[:2] == ["hydro", "demo"] else 0

    monkeypatch.setattr(cli, "main", main)
    code = cli.main(["hydro", "demo", *options, "--outdir", str(tmp_path / "demo"), "--vram-gib", "12"])
    return code, seen[1:]


@pytest.mark.parametrize("options, second", [
    ((), "go"), (("lower-colorado-tx", "--dry-run"), "go"), (("--prepare-only",), "hydro")])
def test_the_demo_sets_up_the_basin_and_hands_it_to_the_river_route(tmp_path, monkeypatch, options, second):
    code, (domain, follow) = _demo(tmp_path, monkeypatch, *options)
    assert code == 0 and domain[0] == "domain" and follow[0] == second
    config = Path(domain[domain.index("--out") + 1])
    document = tomllib.loads(config.read_text(encoding="utf-8"))
    # HRRR's own grid points decide the centre to within one of its 3 km cells.
    assert (document["projection"]["ref_lat"], document["projection"]["ref_lon"]) == pytest.approx((30.05, -97.3), abs=0.03)
    assert document["fetch"]["source"] == "hrrr" and document["experiment"]["run_seconds"] == 12 * 3600
    # A land surface the river route couples to.
    assert document["shared"]["sf_surface_physics"] in (2, 3, 4)
    if second == "go":
        assert follow[1:4] == [str(config), "--hydro", "on"]
        assert ("--dry-run" in follow) == ("--dry-run" in options)
    else:
        assert follow == ["hydro", "ahead", str(config)]


def test_a_stopped_step_stops_the_demo_with_its_code(tmp_path, monkeypatch, capsys):
    from woof import cli
    real = cli.main
    monkeypatch.setattr(cli, "main", lambda argv: real(argv) if argv[:2] == ["hydro", "demo"] else 7)
    assert cli.main(["hydro", "demo", "--outdir", str(tmp_path)]) == 7
    assert "woof domain stopped with code 7" in capsys.readouterr().err


def test_a_settings_file_with_ordered_stages_reads_back(tmp_path):
    from woof import numerics
    from woof.hydro.config import configure, resolve_configuration
    from woof.hydro.runtime import read_settings, resolve_settings

    row = resolve_configuration("ngen-shipped-noah-pet-cfe-48h").as_dict()
    settings = {"enabled": True, "realization": row["id"],
                "settings_bindings": {name: f"/prepared/{name}" for name in row["settings_parameters"]},
                "stages": row["settings"]["stages"]}

    def value(item):
        if isinstance(item, dict):
            return "{ " + ", ".join(f"{json.dumps(k)} = {value(v)}" for k, v in item.items()) + " }"
        if isinstance(item, list):
            return "[" + ", ".join(map(value, item)) + "]"
        return json.dumps(item)

    path = tmp_path / "hydro.toml"
    path.write_text("[hydro]\n" + "".join(f"{k} = {value(v)}\n" for k, v in settings.items()), encoding="utf-8")
    assert tomllib.loads(path.read_text(encoding="utf-8")) == {"hydro": settings}
    parsed = read_settings(path)
    parsed.pop("settings_path")
    assert resolve_settings(parsed) == configure(dict(settings, numerics=numerics.mode()))
