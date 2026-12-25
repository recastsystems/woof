"""A region's first guess carries the moisture its switch reads, on every source row and both series; a dry first
guess or a dry boundary series is refused by name.

THE BREAKAGE THIS PREVENTS (woof hex 0.4.12 to 0.6.1 and the 0.7.0 candidate db4fa5193, found 29 Nov 2026, the documented
`woof hex regional --point 46.25,-93.65 --source rrfs --cycle 2026-11-25T18 --hours 3`): the plan put only the
start row on its road (regional_door.on_its_road). The RRFS start's default GFS boundaries travelled gfs's mapped
composition road, which writes SPECHUMD and no RH, while the boundary stage passed the table road's
`use_spechumd: no`. rw_mpas_lbc then formed qv from the absent RH, so lbc_qv was 0 at every cell and level of every
boundary file, and the boundary zone dried out (Minneapolis 2 m dewpoint 17 -> -93 F in 3 h). The same pairing
reached `--boundary-source gfs` under any start, and `--source gfs` with --source-parameters or a storm merge. The
composition road also wrote 3-hourly boundaries under a plan that asked for hourly ones.
"""
from __future__ import annotations

import argparse
import stat
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

from woof.hex import hrrr_intermediate as hi
from woof.hex import regional_door as door
from woof.hex.cli import build_parser
from woof.hex.init_sources import InitSourceRefusal, load_table, resolve_vtable

CYCLE = "2026-11-25T18"
MINNEAPOLIS = "46.25,-93.65"
#: Inside ICON-EU and ICON-D2.
EUROPE = "50.0,10.0"
# The REFS member rows of NOAA's other maps plan at a region inside their own map (the regions measured there).
OWN_MAP = {"rrfs-ens-ak": ("61.2,-149.9", "220"), "hrrr-ak": ("61.2,-149.9", "220"), "rrfs-ens-hi": ("21.05,-157.55", "90"),
           "rrfs-ens-pr": ("18.3,-66.5", "180")}
TABLE = load_table()
ROWS = {row["id"]: row for row in TABLE["sources"]}
#: Rows with a first guess of their own (the blend rows run their outside row).
GUESSED = sorted(row_id for row_id, row in ROWS.items() if row.get("first_guess"))
GLOBAL = [row_id for row_id in GUESSED if ROWS[row_id].get("coverage", "global") == "global"]


def _vtable_humidity(row) -> set[str]:
    """The humidity fields a table road's Vtable writes (the WPS name column)."""
    names = set()
    for line in resolve_vtable(row).read_text(encoding="utf-8").splitlines():
        cells = [cell.strip() for cell in line.split("|")]
        if len(cells) > 4 and cells[4] in ("RH", "SPECHUMD"):
            names.add(cells[4])
    return names


def _road_humidity(summary) -> set[str]:
    """The humidity fields the road a plan names for a series writes.

    The table road decodes through the row's Vtable. Every intermediate-door road (gfs's mapped composition, the
    packaged RRFS, GEM and HAFS rows, the projected HRRR row) writes SPECHUMD and RH only where its GRIB carries one,
    so only a switch that falls back to RH (``yes``) is safe on it."""
    if summary["intermediate_row"] is None:
        return _vtable_humidity(ROWS[summary["id"]])
    return {"SPECHUMD"}


def _assert_series_moist(summary, what):
    held = _road_humidity(summary)
    switch = summary["first_guess"]["use_spechumd"]
    reads = {"RH"} if switch == "no" else {"RH", "SPECHUMD"}
    assert held & reads, (f"{what} {summary['id']} travels the "
                          f"{'table' if summary['intermediate_row'] is None else summary['intermediate_row']} road, "
                          f"which writes {sorted(held)}, under use_spechumd {switch}: its qv would be 0")


#: A retired model is planned at a cycle it has (the NAM ended on 3 Nov 2026).
OWN_CYCLE = {"nam": "2026-04-01T12"}


def _plan(tmp_path, *words):
    cycle = next((OWN_CYCLE[word] for word in words if word in OWN_CYCLE), CYCLE)
    return door.plan(build_parser().parse_args(
        ["regional", "--cycle", cycle, "--hours", "3", "--work-dir", str(tmp_path / "run"), *words]))


def _plans(tmp_path):
    """Every pairing a user can ask for: each row as the start (plain and asking for composition), the RRFS start
    with each boundary row it may take, and the HRRR start with every global row as its boundaries."""
    asks = [("--source", "rrfs")] + [("--source", "rrfs", "--boundary-source", b)
                                     for b in ROWS["rrfs"]["boundaries"]["selectable"]]
    asks += [("--source", "hrrr", "--boundary-source", b) for b in GLOBAL]
    asks += [("--source", row_id, "--source-parameters", "storm=none") for row_id in GLOBAL]
    asks += [("--source", row_id) for row_id in GUESSED]
    planned, refused = [], []
    for ask in asks:
        rows = [ask[i + 1] for i, word in enumerate(ask) if word in ("--source", "--boundary-source")]
        where = EUROPE if any(ROWS[r].get("coverage") == "limited_area" and r.startswith("icon") for r in rows)             else MINNEAPOLIS
        reach = ()
        own = next((OWN_MAP[r] for r in rows if r in OWN_MAP), None)
        if own is not None:
            where, reach = own[0], ("--radius-km", own[1])
        member = ("--member", "1") if any(ROWS[r].get("members") is not None for r in rows) else ()
        try:
            planned.append((ask, _plan(tmp_path, "--point", where, *reach, *ask, *member)))
        except (door.RegionalRefusal, InitSourceRefusal) as refusal:  # a row refused for this point or cycle
            refused.append((ask, str(refusal)))
    return planned, refused


def _engine_too_old(why: str) -> bool:
    """A row whose compose needs a newer woof than this install is refused at plan by name; that is its road."""
    return "or later for the member compose; this install has woof" in why


def test_every_series_of_every_pairing_reads_a_moisture_field_its_road_writes(tmp_path):
    planned, refused = _plans(tmp_path)
    asked = {ask for ask, _ in planned}
    # Every hand-written row is planned; only the generated research rows (a licence opt-in, or declared refused)
    # stop at their own refusal here.
    unplanned = [(ask, why) for ask, why in refused if not any(word.startswith("earth2-") for word in ask)
                 and not _engine_too_old(why)]
    assert not unplanned, unplanned
    # The pairings of the 29 Nov defect are among those planned here, so this test cannot pass by refusing them.
    assert {("--source", "rrfs"), ("--source", "hrrr", "--boundary-source", "gfs"),
            ("--source", "gfs", "--source-parameters", "storm=none"), ("--source", "gfs")} <= asked
    for ask, value in planned:
        _assert_series_moist(value["source"], f"{' '.join(ask)}: the start")
        if value["split_boundary"]:
            _assert_series_moist(value["boundary_source"], f"{' '.join(ask)}: the boundaries")
        else:
            # One met directory: the boundaries read the start's own series, so they name its road and first guess.
            assert value["boundary_source"] == value["source"], f"{' '.join(ask)}: the boundaries name another road"


def test_the_rrfs_doors_gfs_boundaries_take_gfss_table_road_at_the_plans_hourly_step(tmp_path):
    value = _plan(tmp_path, "--point", MINNEAPOLIS, "--source", "rrfs", "--boundary-source", "gfs")
    start, boundary = door._met_series(value)
    assert boundary["source"] == {**boundary["source"], "id": "gfs", "intermediate_row": None}
    assert boundary["source"]["first_guess"]["use_spechumd"] == "no" and "RH" in _vtable_humidity(ROWS["gfs"])
    assert value["boundary_interval_hours"] == 1 and boundary["boundary_series"]
    # Asking for composition keeps the mapped road, with that road's own first guess.
    asked = _plan(tmp_path, "--point", MINNEAPOLIS, "--source", "rrfs", "--boundary-source", "gfs",
                  "--source-parameters", "storm=none")
    assert asked["boundary_source"]["intermediate_row"] == "gfs"
    assert asked["boundary_source"]["first_guess"] == ROWS["gfs"]["intermediate"]["first_guess"]


def test_a_split_boundary_series_takes_no_cold_land_donor_on_any_hour(tmp_path, monkeypatch):
    value = _plan(tmp_path, "--point", MINNEAPOLIS, "--source", "rrfs", "--boundary-source", "gfs")
    _, boundary = door._met_series(value)
    seen = []

    class Done(Exception):
        pass

    def run(argv, **kwargs):
        seen.append([str(item) for item in argv])
        raise Done()

    monkeypatch.setattr(door.subprocess, "run", run)
    with pytest.raises(Done):
        door._stage_intermediate_from_table(argparse.Namespace(workers=1), boundary,
                                            argparse.Namespace(note=lambda text: None))
    assert seen
    for argv in seen:
        assert argv[argv.index("--source") + 1] == "gfs" and argv[argv.index("--soil-remap") + 1] == "off"


# ---------------------------------------------------------------------------
# the refusals, on a boundary intermediate of the 29 Nov case's shape
# ---------------------------------------------------------------------------
#: The real GFS boundary intermediate of that command (gfs's mapped composition, cycle 2026-11-25T18, valid
#: 2026-11-25_21, 24 x 18 points at 0.25 degrees from 44 N 96.5 W): its 27 fields (SPECHUMD, no RH), and its 925 hPa
#: SPECHUMD and TT at 46.0-46.25 N, 93.75-93.5 W (south row first).
REAL_FIELDS = ("GHT", "LANDSEA", "PMSL", "PRES", "PSFC", "QCLOUD", "QGRAUP", "QICE", "QRAIN", "QSNOW", "SEAICE",
               "SKINTEMP", "SM000010", "SM010040", "SM040100", "SM100200", "SNOW", "SOILHGT", "SPECHUMD", "SST",
               "ST000010", "ST010040", "ST040100", "ST100200", "TT", "UU", "VV")
REAL_925 = {"SPECHUMD": [[0.000882, 0.000834], [0.001156, 0.001133]],
            "TT": [[270.886505, 270.926514], [270.606506, 270.546509]]}


def _boundary_intermediate(path: Path, fields=REAL_FIELDS, hour=21) -> Path:
    target = hi.LatLonTarget(south=46.0, west=-93.75, dlat=0.25, dlon=0.25, nx=2, ny=2)
    records = [{"field": name, "units": "-", "description": name, "level": 92500.0,
                "values": np.asarray(REAL_925.get(name, [[1.0, 1.0], [1.0, 1.0]]), dtype=np.float32)}
               for name in fields]
    hi.write_intermediate(path, records, valid_time=datetime(2026, 11, 25, hour), forecast_hour=float(hour - 18),
                          map_source="ncep-gfs", target=target)
    return path


def test_a_spechumd_only_first_guess_is_refused_under_no_and_read_under_yes(tmp_path):
    met = _boundary_intermediate(tmp_path / "boundary-21")
    refusal = hi.first_guess_moisture_refusal([met], "no")
    assert refusal and "SPECHUMD and no RH" in refusal and "use_spechumd yes" in refusal and "-93 F" in refusal
    assert hi.first_guess_moisture_refusal([met], "yes") is None
    with_rh = _boundary_intermediate(tmp_path / "with-rh", fields=REAL_FIELDS + ("RH",))
    assert hi.first_guess_moisture_refusal([with_rh], "no") is None
    # The init door reads the same rule off its own inventory.
    assert "SPECHUMD and no RH" in hi.moisture_switch_refusal(met, REAL_FIELDS, "no")


ENGINE = """#!{python}
import sys
from pathlib import Path
from netCDF4 import Dataset
argv = sys.argv[1:]
out = Path(argv[argv.index("--out-dir") + 1])
Path(argv[argv.index("--receipt") + 1]).write_text("{{}}")
for i, word in enumerate(argv):
    if word == "--interval":
        when = argv[i + 1].split("=")[0]
        with Dataset(out / ("lbc." + when.replace(":", ".") + ".nc"), "w") as ds:
            ds.createDimension("nCells", 4); ds.createDimension("nVertLevels", 3)
            qv = ds.createVariable("lbc_qv", "f4", ("nCells", "nVertLevels"))
            qv[:] = {qv}
"""


def _lbc_arguments(tmp_path, *, use_spechumd, qv):
    engine = tmp_path / "rw_mpas_lbc"
    engine.write_text(ENGINE.format(python=sys.executable, qv=qv))
    engine.chmod(engine.stat().st_mode | stat.S_IXUSR)
    met = tmp_path / "met"
    met.mkdir()
    _boundary_intermediate(met / "boundary-18", hour=18)
    _boundary_intermediate(met / "boundary-21", hour=21)
    grid = tmp_path / "init.nc"
    grid.write_bytes(b"g" * 64)
    return argparse.Namespace(
        lbc_exe=engine, grid=grid, met_dir=met, out_dir=tmp_path / "lbc", start_time="2026-11-25_18:00:00",
        stop_time="2026-11-25_21:00:00", nfglevels=34, extrap_airtemp="lapse-rate", use_spechumd=use_spechumd,
        theta_adv_order=3, coef_3rd_order=0.25, oned_underflow="preserve", physics_mode="exact", stream=False,
        workers=1)


def test_the_boundary_door_refuses_the_29_nov_pairing_before_the_engine_runs(tmp_path):
    arguments = _lbc_arguments(tmp_path, use_spechumd="no", qv="0.0024")
    with pytest.raises(hi.IntermediateRefusal, match="SPECHUMD and no RH"):
        hi.run_lbc(arguments)
    assert not list((tmp_path / "lbc").glob("lbc.*")) if (tmp_path / "lbc").exists() else True


def test_an_all_zero_boundary_series_is_refused_and_set_aside(tmp_path):
    arguments = _lbc_arguments(tmp_path, use_spechumd="yes", qv="0.0")
    with pytest.raises(hi.IntermediateRefusal, match="lbc_qv = 0 at every cell"):
        hi.run_lbc(arguments)
    out = tmp_path / "lbc"
    assert not list(out.glob("lbc.*.nc")) and len(list(out.glob("lbc.*.nc.dry-refused"))) == 2
    assert not (out / "lbc-door-receipt.json").exists()


def test_a_moist_boundary_series_is_written_as_before(tmp_path):
    assert hi.run_lbc(_lbc_arguments(tmp_path, use_spechumd="yes", qv="0.0024")) == 0
    assert len(list((tmp_path / "lbc").glob("lbc.*.nc"))) == 2


def test_a_moist_series_with_a_few_tiny_negative_values_is_written(tmp_path):
    """Only a series whose every value is 0 is refused: a moist one may hold a few tiny negative values on its outer
    ring (an RRFS preset run held down to -0.027 g/kg in 0.044 % of them at hour 0)."""
    qv = "[[0.0024, 0.0023, 0.0022], [-0.000027, 0.0021, 0.0020], [0.0024, 0.0, 0.0019], [0.0018, -0.00001, 0.0016]]"
    assert hi.run_lbc(_lbc_arguments(tmp_path, use_spechumd="yes", qv=qv)) == 0
    assert len(list((tmp_path / "lbc").glob("lbc.*.nc"))) == 2 and not list((tmp_path / "lbc").glob("*.dry-refused"))
