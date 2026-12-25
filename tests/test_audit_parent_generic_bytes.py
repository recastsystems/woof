"""Candidate byte controls generated only by original audit-parent emitters.

Copy this test into tests/ and the matrix plus generated historical output
folders into tests/fixtures/generic_byte_controls/. Generation receipts must
name the old Git objects; candidate runs only consume those existing pins.
"""
from datetime import datetime
import hashlib
import re
import json
from pathlib import Path
import tomllib

import pytest

from woof.domain_wizard import render_config
from woof.namelist_import import import_namelists
from ishmael_retirement import requested_by_own_number, without_retired_line
from wrf_clock_lines import without_wrf_clock_lines
from woof_engine_spelling import engine_spelling


FIXTURES = Path(__file__).parent / "fixtures/generic_byte_controls"
PARENTS = (
    "425e3e068012eafae8d9e6f4ccfb1249151ae91e",  # sfclay audit parent
    "1077c6e8abe502aab59de103d7e6d70dbb8588a1",  # fixed and vadv audit parent
    "32261e42e85fadb9fa4b934f65aba0a22586d5f1",  # dycore audit parent
)
NAMELISTS = (
    "omitted_legacy_defaults", "explicit_vertical_order3",
    "ordinary_fixed60_triplet", "ruc_monthly_omitted", "ruc_monthly_false0",
)
RECIPES = ("gfs", "era5", "rap", "rrfs")


def controls(parent):
    payload = (FIXTURES / "generic-matrix.json").read_bytes()
    pins = json.loads((FIXTURES / parent / "historical-pins.json").read_bytes())
    assert pins["mode"] == "baseline"
    assert pins["audit_parent"] == parent
    assert hashlib.sha256(payload).hexdigest() == pins["matrix_sha256"]
    assert set(pins["cases"]) == {
        *("namelist/" + name for name in NAMELISTS),
        *("recipe/" + source for source in RECIPES),
    }
    matrix = json.loads(payload)
    # The pinned namelists asked for ISHMAEL (55), refused by name since
    # 2026-10-12; every test that imports them asks for Morrison by its own
    # number instead (tests/ishmael_retirement.py).
    for documents in matrix["namelists"].values():
        documents["input"] = requested_by_own_number(documents["input"])
    return matrix, pins


#: Lines an imported namelist gained after these parents were pinned, each
#: from a capability lane that added a default-on key the importer always
#: states: d4ce97c6bbc (GPU eclipse shortwave, RunConfig ra_sw_eclipse = 1)
#: and 97e9a3ca061 (GPU HAILCAST diagnostic, hailcast_opt = -1 automatic,
#: haildt = 60 s); and 08240824a6 (3.0.20), by which an imported WRF setup
#: keeps its sea ice as WRF does (namelist_import.IMPORTED_WRF_SETTINGS).
#: Each must appear exactly once; nothing else may move.
IMPORT_CAPABILITY_LINES = (
    "ra_sw_eclipse = 1\n", "hailcast_opt = -1\n", "haildt = 60.0\n",
    "seaice_prognostic = false\n",
)


def without_import_capability_lines(candidate):
    lines = candidate.splitlines(keepends=True)
    for line in IMPORT_CAPABILITY_LINES:
        assert lines.count(line) == 1, line
        lines.remove(line)
    return "".join(lines)


def assert_old_bytes(parent, pins, key, candidate):
    candidate = engine_spelling(candidate)
    expected = pins["cases"][key]
    path = Path(expected["file"])
    assert len(path.parts) == 1 and path.suffix == ".toml"
    old = (FIXTURES / parent / path).read_bytes()
    assert len(old) == expected["bytes"]
    assert hashlib.sha256(old).hexdigest() == expected["sha256"]
    # A fixed-step WRF namelist gained the D8 pinned-clock block in 2.8.9;
    # everything else is the parent's bytes.
    if key.startswith("namelist/"):
        # ... and, for an imported namelist, exactly the two lines the
        # 2026-10-12 door rule changed: the retired ISHMAEL header row and
        # the omitted lid, now WRF's open top.
        old = without_retired_line(old)
        candidate = without_import_capability_lines(candidate)
    if key.startswith("recipe/"):
        old = old_without_physics_line(old)
    assert without_wrf_clock_lines(candidate).encode("utf-8") == old


#: Lines a recipe emission gained after these parents were pinned, by
#: source.  e19441c1e gave RAP the operational fork's request row (RAP runs
#: the same WRF 3.9 fork as HRRR), so an authored rap recipe states the
#: fork's surface-layer generation in [shared].  The matrix recipe is not
#: mp_physics = 28, so the fork Thompson keys stay scoped out of it.
FORK_GENERATION_LINES = {"rap": ('mynn_sfclay_variant = "gsl_wrf39"\n',)}

#: The line a recipe whose land is RUC (sf_surface_physics = 3) gained after
#: these parents were pinned, from any source: fix/ruc-qvg-authoring-air
#: authors the RUC air cold start (physics_source_defaults.
#: AUTHORED_RUC_DEFAULTS) into [shared].  A non-RUC recipe must not carry it.
RUC_AUTHORING_LINE = 'ruc_qvg_cold_start = "air"\n'

#: What a RUC recipe gained in 3.0.20 (88ffd6cf2f, 422f333462): every RUC
#: suite runs HRRR's land settings from every start, written into [shared]
#: with the header's note on the snow scheme.
RUC_HRRR_LAND_LINES = (
    "# SNOW: snow on land runs HRRR's scheme (ruc_snow = \"wrf_45\"), every RUC\n",
    "# suite's default from every start; ruc_snow = \"wrf_461\" in the file brings\n",
    "# back WRF 4.6.1's.\n",
    'ruc_irrigation = "wrf_45"\n', 'ruc_snow = "wrf_45"\n',
    "rdlai2d = true\n", "usemonalb = true\n",
)

#: 3.0.20 opened the model top (WRF's open top is the default, top_lid =
#: false), and the wizard states it where the parents stated the old lid.
OPEN_TOP_LINE, PINNED_LID_LINE = "top_lid = false\n", "top_lid = true\n"


def uh_layers_line(shared):
    """The line every wizard recipe gained after these parents were pinned:
    feat/uh-layers (3.0.0) writes the 0-1/0-2/0-3 km UH maxima beside
    nwp_diagnostics, on with it and off with it (domain_wizard turns both off
    when a history cadence has no whole-minute NWP window)."""
    return f"uh_layers = {1 if shared.get('nwp_diagnostics') == 1 else 0}\n"


#: The table a GFS-route recipe gained after these parents were pinned: door
#: item 7 (3.0.2) writes the lake-ice choice into [ingest], since such a file
#: has no [case_data], the only table that carried it before.
LAKE_ICE_TABLE = re.compile(
    r'\n# Lake ice: [^\n]*\n\[ingest\]\nlake_ice = "observed"\n')


def without_lake_ice_table(source, candidate):
    from woof.runplan import prepares_on_gfs_route

    found = LAKE_ICE_TABLE.findall(candidate)
    if not prepares_on_gfs_route(source):
        assert not found and "[ingest]" not in candidate
        return candidate
    assert len(found) == 1, candidate
    assert tomllib.loads(candidate)["ingest"] == {"lake_ice": "observed"}
    return LAKE_ICE_TABLE.sub("", candidate)


def assert_old_recipe_bytes(parent, pins, source, candidate):
    """The parent's recipe bytes, plus exactly the fork-generation lines,
    on RUC land the RUC air cold-start line, and on the GFS route the
    lake-ice table."""
    lines = candidate.splitlines(keepends=True)
    shared = tomllib.loads(candidate)["shared"]
    for line in FORK_GENERATION_LINES.get(source, ()):
        assert lines.count(line) == 1, line
        key = line.split(" = ")[0]
        assert shared[key] == tomllib.loads(line)[key], line
        lines.remove(line)
    assert_old_bytes(parent, pins, "recipe/" + source,
                     without_recipe_capability_lines(source, "".join(lines)))


#: The header line every recipe emission reworded after these parents were
#: pinned: "# PHYSICS:" names each scheme by the configuration editor's label
#: (New Tiedtke cumulus, MYNN PBL, RUC land-surface model) where it printed
#: "parameterized cumulus" and bare switch numbers.  One line, taken out of
#: both sides; the switches themselves are still the parent's bytes.
PHYSICS_LINE = re.compile(r"^# PHYSICS: [^\n]*\n", re.M)


def without_physics_line(text):
    found = PHYSICS_LINE.findall(text)
    assert len(found) == 1, text
    return PHYSICS_LINE.sub("", text)


def old_without_physics_line(old: bytes) -> bytes:
    return without_physics_line(old.decode("utf-8")).encode("utf-8")


def without_recipe_capability_lines(source, candidate):
    """A recipe emission without exactly the lines every wizard recipe
    gained after these parents were pinned, whatever the source row adds:
    on RUC land the RUC air cold-start line, the UH-layers line, on the
    GFS route the lake-ice table, and the reworded PHYSICS header line
    (:data:`PHYSICS_LINE`).  Byte controls pinned by other parents of
    the same era take out the same lines (and nothing more)."""
    candidate = without_lake_ice_table(source, candidate)
    lines = candidate.splitlines(keepends=True)
    shared = tomllib.loads(candidate)["shared"]
    if shared.get("sf_surface_physics") == 3:
        assert lines.count(RUC_AUTHORING_LINE) == 1
        assert shared["ruc_qvg_cold_start"] == "air"
        lines.remove(RUC_AUTHORING_LINE)
        for line in RUC_HRRR_LAND_LINES:
            assert lines.count(line) == 1, line
            lines.remove(line)
    else:
        assert RUC_AUTHORING_LINE not in lines
        assert not set(RUC_HRRR_LAND_LINES) & set(lines)
    assert lines.count(OPEN_TOP_LINE) == 1 and shared["top_lid"] is False
    lines[lines.index(OPEN_TOP_LINE)] = PINNED_LID_LINE
    uh_line = uh_layers_line(shared)
    assert lines.count(uh_line) == 1, uh_line
    assert shared["uh_layers"] == shared["nwp_diagnostics"]
    lines.remove(uh_line)
    return without_physics_line("".join(lines))


@pytest.mark.parametrize("parent", PARENTS)
@pytest.mark.parametrize("case", NAMELISTS)
def test_non_hrrr_imported_config_bytes_match_original_audit_parent(parent, case, tmp_path):
    matrix, pins = controls(parent)
    documents = matrix["namelists"][case]
    wps, inp = tmp_path / "namelist.wps", tmp_path / "namelist.input"
    wps.write_text(documents["wps"], encoding="utf-8")
    inp.write_text(documents["input"], encoding="utf-8")
    # The recorded parent wrote RTE+RRTMGP for radiation 4 on its own; today
    # it is asked for (an import that says nothing keeps WRF's RRTMG).
    emitted, _ = import_namelists(wps, inp, rrtmg_variant="rte-rrtmgp")
    assert_old_bytes(parent, pins, "namelist/" + case, emitted)


@pytest.mark.parametrize("parent", PARENTS)
@pytest.mark.parametrize("source", RECIPES)
def test_non_hrrr_recipe_bytes_match_original_audit_parent(parent, source):
    matrix, pins = controls(parent)
    recipe = matrix["recipes"]
    emitted = render_config(
        name=recipe["name"], start_time=datetime.fromisoformat(recipe["start_time"]),
        hours=recipe["hours"], projection=recipe["projection"],
        dims=[tuple(row) for row in recipe["dims"]], ratios=tuple(recipe["ratios"]),
        root_dx_m=recipe["root_dx_m"], fetch_hints={"source": source},
        case_data=None, profile=recipe["profile"],
    )
    assert_old_recipe_bytes(parent, pins, source, emitted)
