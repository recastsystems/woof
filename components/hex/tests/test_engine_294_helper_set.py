"""gpuwm 2.9.4 radiation helpers are an admitted set (0.4.2 floor), without relaxing mixed-set refusal."""
import json
from pathlib import Path

from woof.hex import cuda_arwen_helper_scope_v2 as scope
from woof.hex import engine_pin


def test_294_source_set_is_admitted_on_the_ordinary_route():
    # THE BREAKAGE: the 2.9.4 slimming rewrote five of the six helpers, so with the floor at 2.9.4
    # every default-physics forecast refused with "unknown or mixed woof execution source set".
    mode = "engine-2.9.4-source"
    assert set(scope.ADMITTED_SOURCE_SETS[mode]) == set(scope.PUBLISHED_SOURCES)
    assert mode in scope.PUBLISHED_MODES
    rows = json.loads(Path(scope.__file__).with_name("data").joinpath(
        "profiles", "engine-helper-sets.v1.json").read_text())["sets"]
    row = next(row for row in rows if row["id"] == mode)
    assert row["engine_commit"] == "2147c15faf63511b673d22d12c5656e3270c5176"
    assert all(len(digest) == 64 for digest in row["sources"].values())
    changed = {name for name, digest in row["sources"].items()
               if digest != scope.ADMITTED_SOURCE_SETS["engine-2.9.3-high-top-buffer-source"][name]}
    assert changed == {"woof/core/rrtmg_lw.py", "woof/core/rrtmg_sw.py", "woof/core/rrtmg_mcica.py",
                       "woof/core/rrtmg_legacy_prep.py", "woof/ingest/wrf_ozone.py"}


#: The admitted helper set each installation floor runs on. gpuwm 2.9.10's six helper sources
#: (rrtmg_sw.cu, rrtmg_legacy_prep.py, rrtmg_lw.py, rrtmg_mcica.py, rrtmg_sw.py, wrf_ozone.py) hash
#: to the engine-2.9.7-source row byte for byte (measured on the 2.9.10 candidate, 2026-10-29), so
#: the 2.9.10 floor needs no new row. gpuwm 2.9.11 moved rrtmg_sw.py and wrf_ozone.py (the
#: downstream table checks and the wind-farm row), so the 0.4.11 floor runs on engine-2.9.11-source,
#: measured at the 2.9.11 public commit 82e16d580a.
#: gpuwm 3.0.0 (rel/3.0.0 15370d23f9) carries the six helper sources of engine-2.9.12-source byte for byte
#: (measured on the installed 3.0.0 wheel, 2026-11-10), so the 3.0.0 floor needs no new row.
#: gpuwm 3.0.8, the 0.7.0 floor, was not cut when this row was written. Its candidate tree (rel/3.0.8-candidate
#: 1374e9960b) and the 3.0.7 candidate wheel (rel/3.0.7 1bdf5b8d48) both carry the same six sources byte for byte
#: (measured 2026-11-26), so the 3.0.8 floor is expected to need no new row. MEASURE AGAIN on the published 3.0.8
#: wheel at the cut; the forecast door refuses by name if they moved.
#: gpuwm 3.0.9, the 0.7.1 floor: its tree (rel/3.0.9 afc6c47fea) carries the six sources of
#: engine-3.0.8-candidate-ce41866fe6-source byte for byte (6 of 6 sha256 equal, measured 3 Dec 2026).
#: gpuwm 3.0.10, the 0.7.4 floor: its candidate (rel/3.0.10 73a9ce6aee) carries the same six sources and
#: transient_block.py byte for byte (7 of 7 sha256 equal, measured 3 Dec 2026); measured again on the frozen tip.
#: gpuwm 3.0.12, the 0.7.6 floor: its radiation helpers moved, measured from the public v3.0.12 tag and its three
#: published wheels by tools/repin_source_tables.py (row engine-3.0.12-source, 7 Dec 2026).
#: gpuwm 3.0.13, the 0.7.6 floor: measured from the public v3.0.13 tag and its published wheels by
#: tools/repin_source_tables.py (row engine-3.0.13-source, 8 Dec 2026; its rrtmg_sw.py keeps the ordinary shortwave pair
#: for a subclass serving its own kernels).
#: gpuwm 3.0.14, the 0.7.6 floor by release policy: it carries the 3.0.13 seam and radiation helpers byte for byte
#: (tools/repin_source_tables.py against the 3.0.13 tag with the 3.0.14 wheels known: 0 values moved, 8 Dec 2026).
#: gpuwm 3.0.19, the 0.7.15 floor by release policy: its six helper files are those of row engine-3.0.16-source
#: (6 of 6 sha256 equal in the published wheel, 21 Dec 2026).
#: gpuwm 3.1.0, the 0.8.0 floor: its six helper files are those of row engine-3.0.20-source, an engine that was built and
#: never published (6 of 6 sha256 equal in its text of 24 Dec 2026).
FLOOR_HELPER_SET = {"2.9.10": "engine-2.9.7-source", "2.9.11": "engine-2.9.11-source", "2.9.12": "engine-2.9.12-source",
                    "3.0.0": "engine-2.9.12-source", "3.0.8": "engine-2.9.12-source",
                    "3.0.9": "engine-3.0.8-candidate-ce41866fe6-source",
                    "3.0.10": "engine-3.0.8-candidate-ce41866fe6-source",
                    "3.0.12": "engine-3.0.12-source", "3.0.13": "engine-3.0.13-source",
                    "3.0.14": "engine-3.0.13-source", "3.1.0": "engine-3.0.20-source"}


def test_the_floor_engine_has_an_admitted_helper_set():
    floor = engine_pin.gpuwm_floor()
    # The patch candidate advances the declared engine floor.
    assert floor == "3.1.0"
    assert FLOOR_HELPER_SET[floor] in scope.ADMITTED_SOURCE_SETS
    assert FLOOR_HELPER_SET[floor] in scope.PUBLISHED_MODES
