"""The RUC snowfall depth reaches the snowfall_window maps in mm.

THE BREAKAGE THIS PREVENTS (hex 0.7.6 release walk, 8 Dec 2026, a 3 km hrrrv5 regional run over Montana): the
RRFS-MPAS RUC land model accumulates ``snowfallac`` in metres of snow (its Registry labels it "mm"); the bundled
converter passed the plane to the frame's SNOWFALLAC, which the renderer reads as mm, so 52.5 mm of snow was drawn as
0.0525 mm and every ``snowfall_window`` map said "No snowfall accumulated in this window" where up to 6 mm of
liquid had fallen as snow. The converter now reads the row's own carrier times 1000
(engine-patches/rw-mpas-snowfallac-units.patch), and the bundled converter is pinned to a build that carries it.
"""

from __future__ import annotations

import pytest

pytestmark = pytest.mark.skip(reason="Recast WOOF folds the hex model's package, not its engine-patch build recipe (engine-patches/, setup.py)")

import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PATCH = ROOT / "engine-patches" / "rw-mpas-snowfallac-units.patch"
RECIPE = ROOT / "tools" / "build_chemistry_converter.sh"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_the_converter_reads_the_ruc_snowfall_depth_times_1000():
    text = PATCH.read_text()
    assert '("SNOWFALLAC", "snowfallac") => 1000.0,' in text
    # both of the row's own carriers (history and diag stream) take the factor, not only an alternate carrier
    assert "Some(Carrier::History(name)), carrier_factor(mapping.wrf_name, name)" in text
    assert "Some(Carrier::Diag(name)), carrier_factor(mapping.wrf_name, name)" in text
    assert "fn the_ruc_snowfall_depth_reaches_the_frame_in_mm" in text


def test_the_recipe_applies_the_patch_and_runs_its_test():
    text = RECIPE.read_text()
    assert 'patch --batch -p1 < "$root/engine-patches/rw-mpas-snowfallac-units.patch"' in text
    assert "cargo test --release --locked -p rw-mpas --lib snowfall_depth_unit_tests" in text
    # applied before the build, so the converter, keepplan and levels all carry it
    assert text.index("rw-mpas-snowfallac-units.patch") < text.index("--bin rw_mpas_convert")
    assert "'snowfallac_units_patch_sha256': sha(root / 'engine-patches/rw-mpas-snowfallac-units.patch')" in text


def test_the_bundled_converter_is_pinned_to_a_build_that_carries_it():
    pins = json.loads((ROOT / ".." / ".." / "woof" / "hex" / "data" / "engine-bridges.json").read_text())
    row = pins["source_prebuilts"]["files"]["rw_mpas_convert"]
    provenance = row["provenance"]
    assert provenance["snowfallac_units_patch_sha256"] == _sha(PATCH)
    assert provenance["recipe_sha256"] == _sha(RECIPE)
    assert provenance["sha256"] == row["sha256"]
    assert "rw-mpas-snowfallac-units" in provenance["engine_patches"]


def test_setup_refuses_a_converter_prebuilt_without_it():
    text = (ROOT / "setup.py").read_text()
    assert 'record.get("snowfallac_units_patch_sha256") != snowfall' in text


def test_the_scaling_is_applied_once_whatever_engine_source_the_recipe_builds():
    """gpuwm 3.0.14 carries the same scaling in its own rw-mpas (fieldmap::carrier_factor). The recipe applies the
    patch only to an engine source without that function, so a converter built from either source scales once: the
    Montana cell's 0.050997 m of snow reaches the frame as 50.997 mm, never 50,997 mm or 0.051 mm."""
    recipe = RECIPE.read_text()
    patch = PATCH.read_text()
    guard = 'if ! grep -q "pub fn carrier_factor" "$out/source/tools/rustwx/crates/rw-mpas/src/fieldmap.rs"; then'
    assert guard in recipe
    block = recipe[recipe.index(guard):]
    assert block.splitlines()[1].strip().endswith('engine-patches/rw-mpas-snowfallac-units.patch")')
    added = [line for line in patch.splitlines() if line.startswith("+") and not line.startswith("+++")]
    assert sum("pub fn carrier_factor(" in line for line in added) == 1
    factors = [float(m) for line in added for m in re.findall(r'\("SNOWFALLAC", "snowfallac"\) => ([0-9.]+),', line)]
    assert factors == [1000.0]
    # the patch replaces the row's own carriers' unit factor of 1, so it cannot stack on an earlier factor there
    removed = [line for line in patch.splitlines() if line.startswith("-") and not line.startswith("---")]
    assert sum("Some(Carrier::History(name)), 1.0));" in line for line in removed) == 1
    assert sum("Some(Carrier::Diag(name)), 1.0));" in line for line in removed) == 1
    history_metres = 0.050997  # snowfallac at 48.431 N 113.372 W, 8 Dec 2026 20Z, the 3 km hrrrv5 Montana run
    assert abs(history_metres * factors[0] - 50.997) < 1e-3
