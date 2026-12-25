"""A zoom globe whose refined core lies wholly outside HRRR's map, sent `--source hrrr-gfs` by hand (the site never sends
it: its start table takes the HRRR row only at a core cover of 0.25 or more), is refused by name before the mesh, the
static and any download; `--blend-fallback refuse` stays the init's default.

THE BREAKAGE THIS PREVENTS: the zoom door started the decode stage's downloads (GFS and HRRR) beside the mesh, and the
init's own check (which needs the mesh) refused the start only after them: minutes and about a gigabyte later.
"""
import os
import sys
import time
import unittest
from pathlib import Path
from unittest import mock

from woof.hex import blend_start, card_fit, mesh_plan_door, mesh_point
from woof.hex.cli import build_parser
from woof.hex.errors import MpasPortError


def door(point: str, tmp: Path) -> list[str]:
    return ["mesh-plan", "--global-mesh", "--point", point, "--background-km", "96", "--fine-dx-m", "3000",
            "--radius-km", "400", "--card", "rtx-pro-6000", "--generate", "--run", "--source", "hrrr-gfs",
            "--cycle", "2026-12-10T17", "--boundary-cycle", "2026-12-10T12", "--hours", "12",
            "--history-every-minutes", "60", "--out-dir", str(tmp / "run"), "--forecast-arg=--physics-suite=hrrrv5"]


class OutsideCore(unittest.TestCase):
    def test_london_is_refused_by_name_before_any_stage(self):
        import tempfile
        with tempfile.TemporaryDirectory() as folder:
            arguments = build_parser().parse_args(door("51.500,-0.100", Path(folder)))
            began = time.monotonic()
            with mock.patch.object(card_fit, "start_stage", side_effect=AssertionError("a download started")), \
                    mock.patch.object(card_fit, "run_stage", side_effect=AssertionError("a stage ran")), \
                    self.assertRaisesRegex(MpasPortError, r"lies outside hrrr's map .* blend weight of 0\.000"):
                arguments.handler(arguments)
            self.assertLess(time.monotonic() - began, 30.0)
            self.assertFalse((Path(folder) / "run").exists())

    def test_cores_inside_and_across_the_edge_are_taken(self):
        for point in ((35.5, -97.5), (34.7, -87.8), (45.0, -63.5)):
            centre, reach = blend_start.core_cap(mesh_point.ladder_spec(point, fine_dx_m=3000.0, radius_km=400.0,
                                                                        background_km=96.0))
            self.assertIsNone(blend_start.region_outside_refusal(
                blend_start.cap_region(centre, reach), Path("x"), "hrrr", 300.0, "hrrr-gfs", "hrrr", "gfs-rrfs"), point)

    def test_the_door_goes_past_the_check_inside_hrrr(self):
        import tempfile
        from woof.hex import engines
        from site_support import engine_bridge_or_skip
        engine_bridge_or_skip(engines.MESH, "the zoom door's own mesh plan")   # the door prices the mesh with it first
        with tempfile.TemporaryDirectory() as folder:
            arguments = build_parser().parse_args(door("35.500,-97.500", Path(folder)))
            seen = []
            real = blend_start.region_outside_refusal

            def check(*a, **k):
                seen.append(real(*a, **k))
                return seen[-1]
            # The door looks for its writer first; any runnable file stands in, so the case needs no built program.
            writer = mock.patch.dict(os.environ, {"WOOF_HEX_MET_INTERMEDIATE": sys.executable})
            with writer, mock.patch.object(blend_start, "region_outside_refusal", side_effect=check), \
                    mock.patch.object(card_fit, "predict", side_effect=RuntimeError("past the check")):
                with self.assertRaisesRegex(RuntimeError, "past the check"):
                    arguments.handler(arguments)
            self.assertEqual(seen, [None])

if __name__ == "__main__":
    unittest.main()
