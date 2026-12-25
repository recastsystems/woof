"""The blended start's two halves side by side (default-start, zoom arm of the site default: HRRR inside, GFS outside).

THE COSTS AND THE BREAKAGE THESE HOLD (HEX-T2-NIGHT proof, zoom 96 to 3 km, 2026-12-08 06Z, test host):
- the HRRR prefetch (106.7 s) ran only after the GFS fetch and decode (80.5 s): it now starts in the decode stage's first
  second, beside the outside half;
- the outside init (18.7 s; hrrrv5 108 s with its fork static) ran before the inside plan, cut, intermediate and init: it
  now runs beside them, and a producer suite publishes its prepared template so the inside cut need not wait for case 7;
- the intermediate regridded and wrote the hour after the start (18-24 s, 2.3 GB) that the init never reads;
- HRRR's surface carry went onto the blended init, so HRRR's cover, canopy water and snow landed on every land cell
  inside HRRR's grid, the GFS-alone part and the taper included: it now goes on the inside half and takes the weights.
"""
import argparse
import json
import os
import stat
import tempfile
import threading
import time
import unittest
from concurrent.futures import Future
from pathlib import Path
from unittest import mock

from woof.hex import blend_start, hrrr_intermediate, hrrr_surface_carry, init_sources
from woof.hex.mpasphys.rrfs import cold_start_rrfs


def blend_arguments(out: Path, **changes) -> argparse.Namespace:
    values = dict(source="hrrr-gfs", cycle="2026-12-08T06", out_dir=out, stop_after=None, jobs=2, boundary_cycle=None,
                  lead_hours=0, member=None, case_template=None, outside_init=None, grid=None, blend_fallback=None,
                  accept_licence=(), physics_suite="hrrrv5", from_decoded=False, table=None, staged=[], writer=None,
                  remapper=None)
    values.update(changes)
    if values["grid"] is None and values["stop_after"] is None:    # an init is built on a mesh that is there
        values["grid"] = Path(out) / "mesh.grid.nc"
        values["grid"].write_bytes(b"grid")
    return argparse.Namespace(**values)


def fake_outside(seconds: float, log: list):
    def run(arguments):
        log.append(("outside begins", time.monotonic()))
        time.sleep(seconds)
        out = Path(arguments.out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "init.nc").write_bytes(b"outside")
        (out / "init-source-receipt.json").write_text(json.dumps({"source": arguments.source, "stage_seconds": {}}))
        log.append(("outside ends", time.monotonic()))
        return 0
    return run


def setUpModule():
    """The checks before the fetch resolve this install's decoder and read the grid's region: neither is tested here."""
    for target, name, value in ((init_sources, "resolve_writer", lambda explicit: Path("writer")),
                                (blend_start, "start_region", lambda *a, **k: None)):
        patch = mock.patch.object(target, name, value)
        patch.start()
        unittest.addModuleCleanup(patch.stop)


def tearDownModule():
    """pytest does not run unittest's module clean-ups: the stand-in decoder stayed for every test file after this one."""
    unittest.doModuleCleanups()


class DecodeStage(unittest.TestCase):
    def test_the_inside_prefetch_starts_beside_the_outside_decode(self):
        log = []

        def prefetch(*args, **kwargs):
            log.append(("prefetch begins", time.monotonic()))
            time.sleep(0.3)
            return {"grib_dirs": {}, "wall_seconds": 0.3}
        with tempfile.TemporaryDirectory() as folder, \
                mock.patch.object(init_sources, "run_init_source_command", side_effect=fake_outside(0.6, log)), \
                mock.patch.object(blend_start, "prefetch_inside_timed", side_effect=prefetch):
            table = init_sources.load_table()
            row = init_sources.resolve_source(table, "hrrr-gfs")
            rc = blend_start.run_blend(blend_arguments(Path(folder), stop_after="decode"), table, row)
            self.assertEqual(rc, 0)
            when = dict(log)
            self.assertLess(when["prefetch begins"], when["outside ends"])
            receipt = json.loads((Path(folder) / "init-source-receipt.json").read_text())
            self.assertIn("outside_decode", receipt["stage_seconds"])
            self.assertEqual(receipt["blend"]["prefetch"]["wall_seconds"], 0.3)


class InitStage(unittest.TestCase):
    def test_the_inside_half_runs_while_the_outside_half_is_still_running(self):
        log = []

        def inside(arguments, row, block, inside_row, intermediate, source_cycle, lead, valid, outside_init,
                   inside_dir, init, receipt, stages, outside=None):
            log.append(("inside begins", time.monotonic()))
            self.assertIsNotNone(outside.future)
            self.assertFalse(outside.future.done())
            outside.ready()   # waits, and the outside half is then whole
            log.append(("inside ready", time.monotonic()))
            init.write_bytes(b"blended")
            return {"weights": {"cells": {}}}
        with tempfile.TemporaryDirectory() as folder, \
                mock.patch.object(init_sources, "run_init_source_command", side_effect=fake_outside(0.5, log)), \
                mock.patch.object(blend_start, "_build_inside_and_blend", side_effect=inside):
            table = init_sources.load_table()
            row = init_sources.resolve_source(table, "hrrr-gfs")
            self.assertEqual(blend_start.run_blend(blend_arguments(Path(folder)), table, row), 0)
            when = dict(log)
            self.assertLess(when["inside begins"], when["outside ends"])
            self.assertGreaterEqual(when["inside ready"], when["outside ends"])
            receipt = json.loads((Path(folder) / "init-source-receipt.json").read_text())
            self.assertTrue(receipt["blend"]["outside_beside_inside"])
            self.assertIn("outside", receipt["stage_seconds"])
            self.assertNotIn(cold_start_rrfs.PREPARED_TEMPLATE_ENV, os.environ)

    def test_an_outside_failure_ends_the_start_with_its_code(self):
        def failing(arguments):
            return 7
        with tempfile.TemporaryDirectory() as folder, \
                mock.patch.object(init_sources, "run_init_source_command", side_effect=failing), \
                mock.patch.object(blend_start, "_build_inside_and_blend",
                                  side_effect=lambda *a, outside=None, **k: outside.ready()):
            table = init_sources.load_table()
            row = init_sources.resolve_source(table, "hrrr-gfs")
            self.assertEqual(blend_start.run_blend(blend_arguments(Path(folder)), table, row), 7)
            receipt = json.loads((Path(folder) / "init-source-receipt.json").read_text())
            self.assertIn("exited 7", receipt["failed"])


class PreparedTemplate(unittest.TestCase):
    def test_nothing_is_published_without_a_target(self):
        self.assertIsNone(cold_start_rrfs.publish_prepared(None, Path("artifact.nc")))

    def test_the_artifact_is_linked_after_prepare_and_never_after_case7(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            artifact = folder / "artifact.nc"
            artifact.write_bytes(b"prepared")
            after = cold_start_rrfs.publish_prepared(str(folder / "template.nc"), artifact)
            after({"stage": "case7"})
            self.assertFalse((folder / "template.nc").exists())
            after({"stage": "prepare"})
            self.assertEqual((folder / "template.nc").read_bytes(), b"prepared")
            self.assertTrue((folder / "template.nc.ready").is_file())
            artifact.unlink()   # the producer removes its artifact at the end; the link stays
            self.assertEqual((folder / "template.nc").read_bytes(), b"prepared")

    def test_run_jobs_calls_the_hook_after_each_job_that_ends_well(self):
        with tempfile.TemporaryDirectory() as folder:
            worker = Path(folder) / "worker"
            worker.write_text("#!/bin/sh\ncat > /dev/null\necho '{}'\n")
            worker.chmod(worker.stat().st_mode | stat.S_IEXEC)
            seen = []
            cold_start_rrfs.run_jobs(worker, [{"stage": "prepare"}, {"stage": "case7"}], Path(folder) / "logs",
                                     after=lambda job: seen.append(job["stage"]))
            self.assertEqual(seen, ["prepare", "case7"])

    def test_the_inside_half_takes_the_template_or_learns_there_is_none(self):
        with tempfile.TemporaryDirectory() as folder:
            template = Path(folder) / "template.nc"
            running = Future()
            half = blend_start.OutsideHalf(ready=lambda: None, future=running, template=template)
            threading.Timer(0.2, lambda: (template.write_bytes(b"t"),
                                          template.with_name("template.nc.ready").write_text("x"))).start()
            self.assertEqual(half.prepared_template(poll_seconds=0.02), template)
            done = Future()
            done.set_result((0, 1.0))
            empty = blend_start.OutsideHalf(ready=lambda: None, future=done, template=Path(folder) / "none.nc")
            self.assertIsNone(empty.prepared_template(poll_seconds=0.02))
            self.assertIsNone(blend_start.OutsideHalf(ready=lambda: None).prepared_template())


class StartHourAlone(unittest.TestCase):
    def test_write_hours_must_be_hours_of_the_series(self):
        arguments = argparse.Namespace(source="hrrr", grib_dir=Path("."), cycle="2026-12-08T06", hours="0-1",
                                       write_hours="2", decoder=None, workers=2, prefix="MET", physics_suite="hrrrv5",
                                       out_dir=Path("."))
        with mock.patch.object(hrrr_intermediate, "_target_from_arguments", return_value=(None, {})):
            with self.assertRaisesRegex(hrrr_intermediate.IntermediateRefusal, "--write-hours"):
                hrrr_intermediate.request_from_arguments(arguments)
            arguments.write_hours = "0"
            self.assertEqual(hrrr_intermediate.request_from_arguments(arguments).write_hours, (0,))
            arguments.write_hours = None
            self.assertIsNone(hrrr_intermediate.request_from_arguments(arguments).write_hours)

    def test_the_blend_asks_for_its_start_hour_alone(self):
        self.assertEqual(blend_start.inside_hours("hrrr", 0), "0-1")


class SurfaceCarry(unittest.TestCase):
    def test_a_prefetched_grib_is_used_and_nothing_is_fetched(self):
        with tempfile.TemporaryDirectory() as folder:
            grib = Path(folder) / "hrrr-surface.grib2"
            grib.write_bytes(b"GRIB")
            seen = {}

            def carry(init, given, **kwargs):
                seen["grib"] = given
                return {"fields": {}, "carried_cells": 1, "land_cells_outside_hrrr": 0}
            with mock.patch.object(hrrr_surface_carry, "fetch_records", side_effect=AssertionError("fetched")), \
                    mock.patch.object(hrrr_surface_carry, "carry", side_effect=carry):
                got = hrrr_surface_carry.door_carry(Path(folder) / "init.nc", row_id="hrrr", suite="hrrrv5",
                                                    cycle="2026120806", lead=0, grib=grib)
            self.assertTrue(got["carried"])
            self.assertEqual(seen["grib"], grib)


if __name__ == "__main__":
    unittest.main()
