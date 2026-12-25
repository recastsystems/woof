"""Real PET CUDA faults at resident publication boundaries; synthetic inputs."""
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import cupy as cp

from woof.hydro import ResidentHydroDriver, Stage, output
from woof.numerics import is_strict
from woof.hydro.pet import PARAMETER_NAMES, prepare


class PETHealth(unittest.TestCase):
    def build(self, dtype):
        fields = {key: cp.full(257, value, dtype) for key, value in
                  dict(T2D=298., Q2D=.008, U2D=3., V2D=1., PSFC=100000.,
                       LWDOWN=310., SWDOWN=450.).items()}
        source = SimpleNamespace(fields=fields, restart_identity={
            "identity": {"catchment_ids": list(range(257))},
            "scope": "synthetic publication regression"})
        parameters = dict(zip(PARAMETER_NAMES,
                              (10., 2., .5, .1, .03, .003, .98, .23,
                               70., 20., 0., 25.)))
        pet = prepare(settings={}, options={"forcing_component": "forcing",
                      "parameters": parameters, "method": 5},
                      state=None, physics=None, device_id=0, mode="standalone",
                      components={"forcing": source})
        driver = ResidentHydroDriver(device_id=0, interval_seconds=3600,
            identity={"scope": "synthetic PET publication regression"},
            after=[Stage("pet", pet, pet.advance)])
        return fields, pet, driver

    def advance(self, driver, stream):
        driver.before_lsm(stream=stream)
        driver.advance(stream=stream)

    def invalid(self, dtype):
        stream = cp.cuda.Stream(non_blocking=True)
        with stream:
            fields, pet, driver = self.build(dtype)
            fields["Q2D"][-1] = -1.
            self.advance(driver, stream)
            self.assertEqual(int(pet.arrays["status"][-1].item()), 1)
            with self.assertRaisesRegex(RuntimeError, "prevent publication") as error:
                driver.check_health(stream=stream)
            self.assertEqual(error.exception.diagnostics, {"pet/status": 1})
            with TemporaryDirectory() as directory:
                path = Path(directory) / "must-not-exist.nc"
                # Exercise the actual metadata -> Rust checkpoint publication
                # sequence. Metadata must refuse before a container is created.
                with self.assertRaisesRegex(RuntimeError, "prevent publication"):
                    metadata = driver.checkpoint_metadata()
                    arrays, _, payload = output._snapshot(driver.arrays, stream)
                    output._call({"operation": "checkpoint-write", "path": str(path),
                                  "metadata": metadata, "arrays": arrays}, payload)
                self.assertFalse(path.exists())

    def sticky(self, dtype):
        stream = cp.cuda.Stream(non_blocking=True)
        with stream:
            fields, pet, driver = self.build(dtype)
            fields["Q2D"][-1] = -1.
            self.advance(driver, stream)
            fields["Q2D"][-1] = .008
            self.advance(driver, stream)
            self.assertTrue(bool(cp.isfinite(pet.fields["potential_et_m_s"]).all()))
            self.assertEqual(int(pet.arrays["status"][-1].item()), 1)
            # An independent post-preparation parameter fault exercises PET's
            # numerical-result bit. No parameter-validation guard is waived.
            pet.arrays["parameters"][-1, 11] = float("nan")
            self.advance(driver, stream)
            self.assertEqual(int(pet.arrays["status"][-1].item()), 3)
            pet.arrays["parameters"][-1, 11] = 25.
            self.advance(driver, stream)
            self.assertTrue(bool(cp.isfinite(pet.fields["potential_et_m_s"]).all()))
            with self.assertRaisesRegex(RuntimeError, "prevent publication") as error:
                driver.checkpoint_metadata()
            self.assertEqual(error.exception.diagnostics, {"pet/status": 3})

    def continuation(self, dtype):
        stream = cp.cuda.Stream(non_blocking=True)
        with stream:
            fields, pet, driver = self.build(dtype)
            fresh_fields, fresh_pet, fresh = self.build(dtype)
            self.advance(driver, stream)
            self.assertEqual(driver.check_health(stream=stream), {"pet/status": 0})
            pointers = {key: value.data.ptr for key, value in fresh.arrays.items()}
            with TemporaryDirectory() as directory:
                path = Path(directory) / "healthy.nc"
                arrays, _, payload = output._snapshot(driver.arrays, stream)
                output._call({"operation": "checkpoint-write", "path": str(path),
                              "metadata": driver.checkpoint_metadata(),
                              "arrays": arrays}, payload)
                self.assertEqual(path.read_bytes()[:4], b"CDF\x05")
                output.restore_checkpoint(path, fresh)
            self.assertEqual(driver.checkpoint_metadata(), fresh.checkpoint_metadata())
            fields["SWDOWN"].fill(300.)
            fresh_fields["SWDOWN"].fill(300.)
            self.advance(driver, stream)
            self.advance(fresh, stream)
            stream.synchronize()
            for key, value in driver.arrays.items():
                self.assertEqual(value.get().tobytes(), fresh.arrays[key].get().tobytes(), key)
            self.assertEqual(pointers, {key: value.data.ptr for key, value in fresh.arrays.items()})
            fresh_fields["Q2D"][-1] = -1.
            self.advance(fresh, stream)
            with self.assertRaisesRegex(RuntimeError, "prevent publication"):
                fresh.checkpoint_metadata()
            self.assertEqual(driver.check_health(stream=stream), {"pet/status": 0})


def _aerodynamic(t, q, wind_10m, p, d):
    """Chow, Maidment and Mays (1988), eq. 3.5.16-17, m/s, for the wind at 2 m."""
    c = t - 273.15
    deficit = max(0., 611 * math.exp(17.27 * c / (237.3 + c)) - q * p / .622)
    u = wind_10m * math.log(2 / d) / math.log(10 / d)
    rho = p / (287 * (1 + .608 * q) * t)
    return .622 * .41 ** 2 * rho * deficit * u / (p * math.log(2 / d) ** 2) / 997.75


@unittest.skipIf(is_strict(), "strict repeats the native module's slips")
class PETAnswers(unittest.TestCase):
    """Breakages (2026-12-22), both of the native module: from the second step the
    10 m wind was used as the 2 m wind, +54 % of the aerodynamic rate here; and
    air at or over saturation was given 65 % humidity, so fog evaporated water."""

    def rates(self, humidity, steps):
        fields = {key: cp.full(1, value, "float32") for key, value in
                  dict(T2D=298., Q2D=humidity, U2D=3., V2D=4., PSFC=100000.,
                       LWDOWN=310., SWDOWN=450.).items()}
        source = SimpleNamespace(fields=fields, restart_identity={"identity": {"scope": "one point"}})
        pet = prepare(settings={}, options={"forcing_component": "forcing", "method": 2, "parameters": dict(zip(
                          PARAMETER_NAMES, (10., 2., .5, .1, .03, .003, .98, .23, 70., 20., 0., 25.)))},
                      state=None, physics=None, device_id=0, mode="standalone", components={"forcing": source})
        out = []
        for _ in range(steps):
            pet.advance(3600)
            out.append(float(pet.fields["potential_et_m_s"][0]))
        return out

    def test_every_step_uses_the_wind_at_two_metres(self):
        right = _aerodynamic(298., .008, 5., 1e5, .1)
        for rate in self.rates(.008, 3):
            self.assertAlmostEqual(rate / right, 1, delta=2e-3)

    def test_saturated_air_takes_up_no_water(self):
        self.assertEqual(self.rates(.0225, 2), [0., 0.])


for _case in ("invalid", "sticky", "continuation"):
    for _dtype in ("float32", "float64"):
        def _test(self, case=_case, dtype=_dtype):
            getattr(self, case)(dtype)
        setattr(PETHealth, "test_" + _case + "_" + _dtype, _test)


if __name__ == "__main__":
    unittest.main(verbosity=2)
