"""Check the solver's physics lists without allocating device storage.

The parent supplies the selected flags and stands in for model allocation.
The inner loop constructor and the receipt code are the production methods.
"""

import json
import unittest

from woof_rda.engines.fourdvar.inner_loop_model import InnerLoopModel
from woof_rda.engines.fourdvar.inner_physics_model import (
    InnerPhysicsCompiledHrrrv5Model,
)


class HostSetup(InnerPhysicsCompiledHrrrv5Model):
    def __init__(self, *_paths, **options):
        self.cfg = object()
        self.phase2 = None
        self.metrics = {"tempo_twin_class": "test"}
        self.tempo_ad_mode = "full"
        self.freeze_pbl_diff_coeff_ad = False
        self.freeze_pbl_mom_diff_coeff_ad = False
        self.__dict__.update(options)
        self.use_zero_tape_tempo = self.use_tempo


class Labels(InnerLoopModel, HostSetup):
    pass


class Coverage(unittest.TestCase):
    def record(self, **options):
        model = Labels(None, None, None, **options)
        pair = [
            model.inner_window_differentiated_physics,
            model.inner_window_omitted_physics,
        ]
        print(json.dumps([options, pair]), flush=True)
        for key, items in zip(("differentiated", "omitted"), pair, strict=True):
            self.assertEqual(model.metrics[f"inner_window_{key}_physics"], items)
        return [" ".join(items) for items in pair]

    def test_default(self):
        diff, omit = self.record()
        self.assertIn(
            "Smooth TEMPO v3.2.5 microphysics + lagged diabatic heating", diff
        )
        self.assertEqual(omit, "")

    def test_off(self):
        diff, omit = self.record(use_tempo=False)
        self.assertNotIn("TEMPO", diff)
        self.assertIn("TEMPO", omit)

    def test_lag(self):
        diff, omit = self.record(use_lagged_heating=False)
        self.assertIn("TEMPO", diff)
        self.assertNotIn("lagged", diff)
        self.assertIn("lagged", omit)

    def test_passthrough(self):
        diff, omit = self.record(tempo_ad_mode="passthrough")
        self.assertNotIn("TEMPO", diff)
        self.assertIn("TEMPO", omit)
        self.assertIn("passthrough", omit)

    def test_damped(self):
        diff, _ = self.record(tempo_ad_mode="damped")
        self.assertIn("damped", diff)

    def test_frozen(self):
        for field in ("freeze_pbl_diff_coeff_ad", "freeze_pbl_mom_diff_coeff_ad"):
            with self.subTest(field=field):
                _, omit = self.record(**{field: True})
                self.assertIn("coefficients", omit)


if __name__ == "__main__":
    unittest.main(verbosity=2)
