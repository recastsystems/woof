"""Registration, refusal, and output buffer contracts for diagnostic launches."""
from pathlib import Path
import re
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("cupy")
from woof.ad.regional import recorder


class HostRecorder(recorder.Recorder):
    """Exercise observer dispatch without a CUDA context."""
    def __init__(self):
        super().__init__({})
        self.active = True
        self.gradients = {}
        self.written = set()

    def ref(self, arr):
        return id(arr) if isinstance(arr, np.ndarray) else None

    def _gview(self, r, create=True):
        assert not create
        return self.gradients.get(r)

    def mark_written(self, arr):
        self.written.add(id(arr))


def launch(rec, module="gsd_diagnostics", count=22):
    kernel = SimpleNamespace(name="gsd_prepare", module_key=f"woof.core.kernels:{module}+FLAG=1")
    args = ((1,), (1,), tuple(np.zeros(3, np.float32) for _ in range(count)))
    for phase in ("before", "after"):
        rec(phase, kernel, args, {})
    return args[2]


def test_diagnostic_can_be_observed_but_not_differentiated_silently():
    rec = HostRecorder()
    args = launch(rec)
    assert rec.written == set(map(id, args[13:18]))
    rec.gradients[id(args[0])] = np.ones(3)
    rec.gradients[id(args[13])] = np.zeros(3)
    _, reverse = rec._ops.pop()
    reverse()
    np.testing.assert_array_equal(rec.gradients[id(args[0])], 1)
    rec.gradients[id(args[17])] = np.array([0., -1., 1.])
    with pytest.raises(recorder.RefusedKernel, match="gsd_prepare.*17"):
        reverse()


def test_diagnostic_unknown_module_or_changed_layout_refused():
    for module, count in [("unknown", 22), ("gsd_diagnostics", 23)]:
        with pytest.raises(recorder.RefusedKernel):
            launch(HostRecorder(), module, count)


def test_diagnostic_output_indices_match_cuda():
    root = Path(recorder.__file__).resolve().parents[2] / "core" / "kernels"
    seen = {}
    modules = ("gsd_diagnostics", "gsd_helicity", "uh_diag", "refl", "nwp_windows",
               "nwp_hail", "lightning", "output_diagnostics", "nssl2_diagnostics",
               "nssl2_diagnostics_default", "lin_refl", "gsfcgce_refl", "wdm6_refl",
               "morrison_aero_refl")
    for module in modules:
        source = (root / (module + ".cu")).read_text()
        for name, signature in re.findall(r"__global__.*?void\s+(\w+)\s*\(([^)]*)\)", source, re.S):
            if module.startswith("nssl2_") and name != "nssl2_radardd02":
                continue  # Effective radii feed radiation.
            if module == "output_diagnostics" and not name.endswith("precipitation_buckets"):
                continue  # Includes non-diagnostic state in other launches.
            args = signature.split(",")
            written = tuple(i for i, arg in enumerate(args) if "*" in arg and "const" not in arg)
            seen[f"{module}::{name}"] = len(args), written
    assert seen == recorder.DIAGNOSTIC_OUTPUTS


def test_accumulated_precipitation_is_guarded():
    rec = HostRecorder()
    kernel = SimpleNamespace(name="native_precipitation_buckets",
                             module_key="woof.core.kernels:output_diagnostics")
    args = tuple(np.zeros(3, np.float32) for _ in range(14))
    for phase in ("before", "after"):
        rec(phase, kernel, (), {"args": args})
    assert rec.written == set(map(id, args[5:9]))
    _, reverse = rec._ops.pop()
    reverse()
    rec.gradients[id(args[6])] = np.ones(3)
    with pytest.raises(recorder.RefusedKernel, match="native_precipitation_buckets.*6"):
        reverse()
