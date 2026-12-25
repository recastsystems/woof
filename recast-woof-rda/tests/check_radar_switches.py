"""Probe the radar costs on either side of the model-dependent weight changes.

Each constructed column supplies one radar value after interpolation or
vertical reduction. Compile the original Huber kernel for serial CPU use.
Run the package's weight expressions on host arrays, preserving FP32
constants even for the promoted probe. No changes to the imported modules.
"""

import ast
import inspect
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from check_rank_observations import kernels
from woof_rda.engines.fast.multi_radar_obs_gpu import eval_mrms_3d_grid_and_cloud_rh
from woof_rda.engines.fdcheck import direction
from woof_rda.engines.fourdvar.obs_and_b_gpu import eval_prog_state_obs_and_cotangent


def assignments(function, *names):
    """Select only the named array assignments, checking the source layout."""
    body = ast.parse(inspect.getsource(function))
    statements = []
    for name in names:
        (stmt,) = [
            s
            for s in ast.walk(body)
            if isinstance(s, ast.Assign)
            and len(s.targets) == 1
            and isinstance(s.targets[0], ast.Name)
            and s.targets[0].id == name
        ]
        statements.append(stmt)
    return compile(ast.Module(statements, type_ignores=[]), function.__name__, "exec")


def probe(launch, dtype, kind):
    n = 94592
    zero = np.zeros(n, dtype=dtype)
    one = np.ones(n, dtype=dtype)
    clear = kind == "clear"
    if clear:
        rule = assignments(eval_prog_state_obs_and_cotangent, "wt_c")
        gate = 0.5
    else:
        rule = assignments(
            eval_mrms_3d_grid_and_cloud_rh, "c_echo", "inv_sig_c", "overshoot", "w_c"
        )
        gate = 0.0                                    # the heavier weight over the radar starts at no difference

    def cost(value):
        pred = np.full(n, value, dtype=dtype)
        args = {
            "cp": np,
            "np": np,
            "z_mod": pred,
            "z_slot": SimpleNamespace(weight=one),
            "is_ca": one.astype(bool),
            "w_clear": 0.8,
            "z_comp_mod": pred,
            "comp_obs": zero,
            "comp_valid": one,
            "w_mrms_comp": 3.5,
        }
        exec(rule, args)  # noqa: S102 - only the named assignments in the imported package
        inv = one * 0.25 if clear else args["inv_sig_c"].astype(dtype)
        weight = args["wt_c" if clear else "w_c"].astype(dtype)
        loss, grad = np.empty_like(zero), np.empty_like(zero)
        launch(
            "huber_loss_grad_f32",
            n,
            pred,
            zero,
            inv,
            weight,
            3.5 if clear else 4.0,
            loss,
            grad,
        )
        return float(loss.sum(dtype="d")), float(grad.sum(dtype="d"))

    jump = cost(gate + 1e-6)[0] - cost(gate)[0]
    for offset in (0.0, 0.2):
        z = gate + offset
        base, ad = cost(z)
        samples = []
        for h in np.logspace(-1, -5, 5):
            up, down = cost(z + h)[0], cost(z - h)[0]
            row = direction(ad, up, down, h)              # up == down judges nothing
            samples.append(
                {"h": h, "plus": up, "minus": down, "fd": row["fd"], "relative": row["relative"],
                 "judged": row["judged"]}
            )
        print(
            json.dumps(
                {
                    "kind": kind,
                    "dtype": np.dtype(dtype).name,
                    "columns": n,
                    "z": z,
                    "cost": base,
                    "ad": ad,
                    "change_above_gate": jump,
                    "samples": samples,
                }
            )
        )
        if offset:
            assert samples[0]["judged"] and samples[0]["relative"] < (1e-13 if dtype == "d" else 1e-5)
        elif not clear:
            assert abs(jump) < 1e-6 * cost(gate + 0.2)[0]    # the column cost has no step
        else:
            # This is a counterexample. Revisit the bound if the objective changes.
            assert jump > 0 and samples[-1]["judged"] and samples[-1]["relative"] > 0.99


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as dest:
        for dtype in ("d", "f"):
            launch = kernels(Path(dest), dtype)
            for kind in ("clear", "composite"):
                probe(launch, dtype, kind)
