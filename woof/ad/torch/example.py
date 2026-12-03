# SPDX-License-Identifier: Apache-2.0
"""Worked example: train a learned term through the regional engine with PyTorch.

    python -m woof.ad.torch.example                         # 1 step, at most 20 evaluations, L-BFGS
    python -m woof.ad.torch.example --case storm32-radstep --steps 6 --slots 3 --json out.json
    python -m woof.ad.torch.example --optimizer adam --lr 0.05 --iterations 30

The learned term is a vertical profile of potential temperature offsets,
one number per model level, added to the whole domain at the start of the
window.  A hidden profile makes the target: the engine's state after
``steps`` steps (default 1) from the base state plus that profile.  The
profile is then learned from zero with a stock PyTorch optimiser
(``torch.optim.LBFGS`` by default, or ``Adam``), by back-propagating the
mean square difference of the end potential temperature through the
engine: the forward is the engine's own steps, the backward its native
adjoint.  Each evaluation is one forward and one backward pass.

It shows the mechanics on the built-in ``storm32`` case (idealised, no
observed data): the loss falls and the learned profile approaches the
hidden one.  Any ``torch.nn.Module`` can stand in place of the profile.

Held out: the same hidden profile is put on a second start the training
never saw (the case after ``--heldout-spinup`` engine steps instead of its
own spin-up), and the loss there is reported before (profile zero) and
after training.  The target is made by the engine itself, so this is a
test of the mechanics and of how a learned term carries to another start,
not of forecast skill.
"""
from __future__ import annotations

import argparse
import json
import time


def run(case: str = "storm32", steps: int = 1, iterations: int = 20, optimizer: str = "lbfgs",
        lr: float | None = None, slots: int | None = None, heldout_spinup: int | None = None, log=print) -> dict:
    import torch
    from woof.ad.torch import EngineModel

    model = EngineModel.from_case("arwen-regional", case, inputs=("thp",), outputs=("thp",),
                                  steps=steps, slots=slots)
    from woof.ad.torch.check import _compiler_line
    log(_compiler_line(model.compiler))
    x0 = model.initial()["thp"]                            # (levels, rows, columns), float64, on the card
    nz = x0.shape[0]
    k = torch.arange(nz, dtype=torch.float64, device=x0.device)
    hidden = 0.5 * torch.exp(-((k - nz / 3.0) / (nz / 8.0)) ** 2)   # K, a bump in the lower third

    def forecast(profile):
        return model({"thp": x0 + profile.view(-1, 1, 1)})["thp"]

    def error(profile):
        return float(torch.linalg.norm(profile.detach() - hidden) / torch.linalg.norm(hidden))

    with torch.no_grad():
        target = forecast(hidden)
    from woof.ad.regional.cases import CASES, build_case
    h_spin = CASES[case].spinup + 20 if heldout_spinup is None else int(heldout_spinup)
    h_state, h_cfg = build_case(case, spinup=h_spin)
    held = EngineModel("arwen-regional", h_state, h_cfg, inputs=("thp",), outputs=("thp",), steps=steps,
                       slots=slots)
    del h_state
    h0 = held.initial()["thp"]

    def held_loss(profile):
        with torch.no_grad():
            yt = held({"thp": h0 + hidden.view(-1, 1, 1)})["thp"]
            yp = held({"thp": h0 + profile.detach().view(-1, 1, 1)})["thp"]
        return float(((yp - yt) ** 2).mean())

    held_before = held_loss(torch.zeros_like(hidden))
    profile = torch.zeros(nz, dtype=torch.float64, device=x0.device, requires_grad=True)
    history = []
    t0 = time.time()

    def closure():
        opt.zero_grad()
        loss = ((forecast(profile) - target) ** 2).mean()
        loss.backward()
        row = {"evaluation": len(history), "loss": loss.item(), "profile_error": error(profile),
               "forward_s": model.last.get("forward_s"), "backward_s": model.last.get("backward_s")}
        history.append(row)
        log(f"evaluation {row['evaluation']:3d}  loss {row['loss']:.4e}  profile error {row['profile_error']:.3f}  "
            f"(forward {row['forward_s']:.2f} s, backward {row['backward_s']:.2f} s)")
        return loss

    if optimizer == "lbfgs":
        opt = torch.optim.LBFGS([profile], lr=1.0 if lr is None else lr, max_iter=iterations, max_eval=iterations,
                                history_size=10, line_search_fn="strong_wolfe",
                                tolerance_grad=1e-12, tolerance_change=1e-15)
        opt.step(closure)
    elif optimizer == "adam":
        opt = torch.optim.Adam([profile], lr=0.05 if lr is None else lr)
        for _ in range(iterations):
            closure()
            opt.step()
    else:
        raise ValueError(f"optimizer is 'lbfgs' or 'adam', not {optimizer!r}")
    with torch.no_grad():
        final_loss = float(((forecast(profile) - target) ** 2).mean())
    final_err = error(profile)
    held_after = held_loss(profile)
    log(f"after {len(history)} evaluations ({optimizer}): loss {history[0]['loss']:.4e} -> {final_loss:.4e}, "
        f"profile error {history[0]['profile_error']:.3f} -> {final_err:.3f} ({time.time() - t0:.0f} s)")
    log(f"held out (the start after {h_spin} engine steps, not trained on): loss {held_before:.4e} -> {held_after:.4e}")
    return {"case": case, "steps": steps, "iterations": iterations, "optimizer": optimizer, "lr": lr,
            "slots": slots, "hidden_profile": hidden.tolist(), "learned_profile": profile.detach().tolist(),
            "history": history, "final_loss": final_loss, "final_profile_error": final_err,
            "heldout_spinup": h_spin, "heldout_loss_before": held_before, "heldout_loss_after": held_after,
            "compiler": model.compiler,
            "seconds": time.time() - t0}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m woof.ad.torch.example", description=__doc__.split("\n\n")[0])
    p.add_argument("--case", default="storm32")
    p.add_argument("--steps", type=int, default=1)
    p.add_argument("--iterations", type=int, default=20, help="most forward and backward evaluations (default 20)")
    p.add_argument("--optimizer", choices=("lbfgs", "adam"), default="lbfgs")
    p.add_argument("--lr", type=float, default=None, help="step size (default 1.0 for L-BFGS, 0.05 for Adam)")
    p.add_argument("--slots", type=int, default=None, help="checkpoint slots in the backward pass")
    p.add_argument("--heldout-spinup", type=int, default=None,
                   help="engine steps before the held-out start (default: the case's spin-up + 20)")
    p.add_argument("--json", default=None, help="write the history here")
    a = p.parse_args(argv)
    r = run(a.case, a.steps, a.iterations, a.optimizer, a.lr, a.slots, a.heldout_spinup)
    if a.json:
        with open(a.json, "w", encoding="utf-8") as fh:
            json.dump(r, fh, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
