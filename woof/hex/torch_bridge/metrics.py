# SPDX-License-Identifier: Apache-2.0
"""Hillclimb verification and a differentiable loss on the same reduced fields."""
from __future__ import annotations

import torch
from torch import nn

from ..hillclimb import bench_common as bc


def score_runs(run_dirs, *, root=None, select=None):
    """The published scorer, including rain and bootstrap intervals, on development runs."""
    from ..hillclimb.bench import score_runs as score
    return score(run_dirs, root=root, select=select)


def _tensor(value, ref):
    return torch.as_tensor(value, device=ref.device, dtype=torch.float64)


def _mean(values):
    return torch.stack(values).mean()


def _rmse(mse):
    # sqrt at zero has an infinite derivative. Use the zero subgradient there.
    return torch.where(mse > 0, mse.clamp_min(torch.finfo(mse.dtype).tiny).sqrt(), mse * 0)


class HillclimbLoss(nn.Module):
    """Negative weighted skill of selected continuous terms, renormalized by weight.

    Inputs are a reduced forecast and truth pack, or parallel lists of packs.
    Keys match the package scorer. Forecast values used by the loss must be
    torch tensors. Verification masks, latitude weights and references are fixed.
    A single case contributes one mean per term, regardless of station count.
    Missing observations are masked. An undefined term raises before backward
    instead of sending NaN into the optimizer or silently changing case weights.
    """

    def __init__(self, terms=None):
        super().__init__()
        self.scorer = bc.load_scorer()
        self.leads = tuple(bc.load_cases()["leads_h"])
        rows = self.scorer["terms"]
        if self.scorer["references"]["status"] != "frozen":
            raise ValueError("hillclimb skill requires frozen reference values")
        self.terms = tuple(k for k, v in rows.items() if v["metric"] != "ets") if terms is None else tuple(terms)
        if not self.terms or len(self.terms) != len(set(self.terms)):
            raise ValueError("select one or more distinct scorer terms")
        for name in self.terms:
            if name not in rows:
                raise ValueError(f"unknown hillclimb term {name}")
            if rows[name]["metric"] not in ("rmse", "acc"):
                raise ValueError(f"{name} counts threshold crossings. Use score_runs for the exact metric")

    def _grid(self, forecast, truth, rule, lead, region):
        from ..hillclimb.bench_fields import LAT15
        from ..hillclimb.bench_score import TRUTHS
        var = rule["var"]
        f = forecast[f"fc_{lead}_{var}"].double()
        obs = _tensor(truth[f"{TRUTHS[rule['truth']]}_{lead}_{var}"], f)
        if f.shape != obs.shape or f.shape != (len(LAT15), 240):
            raise ValueError(f"{var} needs matching 1.5 degree global fields")
        lat = _tensor(LAT15, f)[:, None]
        lo, hi = self.scorer["regions"][region]
        live = (lat >= lo) & (lat <= hi) & torch.isfinite(obs) & torch.isfinite(f)
        if var in ("mslp", "t850"):
            live = live & _tensor(truth["mask_" + var], f).bool()
        weight = torch.where(live, lat.deg2rad().cos().clamp_min(0), 0.)
        weight = weight / weight.sum()
        if rule["metric"] == "rmse":
            return (weight * torch.where(live, f - obs, 0.).square()).sum()
        clim = _tensor(truth[f"clim_{lead}_{var}"], f)

        def center(a):
            z = torch.where(live, a - clim, 0.)
            return z - (weight*z).sum()

        a, b = center(f), center(obs)
        return (weight*a*b).sum() / ((weight*a.square()).sum() * (weight*b.square()).sum()).sqrt()

    def _observations(self, forecast, truth, family, variable):
        errors, masks = [], []
        for lead in self.leads:
            suffix = f"{lead}_{family}_"
            if "obs_" + suffix + "t" not in truth:
                continue
            components = ("t",) if variable == "t" else ("u", "v")
            field = forecast["eq_" + suffix + components[0]]
            lat = _tensor(truth["obs_" + suffix + "lat"], field)
            live = lat.abs() <= 90
            flag = "obs_" + suffix + ("qct" if variable == "t" else "qcw")
            if flag in truth:
                live = live & _tensor(truth[flag], field).bool()
            sq = 0.
            for comp in components:
                f = forecast["eq_" + suffix + comp].double()
                obs = _tensor(truth["obs_" + suffix + comp], f)
                if f.shape != lat.shape or f.shape != obs.shape:
                    raise ValueError(f"{family} forecast, latitude and observation shapes disagree")
                live = live & torch.isfinite(obs) & torch.isfinite(f)
                sq = sq + torch.where(live, f-obs, 0.).square()
            errors.append(torch.where(live, sq, 0.).sum())
            masks.append(live.sum())
        if not masks:
            raise ValueError(f"no {family} observations in the pack")
        return sum(errors) / sum(masks)

    def skills(self, forecast, truth):
        """Per-term skill against the frozen references. All tensors remain connected."""
        if isinstance(forecast, dict):
            forecast, truth = [forecast], [truth]
        if not len(forecast) or len(forecast) != len(truth):
            raise ValueError("pair each forecast with one truth pack")
        scores = {}
        for name in self.terms:
            r = self.scorer["terms"][name]
            ref = self.scorer["references"]["values"][name]
            pairs = tuple(zip(forecast, truth))
            if "family" in r:
                scores[name] = _mean([1 - _rmse(_mean([self._observations(f, t, r["family"], v)
                                                       for f, t in pairs]))/ref[v] for v in r["vars"]])
            elif r["metric"] == "acc":
                acc = _mean([self._grid(f,t,r,r["lead_h"][0],region)
                             for f,t in pairs for region in r["regions"]])
                scores[name] = (acc-ref)/(1-ref)
            else:
                mse = _mean([self._grid(f,t,r,h,"globe") for f,t in pairs for h in self.leads])
                scores[name] = 1 - _rmse(mse)/ref
        # One synchronization for the whole objective on a GPU. The official
        # scorer can omit undefined comparisons, which would change the loss
        # being optimized between calls. Require support for the chosen terms.
        valid = torch.isfinite(torch.stack(list(scores.values()))).detach()
        if not valid.all():
            missing = [k for k, ok in zip(scores, valid.tolist()) if not ok]
            raise ValueError(f"undefined hillclimb terms {missing}. Check valid pairs and anomaly variance")
        return scores

    def forward(self, forecast, truth):
        scores = self.skills(forecast, truth)
        weights = {k:self.scorer["terms"][k]["weight"] for k in scores}
        return -sum(weights[k]*v for k,v in scores.items())/sum(weights.values())
