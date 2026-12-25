"""Guards on single columns of the 4D-Var's backward run: one inside the run, step by step, and one on its result before the smoothing spreads it.

THE BREAKAGE THIS PREVENTS: in a few of some 121,000 columns the backward run of the model grows without bound. The gradient of 26 August
2026 (3 km, 15 minutes) differed by 42 percent in the wind and by 94 percent in the updraught between two starts one rounding of 32 bits
apart, and nearly all of it stood in fewer than 20 columns. ``step_limits.clip_gradient`` comes after the smoothing, where one bad column has
become a patch some 20 km wide, and it judges a block by its own largest values.

``StepGuard`` ("steps") stands behind every backward step of the cloud scheme, where such a column is made (26 August: one column grew 40 times in one step,
163 times in the same step from the start one rounding apart). The size of a column is the root of the sum of squares, over levels and fields, of the slope times
a change of ordinary size there. In one step it may grow ``grow`` times, or up to the size that one column in a hundred has at that step, whichever is more,
but never above ``ceiling`` times the size that one in a thousand has (a column that grows in several steps one after another: cell 18680 with noise 3);
what is above is scaled down, the whole column by one factor, before the winds carry it to the neighbours. From the second round on the log also says how many
columns stand above ``before_times`` their size at the same backward step of the round before; ``hold_to_before`` cuts those too.

``ColumnGuard`` ("ends") looks at the end of the backward run, for each of the eight three-dimensional fields of the control (wind u and v, updraught, warmth,
vapour, rain, snow, graupel). A column is held against

  round 1        the middle value of its neighbourhood (the median over the cell and its neighbours, taken ``rings`` times, so a group of bad
                 columns up to about that many cells wide does not lift its own yardstick),
  later rounds   the largest size the column and its neighbours had in the round before, after that round's cut,

and in both cases against the size that one column in a hundred reaches, which is always allowed. What stands above ``times`` the yardstick is scaled
down to it, the whole column of that field by one factor, so its shape over height and its sign stay. With ``level_times`` a single level is held in addition to
that many times the value that one column in a thousand reaches at that level.

Both limit what a wrong or useless slope can do; they do not make the slope right. Every round says how many columns were cut and by how much.
On several cards sizes and yardsticks are made from all cards together, so the cut is the same as on one.
"""
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Sequence

import cupy as cp
import numpy as np

FIELDS = ("u", "v", "w", "th", "qv", "sr", "ss", "sg")
#: "block" (what a run uses unless asked): the clip after the smoothing alone, as it was before. "steps": the guard inside the backward run as well. "ends": the one on its result as
#: well. "columns": both.
NAMES = ("block", "steps", "ends", "columns")


def guard_name(name: Optional[str] = None) -> str:
    """The guard asked for: WOOF_RDA_GRADIENT_GUARD, or else the recipe's guardrails.gradient_guard, or else the old one."""
    got = (os.environ.get("WOOF_RDA_GRADIENT_GUARD", "").strip() or name or NAMES[0]).lower()
    if got not in NAMES:
        raise ValueError(f"gradient guard {got!r} is not known; choose one of {', '.join(NAMES)}")
    return got


class _OverCards:
    """Values made from the columns of all cards together; with ``comm=None`` there is one card."""
    comm: Optional[Any] = None
    n_own: int = 0

    def _top(self, x: cp.ndarray, share: float) -> np.ndarray:
        """For each row the value that this share of all columns (of every card) reaches."""
        n = int(self.comm.allreduce_sum_f64(np.asarray([self.n_own], dtype=np.float64))[0]) if self.comm is not None else self.n_own
        m = max(1, int(round(share * n)))
        k = min(m, self.n_own)
        top = cp.sort(x[:, : self.n_own], axis=1)[:, self.n_own - k:]
        if self.comm is None:
            return cp.asnumpy(top[:, 0])
        full = cp.zeros((x.shape[0], m), dtype=cp.float32)
        full[:, :k] = top
        every = np.asarray(self.comm.allgather_1d_f32(full.ravel())).reshape(-1, x.shape[0], m).transpose(1, 0, 2).reshape(x.shape[0], -1)
        return np.sort(every, axis=1)[:, -m]

    def _sum(self, v: Sequence[float]) -> np.ndarray:
        a = np.asarray(v, dtype=np.float64)
        return a if self.comm is None else np.asarray(self.comm.allreduce_sum_f64(a), dtype=np.float64)

    def _max(self, v: Sequence[float]) -> np.ndarray:
        a = np.asarray(v, dtype=np.float32)
        return a if self.comm is None else np.asarray(self.comm.allgather_1d_f32(cp.asarray(a))).reshape(-1, a.size).max(axis=0)


class StepGuard(_OverCards):
    """See the head of the file. The minimiser calls begin_round and end_round, the model calls the guard after each backward step of the cloud scheme."""

    #: a change of ordinary size: 0.5 K, 0.5 m/s, 0.63 g/kg of vapour; for condensed water twice .02 times its root (the control's own form); numbers 30 percent
    THETA, W, QV, ROOT, NUMBER = 0.5, 0.5, 6.3e-4, 0.04, 0.3

    def __init__(self, n_owned: int, *, comm: Optional[Any] = None, cell_numbers: Optional[np.ndarray] = None, tag: str = "4dvar", grow: float = 3.0, common: float = 0.01, ceiling: float = 3.0,
                 before_times: float = 10.0, hold_to_before: bool = False) -> None:
        self.n_own, self.comm, self.tag = int(n_owned), comm, tag
        self.rank = int(comm.rank) if comm is not None else 0
        self.numbers = np.arange(self.n_own) if cell_numbers is None else np.asarray(cell_numbers)[: self.n_own]
        self.grow, self.common, self.ceiling = float(grow), float(common), float(ceiling)
        self.before_times, self.hold_to_before = float(before_times), bool(hold_to_before)
        self.rounds: List[Dict[str, Any]] = []
        self.before: Dict[int, cp.ndarray] = {}                              # sizes after the cut, by backward step, of the round before
        self.on = False

    def begin_round(self) -> None:
        self.on, self.calls, self.cut, self.jumped = True, 0, [], []

    def _size(self, model: Any, xbar: Any) -> cp.ndarray:
        n, f, st = self.n_own, np.float32, model.dycore.atmosphere.state          # the state before the cloud scheme's step
        rho = st.rho[:, :n]
        s = cp.sum(cp.square(xbar["rho_theta"][:, :n] * rho * f(self.THETA)), axis=0) + cp.sum(cp.square(xbar["rho_w"][1:-1, :n] * rho[1:] * f(self.W)), axis=0)
        for i, name in enumerate(model.scalar_names):
            q = st.scalars[i, :, :n]
            unit = f(self.QV) if name == "qv" else f(self.NUMBER) * q if name in ("ni", "nr") else f(self.ROOT) * cp.sqrt(cp.maximum(q, f(0)) + f(1e-8))
            s += cp.sum(cp.square(xbar["scalars"][i][:, :n] * unit), axis=0)
        return cp.sqrt(s)

    def __call__(self, model: Any, before: Any, after: Dict[str, cp.ndarray]) -> Dict[str, cp.ndarray]:
        if not self.on:
            return after
        self.calls += 1
        came, left = self._size(model, before), self._size(model, after)
        good = cp.isfinite(left)
        left = cp.where(good, left, np.float32(0))
        usual = np.float32(self._top(left[None], self.common)[0])
        cap = cp.maximum(np.float32(self.grow) * came, usual)
        if self.ceiling > 0:                                                 # growth in several steps one after another ends here
            cap = cp.minimum(cap, np.float32(self.ceiling * max(float(self._top(left[None], 0.001)[0]), 1e-30)))
        was = self.before.get(self.calls)
        if was is not None:                                                  # against the same backward step of the round before
            held = cp.maximum(np.float32(self.before_times) * was, usual)
            if self.hold_to_before:
                cap = cp.minimum(cap, held)
            self.jumped.append((cp.minimum(left, cap) > held * np.float32(1.0001)).sum())
        over = (left > cap) | ~good
        self.before[self.calls] = cp.minimum(left, cap)
        n = int(over.sum())
        if n == 0:
            return after
        factor = cp.where(good, cp.where(over, cap / cp.maximum(left, np.float32(1e-30)), np.float32(1)), np.float32(0)).astype(cp.float32)
        at = cp.nonzero(over)[0]
        rows = np.stack([cp.asnumpy(at), cp.asnumpy(factor[at]), cp.asnumpy(came[at]), cp.asnumpy(left[at])], axis=1).astype(np.float64)
        self.cut += [(self.calls, int(self.numbers[int(c)]), float(1.0 / max(k, 1e-30)), float(b), float(a)) for c, k, b, a in rows]
        for k, x in after.items():                                           # in place, the cut columns only: the card is full at this point of the run
            if k != "rho_u":
                x[..., at] = cp.where(good[at], x[..., at], np.float32(0)) * factor[at]
        return after

    def end_round(self) -> None:
        self.on = False
        jumped = int(self._sum([float(sum(int(j) for j in self.jumped))])[0])
        cut = self.cut if self.comm is None else [c for part in (self.comm.gather_obj(self.cut, dst=0) or []) for c in part]
        if self.rank != 0:
            return
        worst = sorted(cut, key=lambda c: -c[2])[:5]
        row = {"round": len(self.rounds) + 1, "backward_steps": self.calls, "cuts": len(cut), "columns": len({c[1] for c in cut}),
               "worst": [{"backward_step": s, "cell": c, "cut": round(x, 2), "grew": round(a / max(b, 1e-30), 1), "size": float(f"{a:.4g}")} for s, c, x, b, a in worst]}
        if len(self.rounds) > 0:
            row["left_over_the_round_before"] = {"times": self.before_times, "columns_and_steps": jumped, "held": self.hold_to_before}
        self.rounds.append(row)
        print(f"[{self.tag}] step guard, round {row['round']}: {row['cuts']} cuts in {row['columns']} columns over {self.calls} backward steps of the cloud scheme"
              + ("; largest: " + ", ".join(f"step {w['backward_step']} cell {w['cell']} grew {w['grew']:g} times, cut {w['cut']:g} times" for w in row["worst"][:3]) if worst else "")
              + (f"; {jumped} left more than {self.before_times:g} times their size in the round before" if len(self.rounds) > 1 else ""), flush=True)


class ColumnGuard(_OverCards):
    def __init__(self, cells_on_cell: cp.ndarray, n_owned: int, *, comm: Optional[Any] = None, halo: Optional[Any] = None, tag: str = "4dvar",
                 times: float = 3.0, rings: int = 3, always: float = 0.5, before_times: float = 3.0, level_times: float = 0.0) -> None:
        nb = cp.asarray(cells_on_cell, dtype=cp.int32)
        self.n_loc, self.n_own = int(nb.shape[0]), int(n_owned)
        self.there = (nb >= 0) & (nb < self.n_loc)
        self.nb = cp.where(self.there, nb, 0)
        self.mid = (self.there.sum(axis=1).astype(cp.int32)) // 2            # place of the middle value among the cell and its neighbours
        self.comm, self.halo, self.tag = comm, halo, tag
        self.rank = int(comm.rank) if comm is not None else 0
        self.times, self.rings, self.always, self.before_times, self.level_times = float(times), int(rings), float(always), float(before_times), float(level_times)
        self.before: Optional[cp.ndarray] = None                             # sizes after the cut of the round before, field by local cell
        self.common_before: Optional[np.ndarray] = None
        self.rounds: List[Dict[str, Any]] = []

    # ---- pieces -------------------------------------------------------------------------------------------------------------------------
    def _all(self, own: cp.ndarray) -> cp.ndarray:
        """own columns -> own and halo columns"""
        out = cp.zeros((own.shape[0], self.n_loc), dtype=cp.float32)
        out[:, : self.n_own] = own
        if self.halo is not None:
            self.halo.exchange_cell_1ring_nzc_fwd(out)
        return out

    def _middle(self, x: cp.ndarray) -> cp.ndarray:
        t = cp.concatenate([x[:, :, None], cp.where(self.there[None], x[:, self.nb], cp.float32(cp.inf))], axis=2)[:, : self.n_own]
        t = cp.sort(t, axis=2)
        return self._all(cp.take_along_axis(t, self.mid[None, : self.n_own, None], axis=2)[:, :, 0])

    def _largest_around(self, x: cp.ndarray) -> cp.ndarray:
        return cp.maximum(x, cp.where(self.there[None], x[:, self.nb], cp.float32(0)).max(axis=2))[:, : self.n_own]

    # ---- the guard ----------------------------------------------------------------------------------------------------------------------
    def __call__(self, fields: Sequence[cp.ndarray], units: Sequence[Any]) -> List[cp.ndarray]:
        """fields: eight arrays (levels, own columns), the slope before the smoothing; units: for each the spread, times mask and shape where there
        are any (a number or an array). Gives the cut fields back, not multiplied by the units."""
        fields = list(fields)
        n_cut_level = [0] * len(fields)
        sizes = []
        for i, (a, u) in enumerate(zip(fields, units)):
            inside = a * u                                                   # the slope in units of the control, zero where the control does not reach
            if self.level_times > 0:
                m = cp.abs(inside)
                lim = cp.asarray(self.level_times * self._top(m, 0.001), dtype=cp.float32)[:, None]
                over = (m > lim) & (lim > 0)
                n_cut_level[i] = int(over.any(axis=0).sum())
                part = cp.where(over, lim / cp.maximum(m, np.float32(1e-30)), np.float32(1)).astype(cp.float32)
                fields[i], inside = a * part, inside * part
                del m, over, part
            sizes.append(cp.sqrt(cp.sum(cp.square(inside), axis=0)))
        size = cp.stack(sizes)
        common = self._top(size, 0.01)                                       # the size one column in a hundred reaches
        if self.before is None:
            yard = self._all(size)
            for _ in range(self.rings):
                yard = self._middle(yard)
            cap = np.float32(self.times) * yard[:, : self.n_own]
            against = "its neighbours"
        else:
            cap = np.float32(self.before_times) * self._largest_around(self.before)
            common = np.minimum(common, self.common_before)
            against = "the round before"
        cap = cp.maximum(cap, cp.asarray(self.always * common, dtype=cp.float32)[:, None])
        factor = cp.where(size > cap, cap / cp.maximum(size, np.float32(1e-30)), np.float32(1)).astype(cp.float32)
        after = size * factor
        row: Dict[str, Any] = {"round": len(self.rounds) + 1, "against": against, "fields": {}}
        cut = factor < 1
        counts = self._sum([float(x) for x in cp.asnumpy(cut.sum(axis=1))] + [float(cut.any(axis=0).sum())] + n_cut_level)
        most = self._max([float(x) for x in cp.asnumpy(1.0 / factor.min(axis=1))])
        s2 = self._sum([float(x) for x in cp.asnumpy(cp.sum(size.astype(cp.float64) ** 2, axis=1))] + [float(x) for x in cp.asnumpy(cp.sum(after.astype(cp.float64) ** 2, axis=1))])
        n = len(fields)
        for i, f in enumerate(FIELDS[:n]):
            row["fields"][f] = {"columns": int(counts[i]), "largest_cut": round(float(most[i]), 2), "size": float(f"{np.sqrt(s2[i]):.5g}"), "size_after": float(f"{np.sqrt(s2[n + i]):.5g}"),
                                "columns_cut_at_a_level": int(counts[n + 1 + i])}
        row["columns"] = int(counts[n])
        self.rounds.append(row)
        if self.rank == 0:
            print(f"[{self.tag}] column guard, round {row['round']} (against {against}): {row['columns']} columns cut; "
                  + ", ".join(f"{f} {r['columns']} (at most {r['largest_cut']:g} times, size {r['size']:g} > {r['size_after']:g})" for f, r in row["fields"].items() if r["columns"]), flush=True)
        self.before = self._all(after)
        self.common_before = self._top(after, 0.01)
        return [a * factor[i][None] for i, a in enumerate(fields)]


def install(name: str, model: Any, control: Any, base: Any, n_owned: int, *, comm: Optional[Any] = None, tag: str = "4dvar") -> Dict[str, Any]:
    """Puts the guards of that name on the model and on the control transform, and takes away what a pass before had put there.
    ``base`` holds the mesh (``geom``) and on several cards the exchange of halos; with "block" none of it is read."""
    steps = ends = None
    if name in ("steps", "columns"):
        steps = StepGuard(n_owned, comm=comm, cell_numbers=getattr(base.geom, "cell_l2g", None) if comm is not None else None, tag=tag)
    if name in ("ends", "columns"):
        ends = ColumnGuard(base.geom.cellsOnCell, n_owned, comm=comm, halo=base.halo_exch if comm is not None else None, tag=tag)
    model.step_guard, control.column_guard = steps, ends
    return {"steps": steps, "ends": ends}


def receipt(name: str, guards: Dict[str, Any]) -> Dict[str, Any]:
    return {"gradient_guard": name, **{f"gradient_guard_{k}": list(g.rounds) for k, g in guards.items() if g is not None}}
