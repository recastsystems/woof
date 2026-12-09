# SPDX-License-Identifier: Apache-2.0
"""rank_map: each rank plan's map back to the global mesh (rank-gather.json) for a fresh split recording.

``record --ranks N`` (and the door's ``--record-ranks N``) seals a rank-thread recording and cuts it into N rank plans
``PREFIX-r0 .. PREFIX-r<N-1>``, but writes no ``rank-gather.json``; the door's split route (``--cards A,B
--rank-plans PREFIX``) and every gather of a split gradient need one per rank plan. This module writes them from the
one-card recording of the same start (``--plan``) and the rank plans alone, by matching words:

* the rank layout (``samehost_layouts_v841`` K=3: each rank's local-to-global cell, edge and vertex order, owned
  first) is the one the recording ran on (``--layout``/``--partition``) or the one ``build_assets`` makes for the
  mesh; which layout is which rank plan is found by theta_m's start words, so the splitter's thread order does not
  matter;
* boundary 0: every field of the one-card plan's ``alloc-map.json`` (and each of its copies) is found in each rank
  plan as the allocation whose start words equal the one-card start words gathered through that rank's layout,
  word for word (entity axis local, then owned; standalone buffers before slabs);
* end-of-step boundaries (``steps``): each rank's own owner of the field at that boundary, from the recording's
  boundary record (``state.jsonl.gz``, the observer's named fields of every rank thread at every step boundary, which
  the recorder keeps in the package) joined to ``catalog-a.json`` as the one-card alloc map joins it; a package
  without that record falls back to a vote (the rank allocation the same launch and argument slot names last in that
  step), and says so.

Nothing here is guessed silently: a field or step that does not match is an error naming it. The format, its reader
and the gather rule are ``woof.hex.ad.rank_gather``'s; ``save`` and ``write_rank_alloc_map`` there write the files.

THE BREAKAGE THIS PREVENTS: no tool in the package wrote a rank map for a fresh split recording (two scripts beside
the seam-wind example did), so a split recorded with ``record --ranks N`` could not run through the door, and the
learned-correction slot could not be trained on two ranks. Those scripts are this module, with a test and a door
hook.

Run: ``python -m woof.hex.ad.rank_map --native-plan ONE --rank-prefix PREFIX --ranks N --grid GRID.nc [--layout L.npz
--partition P] [--steps 1,2]``. The door calls ``ensure`` when ``--rank-plans`` names plans without maps.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

from . import rank_gather as rg

MADE_BY = "woof.hex.ad.rank_map (start words matched through the rank layouts; end steps by the writing launch)"


class RankMapError(rg.RankGatherError):
    pass


def _say(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


# ------------------------------------------------------------------------------------------------ payloads
def load_initial(plan_dir: Path, alloc_entry: dict) -> np.ndarray | None:
    """An allocation's recorded start words (float32 view), or None when the plan keeps none."""
    init = alloc_entry.get("initial")
    if not init:
        return None
    p = Path(plan_dir) / init["path"]
    if not p.is_file():
        return None
    raw = gzip.decompress(p.read_bytes()) if init.get("encoding") == "gzip" else p.read_bytes()
    return np.frombuffer(raw, "<f4")


def _view(buf: np.ndarray, shape, strides, offset_bytes: int) -> np.ndarray:
    if offset_bytes % 4:
        raise RankMapError(f"a view at byte {offset_bytes} is not on a 4-byte word")
    return np.lib.stride_tricks.as_strided(buf[offset_bytes // 4:], shape=tuple(shape), strides=tuple(strides))


def _anchor(words: np.ndarray):
    """A nonzero run of up to 16 words inside the expected words, so a byte search never scans zero runs."""
    flat = words.ravel()
    nz = np.flatnonzero(flat)
    if nz.size == 0:
        return None
    i0 = int(nz[nz.size // 2])
    n = min(16, flat.size - i0)
    if n < 4 and flat.size >= 4:
        i0, n = flat.size - 4, 4
    return i0, flat[i0:i0 + n].tobytes()


def _c_strides(shape) -> list[int]:
    out, acc = [], 4
    for s in reversed(shape):
        out.insert(0, acc)
        acc *= int(s)
    return out


# ------------------------------------------------------------------------------------------------ layouts
def _entities(ly) -> dict:
    return {"cell": {"l2g": "l2g-cell.i32", "owned": int(ly.n_owned_cells), "local": int(ly.n_local_cells),
                     "_l2g": np.asarray(ly.cell_l2g, np.int64)},
            "edge": {"l2g": "l2g-edge.i32", "owned": int(ly.n_owned_edges), "local": int(ly.n_local_edges),
                     "_l2g": np.asarray(ly.edge_l2g, np.int64)},
            "vertex": {"l2g": "l2g-vertex.i32", "owned": int(ly.n_owned_vertices), "local": int(ly.n_local_vertices),
                       "_l2g": np.asarray(ly.vertex_l2g, np.int64)}}


def load_layouts(grid: Path, ranks: int, cache_dir: Path, layouts_file: Path | None = None,
                 part_file: Path | None = None) -> list:
    """The K=3 same-host layouts the recording ran on (given), or the ones ``build_assets`` makes for this mesh."""
    from woof.hex.drivers.samehost_layouts_v841 import build_assets
    from woof.hex.file_digest import sha256_file
    from woof.hex.partition_assets_v841 import load_layouts_npz
    if (layouts_file is None) != (part_file is None):
        raise RankMapError("give both the layout (--layout) and the partition (--partition), or neither")
    if layouts_file is None:
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        receipt = build_assets(Path(grid), ranks=ranks, output_dir=Path(cache_dir))
        layouts_file, part_file = Path(receipt["layouts"]), Path(receipt["part"])
    layouts = load_layouts_npz(layouts_file, expect_mesh_sha256=sha256_file(grid),
                               expect_part_sha256=sha256_file(part_file), expect_halo_rings=3)
    if len(layouts) != ranks:
        raise RankMapError(f"{layouts_file}: {len(layouts)} layouts for {ranks} ranks")
    return layouts


# ------------------------------------------------------------------------------------------------ boundary 0
def _rank_buffers(rank_dir: Path) -> list[tuple[int, int, np.ndarray, bytes]]:
    plan = json.loads((rank_dir / "plan.json").read_text())
    out = []
    for a in plan["allocations"]:
        buf = load_initial(rank_dir, a)
        if buf is not None:
            out.append((int(a["id"]), int(a["bytes"]), buf, buf.tobytes()))
    return out


def _order_layouts(native_dir: Path, nat_map: dict, nat_allocs: dict, bufs: list, layouts: list, n_cells: int) -> list:
    """Layout j for rank plan k, by theta_m's start words (the splitter numbers ranks by thread order)."""
    spec = nat_map["fields"]["theta_m"]
    g = _view(load_initial(native_dir, nat_allocs[int(spec["allocation"])]), spec["shape"], spec["strides"],
              int(spec.get("offset", 0)))
    pad = int(spec["shape"][-1]) - n_cells
    out, used = [None] * len(bufs), set()
    for k, rank_bufs in enumerate(bufs):
        for j, ly in enumerate(layouts):
            if j in used:
                continue
            l2g = np.asarray(ly.cell_l2g, np.int64)
            nc = int(ly.n_local_cells)
            shape = list(spec["shape"][:-1]) + [nc + pad]
            words = int(np.prod(shape))
            want = np.ascontiguousarray(np.take(g, l2g, axis=-1), dtype="<f4").view(np.uint32)
            if any(words * 4 <= nbytes <= words * 4 + 4096
                   and np.array_equal(buf[:words].reshape(shape)[..., :nc].view(np.uint32), want)
                   for _aid, nbytes, buf, _raw in rank_bufs):
                out[k] = ly
                used.add(j)
                break
        if out[k] is None:
            raise RankMapError(f"rank plan {k}: no layout's theta_m start words are in it (the recording ran on "
                               "another partition: give it with --layout and --partition)")
    return out


def _find_local(spec: dict, g_arr: np.ndarray, ent: dict | None, pad: int, rank_bufs: list) -> list[tuple]:
    """Every rank allocation (and byte) whose start words equal the field's one-card start words gathered through
    the rank's layout: standalone buffers first (entity axis local, then owned), then slabs inside larger ones."""
    shape = list(spec["shape"])
    if ent is None:   # a replicated copy: the same words on every rank
        kinds = [("replicated", None, (0,))]
    else:
        kinds = [("local", ent["local"], (pad, 0, 1)), ("owned", ent["owned"], (0, 1))]
    standalone, slabs, seen = [], [], set()
    for kind, count, pads in kinds:
        core = (np.ascontiguousarray(g_arr, dtype="<f4") if ent is None
                else np.ascontiguousarray(np.take(g_arr, ent["_l2g"][:count], axis=-1), dtype="<f4"))
        want = core.view(np.uint32)
        anchor = _anchor(want)
        for extra in dict.fromkeys(pads):
            loc_shape = shape if ent is None else shape[:-1] + [count + extra]
            loc_strides = _c_strides(loc_shape)
            words = int(np.prod(loc_shape))
            nbytes_want = words * 4
            for aid, nbytes, buf, _raw in rank_bufs:
                if nbytes_want <= nbytes <= nbytes_want + 4096 and (aid, 0) not in seen:
                    got = buf[:words].reshape(loc_shape)
                    got = got if ent is None else got[..., :count]
                    if np.array_equal(got.view(np.uint32), want):
                        seen.add((aid, 0))
                        standalone.append((aid, 0, loc_shape, loc_strides, count, kind))
            if anchor is None:
                continue
            a_i, needle = anchor
            flat_i = int(np.ravel_multi_index(np.unravel_index(a_i, core.shape), loc_shape))
            for aid, nbytes, buf, raw in rank_bufs:
                if nbytes <= nbytes_want + 4096:
                    continue
                pos, hits = 0, 0
                while hits < 64:
                    hit = raw.find(needle, pos)
                    if hit < 0:
                        break
                    pos = hit + 4
                    at = hit - flat_i * 4
                    if at < 0 or at % 4 or at + nbytes_want > nbytes or (aid, at) in seen:
                        continue
                    hits += 1
                    got = buf[at // 4: at // 4 + words].reshape(loc_shape)
                    got = got if ent is None else got[..., :count]
                    if np.array_equal(got.view(np.uint32), want):
                        seen.add((aid, at))
                        slabs.append((aid, at, loc_shape, loc_strides, count, kind))
    return standalone + slabs


def _first_step_cmds(plan: dict) -> list:
    """The launches of the plan's first step (its cadence's first blocks, else block step_01)."""
    blocks = plan.get("blocks") or {}
    cadence = plan.get("cadence") or []
    names = cadence[0] if cadence else [k for k in ("step_01", "step_1", "1") if k in blocks][:1]
    out = []
    for name in names:
        b = blocks.get(name) or []
        out += b if isinstance(b, list) else (b.get("commands") or b.get("operations") or [])
    return out


def roles(plan: dict) -> dict:
    """allocation -> Counter of (launch, argument slot) naming it in the first step: what the allocation is for."""
    out: dict = {}
    for (fn, slot), refs in _signatures(_first_step_cmds(plan)).items():
        for a, _o in refs:
            out.setdefault(a, Counter())[(fn, slot)] += 1
    return out


def _pair_copies(global_ids: list[int], nat_roles: dict, rank_roles: list[dict], rank_matches: list[list[tuple]],
                 pairing: str = "role", standalone=None) -> tuple[list[list[tuple]], dict]:
    """Pair the one-card copies of a field (the alloc-map's allocation, then its copies) with rank allocations.

    Several allocations of a plan can hold the same start words (a field and the copy a step reads, a time level and
    its twin), and only one of them plays the role the one-card allocation plays. "role" (default): each one-card
    copy takes the rank match whose first-step uses (launch and argument slot) overlap its own the most, ties to the
    earlier match; "order": the matches in the order found (standalone buffers first), the earlier rule.
    A one-card copy that is a standalone buffer (``standalone[g]``) is paired with a standalone rank match when
    there is one. Returns the pairs per rank and a report of the fields where the two rules differ."""
    n = min([len(global_ids)] + [len(m) for m in rank_matches])
    if pairing == "order":
        return [m[:n] for m in rank_matches], {}
    standalone = standalone or {}
    out, moved = [], {}
    for k, matches in enumerate(rank_matches):
        free = list(matches)
        chosen = []
        for g in global_ids[:n]:
            want = nat_roles.get(g, Counter())
            pool = [i for i, c in enumerate(free) if (c[1] == 0) == bool(standalone.get(g, True))] or \
                list(range(len(free)))
            score = {i: sum((want & rank_roles[k].get(free[i][0], Counter())).values()) for i in pool}
            best = max(pool, key=lambda i: (score[i], -i))
            chosen.append(free.pop(best))
        out.append(chosen)
        by_order = [c[0] for c in matches[:n]]
        if [c[0] for c in chosen] != by_order:
            moved[k] = {"order": by_order, "role": [c[0] for c in chosen],
                        "candidates": [c[0] for c in matches]}
    return out, moved


def initial_maps(native_dir: Path, rank_dirs: list[Path], layouts: list, say=_say, pairing: str = "role",
                 report: dict | None = None) -> list[dict]:
    """The N rank maps at boundary 0 (step 0), every field of the one-card plan's alloc-map. ``report`` (a dict)
    receives, per field, the ranks where the role pairing chose another allocation than the order pairing."""
    native_dir = Path(native_dir)
    nat_map = json.loads((native_dir / "alloc-map.json").read_text())
    nat_plan = json.loads((native_dir / "plan.json").read_text())
    nat_allocs = {int(a["id"]): a for a in nat_plan["allocations"]}
    nat_roles = roles(nat_plan)
    rank_roles = [roles(json.loads((Path(d) / "plan.json").read_text())) for d in rank_dirs]
    nat_sha = hashlib.sha256((native_dir / "plan.json").read_bytes()).hexdigest()
    n_cells, n_edges, n_verts = (int(layouts[0]._global_cells), int(layouts[0]._global_edges),
                                 int(layouts[0]._global_vertices))
    bufs = [_rank_buffers(Path(d)) for d in rank_dirs]
    layouts = _order_layouts(native_dir, nat_map, nat_allocs, bufs, layouts, n_cells)
    docs = [{"schema": rg.SCHEMA, "rank": k, "ranks": len(rank_dirs),
             "global_plan": {"path": str(native_dir), "plan_sha256": nat_sha},
             "entities": _entities(ly), "fields": {}, "steps": [0], "made_by": MADE_BY}
            for k, ly in enumerate(layouts)]
    for name, spec in sorted(nat_map["fields"].items()):
        shape, strides, off = list(spec["shape"]), list(spec["strides"]), int(spec.get("offset", 0))
        last = shape[-1]
        grid, pad = None, 0
        for e, n in (("cell", n_cells), ("edge", n_edges), ("vertex", n_verts)):
            if last in (n, n + 1):
                grid, pad = e, last - n
                break
        global_ids = [int(spec["allocation"])] + [int(c) for c in spec.get("copies", [])]
        first = load_initial(native_dir, nat_allocs[global_ids[0]])
        if first is None:
            raise RankMapError(f"{name}: the one-card plan keeps no start words for allocation {global_ids[0]}")
        g_arr = _view(first, shape, strides, off)
        matches = []
        for k in range(len(rank_dirs)):
            ent = docs[k]["entities"][grid] if grid else None
            m = _find_local(spec, g_arr, ent, pad, bufs[k])
            if not m:
                raise RankMapError(f"{name} (one-card allocation {global_ids[0]}): no allocation of rank plan {k} "
                                   "holds its start words")
            matches.append(m)
        field_bytes = int(np.prod(shape)) * 4
        alone = {g: off == 0 and int(nat_allocs[g]["bytes"]) <= field_bytes + 4096 for g in global_ids}
        paired, moved = _pair_copies(global_ids, nat_roles, rank_roles, matches, pairing, alone)
        if moved:
            say(f"  {name}: the start words are in several rank allocations; paired by role: {moved}")
            if report is not None:
                report[name] = moved
        for k in range(len(rank_dirs)):
            g_copies, l_copies = [], []
            for g_aid, (l_aid, l_off, l_shape, l_strides, count, _kind) in zip(global_ids, paired[k]):
                g = {"alloc": g_aid, "offset": off, "shape": shape, "strides": strides, "step": 0}
                loc = {"alloc": l_aid, "offset": l_off, "shape": l_shape, "strides": l_strides, "step": 0}
                if grid:
                    g["axis"] = loc["axis"] = len(shape) - 1
                    loc["count"] = count
                g_copies.append(g)
                l_copies.append(loc)
            docs[k]["fields"][name] = {"grid": grid, "global": g_copies, "local": l_copies}
        say(f"  {name:24s} {grid or 'replicated':10s} one-card {global_ids[:len(paired[0])]} -> "
            + "; ".join(f"r{k} {[(c[0], c[1], c[5]) for c in paired[k]]}" for k in range(len(rank_dirs))))
    return docs


# ------------------------------------------------------------------------------------------------ end steps
def _refs(obj, prefix: str, fn: str):
    if isinstance(obj, dict):
        if isinstance(obj.get("allocation"), int):
            yield fn, prefix, int(obj["allocation"]), int(obj.get("offset", 0))
        else:
            for k, v in obj.items():
                if isinstance(v, (dict, list)):
                    yield from _refs(v, f"{prefix}.{k}" if prefix else k, fn)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            if isinstance(v, (dict, list)):
                yield from _refs(v, f"{prefix}[{i}]", fn)


def _signatures(cmds: list) -> dict:
    """(launch, argument slot) -> every (allocation, byte) it names, in launch order."""
    out: dict = {}
    for c in cmds:
        if not isinstance(c, dict):
            continue
        kind = str(c.get("kind") or c.get("op") or "cmd")
        fn = str(c.get("function") or c.get("kernel") or (c.get("name") if kind == "kernel" else None) or kind)
        for f, slot, a, o in _refs(c, "", f"{kind}:{fn}"):
            out.setdefault((f, slot), []).append((a, o))
    return out


def _step_cmds(blocks: dict, step: int) -> list:
    for key in (f"step_{step:02d}", f"step_{step}", str(step)):
        if key in blocks:
            b = blocks[key]
            return b if isinstance(b, list) else (b.get("commands") or b.get("operations") or [])
    raise RankMapError(f"step {step} is not among the plan's blocks ({sorted(blocks)[:6]} ...)")


STATE = "state.jsonl.gz"


def _owner(cat: list[dict], base: int, clock: int) -> tuple[int, int] | None:
    hit = [a for a in cat if a.get("recorded_base") is not None
           and int(a["recorded_base"]) <= base < int(a["recorded_base"]) + int(a["bytes"])
           and int(a.get("allocated_clock_ns") or 0) <= clock
           and (a.get("freed_clock_ns") is None or int(a["freed_clock_ns"]) > clock)]
    return (int(hit[0]["id"]), base - int(hit[0]["recorded_base"])) if len(hit) == 1 else None


def state_boundaries(rank_dirs: list[Path], docs: list[dict]) -> dict | None:
    """{rank: {boundary s: {field: (allocation, byte offset)}}} from the recording's boundary record, or None when the
    packages hold none. Each record line is one rank thread's named fields at boundary s (s = 1 is the start); it is
    that rank's when its cell and edge extents are the rank's local counts (plus MPAS's padding entry). Allocation ids
    are the recording's, which the rank plans keep. THE BREAKAGE THIS PREVENTS: the vote paired the 30 km row's edge
    wind at the end of step 2 with a pool region vector_momentum used during the step and other launches reused after
    (r0 769+41491456; the wind was at 793+46468096), so the seam-wind example's two-rank seed missed the wind (its
    primal check refused it) and every two-step split gradient was read from the wrong words."""
    st, cat = Path(rank_dirs[0]) / STATE, Path(rank_dirs[0]) / "catalog-a.json"
    if not st.is_file() or not cat.is_file():
        return None
    allocs = json.loads(cat.read_text())["allocations"]
    extents = [(int(d["entities"]["cell"]["local"]), int(d["entities"]["edge"]["local"])) for d in docs]
    if len(set(extents)) != len(extents):
        raise RankMapError(f"{st}: two ranks have the same local extents {extents}; the record cannot tell them apart")
    out: dict = {k: {} for k in range(len(docs))}
    with gzip.open(st, "rt") as f:
        for line in f:
            rec = json.loads(line)
            views = {**rec.get("fields", {}), **rec.get("saved_fields", {})}
            cells = {int(v["shape"][-1]) for n, v in views.items() if n in ("rho", "theta_m", "exner")}
            edges = {int(v["shape"][-1]) for n, v in views.items() if n in ("rho_u", "normal_velocity")}
            k = [i for i, (c, e) in enumerate(extents) if cells <= {c, c + 1} and edges <= {e, e + 1} and cells and edges]
            if len(k) != 1:
                raise RankMapError(f"{st}: boundary {rec['step']} names extents {sorted(cells)}/{sorted(edges)}, which "
                                   f"are not one rank's of {extents}")
            s = int(rec["step"])
            if s in out[k[0]]:
                raise RankMapError(f"{st}: rank {k[0]} has two records of boundary {s}")
            row = {}
            for name, v in views.items():
                o = _owner(allocs, int(v["base"]), int(rec["clock_ns"]))
                if o is None:
                    raise RankMapError(f"{st}: rank {k[0]} {name} at boundary {s}: no one live allocation holds base "
                                       f"{v['base']}")
                row[name] = o
            out[k[0]][s] = row
    return out


def add_end_steps(native_dir: Path, rank_dirs: list[Path], docs: list[dict], steps, fields=None, say=_say) -> None:
    """Append each field's end-of-step copy (alloc-map boundary step+1) for every step asked, in place."""
    nat_map = json.loads((Path(native_dir) / "alloc-map.json").read_text())
    nat_blocks = json.loads((Path(native_dir) / "plan.json").read_text())["blocks"]
    rank_plans = [json.loads((Path(d) / "plan.json").read_text()) for d in rank_dirs]
    sizes = []
    for rp in rank_plans:
        ab = {int(a["id"]): int(a["bytes"]) for a in rp["allocations"]}
        for cmds in rp["blocks"].values():
            for c in (cmds if isinstance(cmds, list) else (cmds.get("commands") or [])):
                if isinstance(c, dict) and c.get("kind") in ("allocate", "alloc", "device_alloc") and "bytes" in c:
                    key = "allocation" if "allocation" in c else "id"
                    if key in c:
                        ab[int(c[key])] = int(c["bytes"])
        sizes.append(ab)
    n = len(rank_dirs)
    exact = state_boundaries(rank_dirs, docs)
    if exact is None:
        say(f"  end steps by vote: the rank plans keep no boundary record ({STATE}); re-record to pair them exactly")
    for step in steps:
        bkey = str(int(step) + 1)
        if bkey not in nat_map.get("boundaries", {}):
            raise RankMapError(f"step {step}: the one-card alloc-map has no boundary {bkey}")
        nat_sigs = _signatures(_step_cmds(nat_blocks, int(step)))
        rk_sigs = [_signatures(_step_cmds(rp["blocks"], int(step))) for rp in rank_plans]
        for name, b in sorted(nat_map["boundaries"][bkey].items()):
            if (fields and name not in fields) or name not in docs[0]["fields"]:
                continue
            g_al, g_off = int(b["allocation"]), int(b.get("offset", 0))
            if any(int(c["alloc"]) == g_al and int(c["offset"]) == g_off and c.get("step") == int(step)
                   for c in docs[0]["fields"][name]["global"]):
                continue
            if exact is not None:
                miss = [k for k in range(n) if name not in exact[k].get(int(step) + 1, {})]
                if miss:
                    raise RankMapError(f"step {step} {name}: ranks {miss} have no recorded owner at boundary {bkey}")
                best, n_votes = tuple(exact[k][int(step) + 1][name] for k in range(n)), 0
                rep = {best: ("recorded boundary", None)}
            else:
                best = None
            cands = []
            for sig, lst in (nat_sigs.items() if best is None else ()):
                for rev in (-1, -2, -3):
                    if abs(rev) <= len(lst) and lst[rev] == (g_al, g_off):
                        if all(sig in rs and len(rs[sig]) >= abs(rev) for rs in rk_sigs):
                            cands.append((sig, rev))
                        break
            votes = Counter()
            if best is None:
                rep = {}
            for kernels_only in ((True, False) if best is None else ()):
                for sig, rev in cands:
                    if kernels_only != sig[0].startswith("kernel:"):
                        continue
                    tup = tuple(rk_sigs[k][sig][rev] for k in range(n))
                    ok = True
                    for k, (l_al, l_off) in enumerate(tup):
                        base = docs[k]["fields"][name]["local"][0]
                        need = int(base["strides"][0]) * int(base["shape"][0])
                        if sizes[k].get(l_al) is not None and l_off + need > sizes[k][l_al]:
                            ok = False
                    if ok:
                        votes[tup] += 1
                        rep.setdefault(tup, sig)
                if votes:
                    break
            if best is None:
                if not votes:
                    raise RankMapError(f"step {step} {name}: no launch writes one-card ({g_al}, {g_off}) last on every rank")
                best, n_votes = votes.most_common(1)[0]
            for k in range(n):
                base = docs[k]["fields"][name]["local"][0]
                g0 = docs[k]["fields"][name]["global"][0]
                g = {"alloc": g_al, "offset": g_off, "shape": list(g0["shape"]), "strides": list(g0["strides"]),
                     "step": int(step)}
                loc = {"alloc": best[k][0], "offset": best[k][1], "shape": list(base["shape"]),
                       "strides": list(base["strides"]), "step": int(step)}
                if "axis" in g0:
                    g["axis"], loc["axis"], loc["count"] = g0["axis"], base["axis"], base["count"]
                docs[k]["fields"][name]["global"].append(g)
                docs[k]["fields"][name]["local"].append(loc)
                if int(step) not in docs[k]["steps"]:
                    docs[k]["steps"].append(int(step))
            say(f"  step {int(step):2d} {name:24s} one-card ({g_al},{g_off}) -> "
                + " ".join(f"r{k}=({best[k][0]},{best[k][1]})" for k in range(n))
                + (f"  [{n_votes} votes, {rep[best][0]}]" if n_votes else "  [recorded boundary]"))
    for doc in docs:
        doc["steps"] = sorted(set(doc["steps"]))


# ------------------------------------------------------------------------------------------------ write
def write(docs: list[dict], rank_dirs: list[Path]) -> list[Path]:
    out = []
    for doc, d in zip(docs, rank_dirs):
        out.append(rg.save(doc, d))
        am = Path(d) / "alloc-map.json"
        if am.is_symlink():
            am.unlink()
        rg.write_rank_alloc_map(d)
    return out


def build(native_plan, rank_prefix, ranks: int, grid, cache_dir=None, layouts_file=None, part_file=None,
          steps=(), fields=None, say=_say, pairing: str = "role") -> dict:
    """Write PREFIX-r<k>/rank-gather.json (and each rank's alloc-map.json) for N rank plans. Returns a receipt."""
    t0 = time.monotonic()
    rank_dirs = rg_dirs(rank_prefix, ranks)
    for d in rank_dirs:
        if not (d / "plan.json").is_file():
            raise RankMapError(f"{d}/plan.json missing: not a rank plan package")
    cache_dir = Path(cache_dir) if cache_dir else Path(f"{rank_prefix}-layouts")
    layouts = load_layouts(Path(grid), ranks, cache_dir, layouts_file and Path(layouts_file),
                           part_file and Path(part_file))
    moved: dict = {}
    docs = initial_maps(Path(native_plan), rank_dirs, layouts, say, pairing, moved)
    for d in docs:
        d["pairing"] = pairing
    if steps:
        add_end_steps(Path(native_plan), rank_dirs, docs, [int(s) for s in steps], fields, say)
    paths = write(docs, rank_dirs)
    return {"ranks": ranks, "maps": [str(p) for p in paths], "fields": len(docs[0]["fields"]),
            "steps": docs[0]["steps"], "owned_cells": [d["entities"]["cell"]["owned"] for d in docs],
            "pairing": pairing, "paired_by_role_not_order": moved, "wall_s": round(time.monotonic() - t0, 2)}


def rg_dirs(prefix, n: int) -> list[Path]:
    return [Path(f"{prefix}-r{k}") for k in range(n)]


def ensure(native_plan, rank_prefix, ranks: int, grid, steps=(), say=_say) -> dict | None:
    """The door's call: write the maps when every rank plan is there and none has one. None when nothing was done."""
    dirs = rg_dirs(rank_prefix, ranks)
    if not all((d / "plan.json").is_file() for d in dirs) or any((d / rg.FILE).is_file() for d in dirs):
        return None
    return build(native_plan, rank_prefix, ranks, grid, steps=steps, say=say)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m woof.hex.ad.rank_map", description=__doc__.split("\n\n")[0])
    ap.add_argument("--native-plan", required=True, help="the one-card plan of the same start")
    ap.add_argument("--rank-prefix", required=True, help="PREFIX of the rank plans PREFIX-r<k>")
    ap.add_argument("--ranks", type=int, required=True)
    ap.add_argument("--grid", required=True, help="the mesh grid file the recording ran on")
    ap.add_argument("--cache-dir", default=None, help="where build_assets keeps the layouts (default PREFIX-layouts)")
    ap.add_argument("--layout", default=None, help="the K=3 layouts .npz the recording ran on")
    ap.add_argument("--partition", default=None, help="the graph partition the recording ran on")
    ap.add_argument("--steps", default="", help="end-of-step boundaries to map too, comma list (e.g. 1,2)")
    ap.add_argument("--fields", default="", help="with --steps: only these fields at the end steps, comma list")
    ap.add_argument("--pairing", choices=("role", "order"), default="role",
                    help="when several rank allocations hold a field's start words: role (default) takes the one "
                         "the first step uses as the one-card allocation is used; order takes the first found")
    a = ap.parse_args(argv)
    rec = build(a.native_plan, a.rank_prefix, a.ranks, a.grid, a.cache_dir, a.layout, a.partition,
                [int(s) for s in a.steps.split(",") if s], [f for f in a.fields.split(",") if f] or None,
                pairing=a.pairing)
    print(json.dumps(rec))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
