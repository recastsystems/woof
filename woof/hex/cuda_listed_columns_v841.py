"""Work inside an exchange: the columns a neighbour waits for are computed first, the others while the packet travels.

Two switches, experimental and off by default, for the fast dynamics on several cards of one host:

* ``GPUWM_HEX_FAST_B_OVERLAP=1``: the recovery after every acoustic sub-cycle (edge winds, and w on the interfaces) and
  Round B, nine times a step;
* ``WOOF_HEX_FAST_TR_OVERLAP=1`` in a region: the last pass of each scalar transport stage and Round D, and each
  limiter pass and Round E.

A card stands still for these rounds, because everything after them reads the halo.  Most of the work *before* them does
not have to be done before them.  With a switch on, a kernel runs twice over two lists that together name every column
once:

* **first**: what is sent, what is received, the specified zone, and everything those columns read;
* **rest**: owned columns that no neighbour waits for and that read no word a neighbour sends.

The packet leaves after ``first``; ``rest`` is the round's inside work.  Same arithmetic, same inputs, each column once:
the words are the ones a single launch gives.  ``rest`` writes no received word and reads none, so the unpack of the
round, on its own stream, can land at any time.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Any

import numpy as np

SWITCH = "GPUWM_HEX_FAST_B_OVERLAP"
#: The packs hold none of these kernels while both switches are off by default; a run that sets one compiles them once.
AOT_FIRST_USE_ONLY = "opt-in GPUWM_HEX_FAST_B_OVERLAP / WOOF_HEX_FAST_TR_OVERLAP: kernels over a list, cut from the shipped ones at their first launch"
MODULE_KEY = "hexcore.cuda_listed_columns_v841.v1"
EDGES = "recover_edges_and_u_fast_v841"
INTERFACES = "recover_interfaces_and_w_fast_v841"
STANDARD_FINISH = "transport_standard_finish_hybrid_v841"
LIMITER_SCALE = "fct_vh_low_order_scale_split_hybrid_v841"
LIMITER_FINISH = "fct_finish_hvlimit_split_hybrid_v841"


def switched_on() -> bool:
    return os.environ.get(SWITCH, "0").strip().lower() in ("1", "on", "true", "yes")


# -- which columns ---------------------------------------------------------------------------------------------------

def split_columns(tables: Any, cells_on_edge: Any, edges_on_cell: Any, n_edges_on_cell: Any, *,
                  spec_cells: Any = (), spec_edges: Any = ()) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """``(cells first, cells rest, edges first, edges rest)`` in the numbers of the device arrays, garbage column included."""
    ends = np.asarray(cells_on_edge)
    sides = np.asarray(edges_on_cell)
    count = np.asarray(n_edges_on_cell).astype(np.int64)
    n_cells, n_edges = len(count), len(ends)
    own_c, own_e = int(tables.n_owned_cells), int(tables.n_owned_edges)
    if ends.shape != (n_edges, 2) or sides.shape[0] != n_cells or not (0 <= own_c <= n_cells and 0 <= own_e <= n_edges):
        raise ValueError("the mesh and the halo tables of this rank do not fit; prevents a column computed twice or never")
    cell_first, edge_first = np.zeros(n_cells, bool), np.zeros(n_edges, bool)
    cell_first[own_c:] = True
    edge_first[own_e:] = True
    for peer in tables.peers:
        for index in (peer.cell_send, peer.cell_recv):
            cell_first[np.asarray(index)] = True
        for index in (peer.edge_send, peer.edge_recv):
            edge_first[np.asarray(index)] = True
    cell_first[np.asarray(spec_cells, dtype=np.int64)] = True
    edge_first[np.asarray(spec_edges, dtype=np.int64)] = True
    # An owned cell with a side that is not owned here reads a wind the round brings.
    live = np.arange(sides.shape[1])[None, :] < count[:, None]
    outside = (sides < 0) | (sides >= own_e)
    cell_first |= (live & outside).any(axis=1)
    # An edge with an end that is not owned here reads a density the round brings.
    edge_first |= ((ends < 0) | (ends >= own_c)).any(axis=1)
    # The w of a first cell reads the winds on all its sides.
    needed = sides[cell_first][live[cell_first]]
    edge_first[needed[(needed >= 0) & (needed < n_edges)]] = True
    as_ids = lambda mask: np.flatnonzero(mask).astype(np.int32)
    return as_ids(cell_first), as_ids(~cell_first), as_ids(edge_first), as_ids(~edge_first)


@dataclass(frozen=True)
class ListedColumns:
    cells_first: Any
    cells_rest: Any
    edges_first: Any
    edges_rest: Any


def _own(exchanger: Any) -> Any:
    """The rank's exchanger, also while the sub-cycle's graph is captured and a recorder stands in for it."""
    from .cuda_subcycle_graphs import rank_exchanger
    return rank_exchanger(exchanger)


def admitted(exchanger: Any) -> bool:
    """The transports that run the inside work once, at once, on the caller's stream."""
    from .partition_process_transport_v841 import ProcessHaloTransport
    from .partition_samehost_pipeline_v841 import StepSlotTransport
    from .partition_samehost_transport_v841 import SameHostTransport
    from .partition_samehost_v841 import SameHostHaloExchanger
    exchanger = _own(exchanger)
    return (type(exchanger) is SameHostHaloExchanger
            and type(getattr(exchanger, "link", None)) in (ProcessHaloTransport, SameHostTransport, StepSlotTransport))


def listed_columns(exchanger: Any, mesh: Any, regional: Any | None) -> ListedColumns | None:
    """This rank's lists on its card, made once for a mesh and an exchanger; None where the rounds stay as they are."""
    if not admitted(exchanger):
        return None
    exchanger = _own(exchanger)
    key = (id(exchanger.tables), int(mesh.cells_on_edge.data.ptr), int(mesh.edges_on_cell.data.ptr))
    held = getattr(exchanger, "_listed_columns_v841", None)
    if held is None or held[0] != key:
        import cupy as cp
        masks = None if regional is None else regional.masks
        lists = split_columns(
            exchanger.tables, cp.asnumpy(mesh.cells_on_edge), cp.asnumpy(mesh.edges_on_cell), cp.asnumpy(mesh.n_edges_on_cell),
            spec_cells=() if masks is None else cp.asnumpy(masks.spec_cells)[:int(masks.n_spec_cells)],
            spec_edges=() if masks is None else cp.asnumpy(masks.spec_edges)[:int(masks.n_spec_edges)])
        held = exchanger._listed_columns_v841 = (key, ListedColumns(*(cp.asarray(ids) for ids in lists)))
        if int(getattr(exchanger.tables, "rank", 0)) == 0:
            print(f"work inside the exchanges: {lists[1].size:,} of {lists[0].size + lists[1].size:,} cells and "
                  f"{lists[3].size:,} of {lists[2].size + lists[3].size:,} edges of the first card", flush=True)
    return held[1]


# -- the same kernels over a list ------------------------------------------------------------------------------------

_KERNEL = re.compile(r'extern "C" __global__ (?:__launch_bounds__\([^)]*\) )?void (\w+)\(.*?\n\}\n', re.S)


def _once(text: str, pattern: str, new: str) -> str:
    text, found = re.subn(pattern, new, text)
    if found != 1:
        raise RuntimeError(f"listed kernel: expected one {pattern!r}, found {found}")
    return text


def listed_kernel(text: str) -> str:
    """One kernel's text over a list of columns: only the lines that number the column change."""
    text = _once(text, r"^(extern .*?void \w+)\(", r"\1_listed(")
    text = text.replace(")\n{", ",\n    const int listed, const int * __restrict__ column_list)\n{", 1)
    text = _once(text, r"(if \((?:idx|elem) >= (?:nlev \* )?)(?:ncells|nedges)\b", r"\1listed")
    text = _once(text, r"const int (cell|edge) = (idx|elem) % (?:ncells|nedges);", r"const int \1 = column_list[\2 % listed];")
    return _once(text, r"\b(idx|elem) / (?:ncells|nedges)\b", r"\1 / listed")


def listed_source(source: str, names: tuple[str, ...]) -> str:
    """``source`` with only the kernels ``names`` in it, each over a list; everything that is not a kernel stays."""
    seen = []

    def keep(match: re.Match) -> str:
        if match.group(1) not in names:
            return ""
        seen.append(match.group(1))
        return listed_kernel(match.group(0))

    text = _KERNEL.sub(keep, source)
    if sorted(seen) != sorted(names) or 'extern "C"' in re.sub(r'extern "C" __global__ [^\n]*_listed\(', "", text):
        raise RuntimeError(f"listed kernels: asked for {names}, found {seen}")
    return text


_SOURCES: dict[tuple[str, int], str] = {}
_KERNELS: dict[tuple[int, str, int, str], Any] = {}


def kernel(name: str, cache: Any) -> Any:
    """A recovery kernel over a list, from the source the run's own kernels come from."""
    from . import cuda_dycore_fast_v841 as fast
    wave5 = int(fast._wave5())
    key = (id(cache), "recover", wave5, name)
    found = _KERNELS.get(key)
    if found is None:
        if key[1:3] not in _SOURCES:
            _SOURCES[key[1:3]] = listed_source(fast._FAST_DYCORE_SOURCE_W5 if wave5 else fast._FAST_DYCORE_SOURCE, (EDGES, INTERFACES))
        found = _KERNELS[key] = cache.raw_kernel(name + "_listed", _SOURCES[key[1:3]], module_key=MODULE_KEY + (".recover.w5" if wave5 else ".recover"))
    return found


def transport_kernel(name: str, species: int, cache: Any) -> Any:
    """A cell kernel of the regional scalar transport over a list, for passes of ``species``."""
    from . import cuda_transport_fast_v841 as fast
    unit = "rk12" if name == STANDARD_FINISH else "fct_split"
    key = (id(cache), unit, int(species), name)
    found = _KERNELS.get(key)
    if found is None:
        if key[1:3] not in _SOURCES:
            body = (listed_source(fast._FAST_TRANSPORT_RK12_SOURCE, (STANDARD_FINISH,)) if unit == "rk12"
                    else listed_source(fast._FAST_TRANSPORT_FCT_SPLIT_SOURCE, (LIMITER_SCALE, LIMITER_FINISH)))
            _SOURCES[key[1:3]] = f"#define HEX_PACK_NT {int(species)}\n" + body
        found = _KERNELS[key] = cache.raw_kernel(name + "_listed", _SOURCES[key[1:3]], module_key=f"{MODULE_KEY}.{unit}.nt{int(species)}")
    return found


def launch(found: Any, levels: int, columns: Any, arguments: tuple[Any, ...]) -> None:
    """``found`` over ``columns``, ``levels`` (or level chunks) a column."""
    count = int(columns.size) * int(levels)
    if count:
        found(((count + 255) // 256,), (256,), (*arguments, np.int32(columns.size), columns))
