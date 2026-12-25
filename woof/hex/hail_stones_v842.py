"""HAILCAST's stones one to a thread, and their place in the column remembered: the shared stone model.

THE COST THIS REMOVES (26 April 2024, 1.25 km, 108,724 cells on four cards, 24 Dec 2026): the ordinary launch gives a
column to a thread, which integrates its five stones one after another, each for up to 1,440 steps, and every step looks
for the stone's level from the ground up five times. WOOF-ArWen's launch (woof.core.hail_fast, 3.1.0) already runs one stone
a thread; here a stone also looks first where it was a step ago. Its level is the only one whose pressures hold the stone's,
so the level found is the same.

The words are those of the ordinary launch where that launch compiles this text as it is written. In fast mode it is compiled
in binary32 with contraction, so the two differ by rounding (at most .0007 mm on the 94 oracle columns, where both stand
as near to the Fortran, and .08 mm after 90 minutes of a 1.25 km region); nothing in the forecast reads them.

``GPUWM_HEX_HAILCAST_ONE_STONE=1`` (off by default). It needs a woof that has hail_fast (3.1.0) and its workspace
launch; without them the ordinary launch runs, with one line.
"""
from __future__ import annotations

import os
import re
import threading
from typing import Any

import numpy as np

SWITCH = "GPUWM_HEX_HAILCAST_ONE_STONE"
BLOCK = 32
_MODULES: dict[int, Any] = {}
_LOCK = threading.Lock()

_SEEK = r"""
int held=1;
// The level of the last search, the one above it or the one below; else 1, the search from the ground.
__device__ int seek(float p,const HailArray<float>& pa,int itel) const {
    for(int q=0;q<3;q++) { const int i=held+(q==2?-1:q); if(i>=1&&i<itel&&p<=pa(i)&&p>pa(i+1)) return i; }
    return 1;
}
"""


def asked() -> bool:
    return os.environ.get(SWITCH, "0").strip().lower() in ("1", "on", "true", "yes")


def remembering(source: str) -> str:
    """``source`` with the level search of both stone models (``interp``) begun where the last one ended."""
    if "int seek(float p,const HailArray<float>& pa,int itel)" in source:
        return source                       # the installed engine's text (gpuwm 3.1.0 and later) remembers its level itself
    head = "__device__ void interp(const HailArray<float>& aa"
    if source.count("int seek(float p") == 2 and source.count("for(i=seek(p,pa,itel);") == 2:
        return source                                # gpuwm 3.1.0 begins both searches there itself
    pieces = source.split(head)
    if len(pieces) != 3:
        raise RuntimeError(f"the level search of the stone models moved: {len(pieces) - 1} found, 2 expected")
    done = [pieces[0]]
    for piece in pieces[1:]:
        piece, loops = re.subn(r"for\(i=1; i<=\(itel-1\) && ifout==1; i\+=1\)",
                               "for(i=seek(p,pa,itel); i<=(itel-1) && ifout==1; i+=1)", piece, count=1)
        piece, ends = re.subn(r"ifout = 0;", "ifout = 0; held = i;", piece, count=1)
        if (loops, ends) != (1, 1):
            raise RuntimeError("the level search of the stone models has another form")
        done.append(_SEEK + head + piece)
    return "".join(done)


def _module(cp: Any) -> Any:
    from woof.core.hail_fast import one_stone_source
    from woof.core.kernels import module_options, module_source
    key = int(cp.cuda.Device().id)
    with _LOCK:
        module = _MODULES.get(key)
        if module is None:
            module = cp.RawModule(code=remembering(one_stone_source(module_source("hail"))), options=tuple(module_options("hail")))
            module.compile()
            _MODULES[key] = module
    return module


def taken(generation: str) -> bool:
    """Whether the stones run so: asked for, and the installed woof has the launches and the text this one builds on."""
    if not asked():
        return False
    try:
        if generation != "workspace":
            raise RuntimeError("the installed woof launches its stone model without a workspace")
        from woof.core.hail_fast import one_stone_source
        from woof.core.kernels import module_source
        remembering(one_stone_source(module_source("hail")))
    except (ImportError, RuntimeError) as error:
        print(f"woof hex: HAILCAST: {SWITCH}=1 is not taken ({error}); the ordinary launch runs", flush=True)
        return False
    return True


def launch(cp: Any, stone_model: str, profiles: tuple, ht: Any, dur: Any, outputs: tuple, ncol: int, nz: int,
           workspace_shape: Any, workspace: Any = None) -> Any:
    """The stones of ``ncol`` gathered columns; returns the workspace, one slice a stone, made larger where it was short."""
    from woof.core.hail_fast import STONES
    module = _module(cp)
    threads = 5 * BLOCK * ((ncol + BLOCK - 1) // BLOCK)
    shape = workspace_shape(nz, threads)
    if workspace is None or workspace.size < int(np.prod(shape)):
        workspace = cp.empty(workspace_shape(nz, threads + threads // 2), cp.float32)
    threads = min(threads, shape[2])
    count, columns = cp.zeros(1, cp.int32), cp.empty(ncol, cp.int32)
    embryos, (maximum, mean, sd, runmax) = outputs[:5], outputs[5:]
    every = ((ncol + 127) // 128,), (128,)
    module.get_function("hailcast_active")(*every, (dur, columns, count, np.int32(ncol)))
    module.get_function(STONES[stone_model])((threads // BLOCK,), (BLOCK,), (
        *profiles, ht, dur, *embryos, runmax, columns, count, np.int32(ncol), np.int32(nz), workspace))
    module.get_function("hailcast_statistics")(*every, (*embryos, maximum, mean, sd, runmax, columns, count))
    return workspace
