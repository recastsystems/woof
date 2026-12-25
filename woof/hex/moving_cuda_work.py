"""Independent moving products must not drain one shared legacy CUDA stream."""
from functools import wraps
import os
import threading

#: How every unit of a move that works in binary64 is compiled.
#:
#: The mark says that the unit's words have to be the processor's: the engine's binary32 pass (woof.fp32) then leaves
#: its text in the widths it is written in, and a fast-numerics run leaves its multiply-adds separate.
#:
#: THE BREAKAGE THIS PREVENTS (0.7.15's candidate, a plain moving run, 12 km in a 60 km globe, 177,474 cells, GFS
#: 15 Dec 2026 00Z): a default forecast turns the engine's binary32 pass on for the whole process, and a move is made in
#: that process.  The remap's kernels, written in binary64, were compiled in binary32 without a word: a column's
#: cumulative mass came out rounded to 24 bits, thousands of cloud ice, snow and graupel columns turned back between two
#: heights by up to 4e-7 of their mass where binary64 rounding gives 4e-16, and the run stopped at its first move
#: ("positive cumulative reversal exceeds FP64 arithmetic allowance").  A process started for the move alone does not
#: carry the forecast's switches, so the same move passed there.
#: These units run at a move and never in a step, so a forecast's own steps keep their binary32 kernels and speed.
BINARY64_OPTIONS = ('-DGPUWM_PREPARATION_IDENTITY=1', '--fmad=false')

_GEOMETRY = threading.RLock()


def independent_stream(function):
    @wraps(function)
    def call(*args, **kwargs):
        import cupy as cp
        if (os.environ.get('WOOF_HEX_MOVING_CUDA_STREAMS','1') == '0'
                or cp.cuda.get_current_stream().ptr != 0):
            return function(*args, **kwargs)
        # Nested moving operations inherit this stream, so profiles, integrals
        # and their finish kernel keep their original dependency order.
        with cp.cuda.Stream(non_blocking=True) as stream:
            try:
                return function(*args, **kwargs)
            finally:
                stream.synchronize()
    return call


def shared_geometry(attribute):
    """Publish immutable geometry only after its upload, across product streams."""
    def decorate(function):
        @wraps(function)
        def call(weights):
            import cupy as cp
            with _GEOMETRY:
                before=getattr(weights,attribute,None)
                result=function(weights)
                if result is not before:
                    cp.cuda.get_current_stream().synchronize()
                return result
        return call
    return decorate
