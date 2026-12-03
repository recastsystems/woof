"""CAM radiation's local frame per depth and stream pair, as the loader compiles it.

``CAM_FRAME_READINGS[(CAM_LEVELS, CAM_LONGWAVE_MODE, CAM_SHORTWAVE_MODE)]`` is
the widest per-thread local frame over every kernel of the image
``woof/core/cam3_launch.py`` compiles for that depth and pair (a mode is 1
on, 2 off: ``(1, 1)`` both streams, ``(1, 2)`` longwave only, ``(2, 1)``
shortwave only), taken over both numerics modes and three compile platforms:
sm_120 at NVRTC 13.4.92 and 12.9.86, sm_89 at NVRTC 13.4.92.  Read
2026-11-29 on test host B from the cubin NVRTC emits for each target through
the production recipe (``kernels.load_module_int_defines``: the CAM_LEVELS,
CAM_LONGWAVE_MODE and CAM_SHORTWAVE_MODE defines and the unit's own options;
EIATTR_FRAME_SIZE in .nv.info, no device launch).  Strict numerics compiles
about twice the fast frame (14,096 B fast against 27,472 B strict at 49
levels, both streams, sm_120 / 13.4.92); the table keeps the wider, as the
frame ceiling does.  A pair absent here is priced at
``cam3_memory.local_frame_bound`` (42,168 B at 49 levels), which is what
every CAM run was priced at before these readings.
"""

_DEPTHS = (30, 32, 34, 35, 39, 40, 44, 45, 49, 50, 54, 55, 59, 60, 64, 65, 70, 74, 79, 80, 90, 100)
_PAIR_11 = (18656, 19632, 20720, 20768, 22880, 23888, 26032, 26016, 28176, 29232, 31344, 31360, 33824,
            34832, 36944, 36928, 40416, 42544, 43392, 45744, 52320, 57936)
_PAIR_12 = (15504, 16496, 17488, 18112, 20112, 20464, 22416, 22816, 24768, 25392, 27568, 28064, 31088,
            32304, 33952, 34000, 37088, 37232, 39856, 40192, 46992, 52288)
_PAIR_21 = (16272, 17264, 18256, 18432, 20368, 21280, 23296, 23296, 25280, 26256, 28224, 28256, 31456,
            32304, 34112, 34432, 37200, 38736, 40208, 41760, 48048, 53264)

CAM_FRAME_READINGS: dict[tuple[int, int, int], int] = {
    (nz, *pair): frame
    for pair, frames in (((1, 1), _PAIR_11), ((1, 2), _PAIR_12), ((2, 1), _PAIR_21))
    for nz, frame in zip(_DEPTHS, frames, strict=True)}
