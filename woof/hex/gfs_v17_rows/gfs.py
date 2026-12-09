"""The GFS analysis itself: gfs and gfs-rrfs hand the engine the GFS pgrb2 (ozone) and sfcanl (surface) unchanged.

The path is woof.hex.gfs_v17_start's own, the same as before the shared builder: the start file is byte-identical.
"""
from woof.hex.gfs_v17_builder import Row

ROWS = {
    "gfs": Row(passthrough=True, about="the GFS analysis: pgrb2 O3MR and the GFS surface analysis, unchanged"),
    "gfs-rrfs": Row(passthrough=True, about="the GFS analysis (RRFS deck's decode): pgrb2 O3MR and the GFS sfcanl"),
}
