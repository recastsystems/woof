"""Where a machine keeps MPAS's RRTMG tables and their decoders: the native-program kit's exports, else the resource cache."""
import json
import os
from pathlib import Path

CACHE = Path.home() / ".cache/gpuwm-hex/physics-resources"
_FILES = CACHE / "rrfs-source/1d6e370e7b43/src/core_atmosphere/physics/physics_wrf/files"
_DECODERS = CACHE / "cargo-target/release"


def longwave():
    """(table, decoder), or None when this machine holds neither."""
    kit = os.environ.get("MPAS_LW_TABLE_ASSET"), os.environ.get("MPAS_LW_TABLE_DECODER")
    return _there(*kit) or _there(_FILES / "RRTMG_LW_DATA", _DECODERS / "rw_mpas_rrtmg_lw_tables")


def shortwave():
    packet = os.environ.get("MPAS_RRTMG_SW_PACKET")
    if packet and Path(packet).is_file():
        row = json.loads(Path(packet).read_text(encoding="utf-8"))["rrtmg_sw"]
        found = _there(row["data"]["path"], row["decoder"]["path"])
        if found:
            return found
    return _there(_FILES / "RRTMG_SW_DATA", _DECODERS / "rw_mpas_rrtmg_sw_tables")


def _there(table, decoder):
    return (Path(table), Path(decoder)) if table and decoder and Path(table).is_file() and Path(decoder).is_file() else None
