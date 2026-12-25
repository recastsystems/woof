"""CPU-only receipt text shared by preparation and smoke execution."""
from __future__ import annotations

#: The packaged HRRR v4 recipe's own ``smoke_off_reason`` (HRRR-Smoke is
#: opt-in); receipts carry it verbatim.  The cost is the 2.9.4 measurement
#: (fold f1a3e8609b, tests/test_hrrr_recipe_audit.py), stated with its version.
DEFAULT_OFF_LINE = ("HRRR-Smoke is off by default (opt in with --smoke); with "
                    "2.9.4 a full-CONUS step on 8 RTX 5090 cards took 3.50 s "
                    "with it against 0.295 s without, and it has not been "
                    "timed since; history is written at the domain's history "
                    "interval, hourly unless set")


def message(reason):
    if reason == DEFAULT_OFF_LINE:
        return reason
    return f"smoke off for this run: {reason}; run with --devices 2 to carry it"


def receipt(cfg):
    reason = getattr(cfg, "smoke_off_reason", "")
    return {"smoke_off": message(reason)} if reason else {}


def config_receipt(text):
    import tomllib
    reason = tomllib.loads(text).get("shared", {}).get("smoke_off_reason", "")
    return {"smoke_off": message(reason)} if reason else {}
