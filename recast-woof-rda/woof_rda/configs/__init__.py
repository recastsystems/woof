"""Canonical frozen SHA-256 locked configurations for WOOF-RDA."""
from __future__ import annotations

from pathlib import Path

CONFIGS_DIR = Path(__file__).resolve().parent
CONFIG_LOCK_FILE = CONFIGS_DIR / "CONFIG_SHA256SUMS.json"

DEFAULT_CONFIGS = {
    ("4dvar", "rrfs"): CONFIGS_DIR / "4dvar_rrfs_2026-12-07.yaml",
    ("4dvar", "hrrr"): CONFIGS_DIR / "4dvar_hrrr_2026-12-07.yaml",
    ("fast", "hrrr"): CONFIGS_DIR / "fast_2026-12-07.yaml",
    ("fast", "rrfs"): CONFIGS_DIR / "fast_2026-12-07.yaml",
}

# One name for a recipe with a file for each part of the day: name -> engine, background, and (first hour, last hour, file)
# by the UTC hour the window ends in. A range may run over midnight; together they hold every hour once.
RECIPES_BY_HOUR = {
    "measured-spread": ("4dvar", "hrrr", ((6, 13, "4dvar_hrrr_2025-table_morning.yaml"),
                                          (14, 5, "4dvar_hrrr_2025-table_daytime.yaml"))),
}
