"""Configuration resolution, validation, and SHA-256 lock verification for WOOF-RDA."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import yaml

from .configs import CONFIGS_DIR, CONFIG_LOCK_FILE, DEFAULT_CONFIGS, RECIPES_BY_HOUR
from .errors import MissingDataError, RefusedInputError


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def load_config_lock_table(lock_path: Path = CONFIG_LOCK_FILE) -> Dict[str, str]:
    """Load canonical YAML config SHA-256 lock table."""
    if not lock_path.is_file():
        raise MissingDataError(f"Missing config SHA-256 lock file: {lock_path}")
    doc = json.loads(lock_path.read_text(encoding="utf-8"))
    if not isinstance(doc, dict) or not isinstance(doc.get("configs"), dict):
        raise RefusedInputError(f"Malformed config lock file: {lock_path}")
    return {str(k): str(v) for k, v in doc["configs"].items()}


def verify_config_sha256(
    config_path: Path,
    *,
    expected_sha256: Optional[str] = None,
    lock_path: Path = CONFIG_LOCK_FILE,
    strict_builtin: bool = True,
) -> str:
    """Verify SHA-256 of config_path against explicit hash or builtin lock table.

    Raises RefusedInputError (rc=3) on any hash mismatch.
    """
    if not config_path.is_file():
        raise MissingDataError(f"Config file not found: {config_path}")
    actual = sha256_file(config_path)
    if expected_sha256 is not None:
        if actual.lower() != expected_sha256.lower():
            raise RefusedInputError(
                f"CONFIG SHA-256 MISMATCH for {config_path.name}: got {actual}, expected {expected_sha256}"
            )
        return actual

    # Check if this path is one of the canonical builtin configs
    try:
        rel = config_path.resolve().relative_to(CONFIGS_DIR.resolve())
        is_builtin = len(rel.parts) == 1 and rel.suffix in (".yaml", ".yml")
    except ValueError:
        is_builtin = False

    if is_builtin and strict_builtin:
        locks = load_config_lock_table(lock_path)
        exp = locks.get(config_path.name)
        if exp is None:
            raise RefusedInputError(f"UNREGISTERED BUILTIN CONFIG: {config_path.name} missing from {lock_path.name}")
        if actual.lower() != exp.lower():
            raise RefusedInputError(
                f"FROZEN CONFIG SHA-256 MISMATCH for {config_path.name}: got {actual}, locked {exp}"
            )
    return actual


def resolve_config_path(
    engine: str,
    background: str = "rrfs",
    config_arg: Optional[str | Path] = None,
    start: Optional[datetime] = None,
) -> Path:
    """Resolve explicit path, builtin config filename, the name of a recipe with a file for each part of the day
    (``start``, the time the window ends, picks it), or default config for (engine, background)."""
    eng = engine.strip().lower()
    src = background.strip().lower()
    if eng not in ("4dvar", "fast"):
        raise RefusedInputError(f"INVALID ENGINE '{engine}': expected '4dvar' or 'fast'")
    if src not in ("rrfs", "hrrr"):
        raise RefusedInputError(f"INVALID BACKGROUND '{background}': expected 'rrfs' or 'hrrr'")

    if config_arg is not None:
        p = Path(config_arg)
        if p.is_file():
            return p.resolve()
        builtin = CONFIGS_DIR / str(config_arg)
        if builtin.is_file():
            return builtin.resolve()
        if str(config_arg) in RECIPES_BY_HOUR:
            need_eng, need_src, parts = RECIPES_BY_HOUR[str(config_arg)]
            if (eng, src) != (need_eng, need_src):
                raise RefusedInputError(f"--config {config_arg} is a recipe for --engine {need_eng} --background {need_src}, "
                                        f"not for --engine {eng} --background {src}")
            if start is None:
                raise RefusedInputError(f"--config {config_arg} has a file for each part of the day: --start says which")
            hour = (start.astimezone(timezone.utc) if start.tzinfo else start).hour
            name = next(f for a, b, f in parts if (a <= hour <= b if a <= b else hour >= a or hour <= b))
            print(f"[woof-rda] --config {config_arg}: {name} for a window that ends at {hour:02d} UTC", flush=True)
            return (CONFIGS_DIR / name).resolve()
        raise MissingDataError(f"Config not found: {config_arg}")

    p = DEFAULT_CONFIGS[(eng, src)]
    if not p.is_file():
        raise MissingDataError(f"Default config missing: {p}")
    return p.resolve()


def validate_fourdvar_config(cfg: Dict[str, Any]) -> None:
    """Validate a 4dvar engine recipe (raises RefusedInputError on violation)."""
    if not isinstance(cfg, dict):
        raise RefusedInputError("Config must be a YAML mapping")
    if cfg.get("schema") != "woof-rda-4dvar-config/1":
        raise RefusedInputError(
            f"INVALID 4DVAR RECIPE SCHEMA: got {cfg.get('schema')!r}, expected 'woof-rda-4dvar-config/1'"
        )
    if cfg.get("engine") != "4dvar":
        raise RefusedInputError(f"Config engine mismatch: got {cfg.get('engine')!r}, expected '4dvar'")
    init_src = str(cfg.get("background", "")).lower()
    if init_src not in ("rrfs", "hrrr"):
        raise RefusedInputError(f"INVALID background in config: {init_src!r}")

    obs = cfg.get("observations") or {}
    if bool(obs.get("include_mrms", False)):
        raise RefusedInputError("POLICY REFUSAL: include_mrms must be false in WOOF-RDA analysis configs")
    if bool(obs.get("include_raob", False)) or bool(obs.get("include_acars", False)):
        raise RefusedInputError("POLICY REFUSAL: include_raob and include_acars must be false in frozen 4dvar recipes")

    mdl = cfg.get("model") or {}
    if bool(mdl.get("post_hoc_hydrometeor_painting", False)):
        raise RefusedInputError("POLICY REFUSAL: post_hoc_hydrometeor_painting must be false")
    if float(mdl.get("dt_s", 0.0)) <= 0.0:
        raise RefusedInputError("model.dt_s must be > 0")
    if int(mdl.get("n_acoustic_sub_steps", 0)) < 1:
        raise RefusedInputError("model.n_acoustic_sub_steps must be >= 1")
    if str(mdl.get("precision", "")).lower() != "f32" or str(mdl.get("grad_precision", "")).lower() != "f32":
        raise RefusedInputError("model.precision and model.grad_precision must be 'f32' for sm_120/sm_103 safety")

    if cfg.get("inner_window_omitted_physics") != []:
        raise RefusedInputError(
            f"the 4dvar engine requires inner_window_omitted_physics == [], got {cfg.get('inner_window_omitted_physics')!r}"
        )

    from woof_rda.engines.fourdvar.true_spread import true_spread_settings

    for stage_key in ("stage1_synoptic", "stage2_storm"):
        st = cfg.get(stage_key)
        if not isinstance(st, dict):
            raise RefusedInputError(f"Missing required section: {stage_key}")
        bs = st.get("block_scale_rel")
        if not isinstance(bs, list) or len(bs) != 13:
            raise RefusedInputError(f"{stage_key}.block_scale_rel must have 13 entries")
        if not isinstance(st.get("weights"), dict) or not isinstance(st.get("ctrl_sigma"), dict):
            raise RefusedInputError(f"{stage_key} must contain weights and ctrl_sigma mappings")
        try:
            true_spread_settings(st)
        except ValueError as exc:
            raise RefusedInputError(f"{stage_key}: {exc}") from exc

    from woof_rda.engines.fourdvar.station_networks import station_network_settings
    from woof_rda.engines.fourdvar.storm_rules import storm_rules

    try:
        station_network_settings(cfg.get("observations") or {})
        storm_rules(cfg.get("observations") or {})
    except ValueError as exc:
        raise RefusedInputError(str(exc)) from exc


def validate_fast_config(cfg: Dict[str, Any]) -> None:
    """Validate a fast engine recipe."""
    if not isinstance(cfg, dict):
        raise RefusedInputError("Config must be a YAML mapping")
    if cfg.get("schema") != "woof-rda-fast-config/1":
        raise RefusedInputError(
            f"INVALID FAST RECIPE SCHEMA: got {cfg.get('schema')!r}, expected 'woof-rda-fast-config/1'"
        )
    obs = cfg.get("observations") or {}
    if bool(obs.get("mrms_used_in_da", False)):
        raise RefusedInputError("POLICY REFUSAL: mrms_used_in_da must be false")
    eng = cfg.get("engine") or {}
    if int(eng.get("radiation_seconds", 0)) != 180:
        raise RefusedInputError(f"the fast engine requires radiation_seconds == 180, got {eng.get('radiation_seconds')!r}")
    slv = cfg.get("solver") or {}
    for blk in ("stage_a", "stage_b", "polish_2a", "polish_2c_asos", "polish_2b"):
        if blk not in slv:
            raise RefusedInputError(f"Missing required solver.{blk} block in the fast engine recipe")


def load_and_validate_config(
    engine: str,
    background: str = "rrfs",
    config_arg: Optional[str | Path] = None,
    *,
    expected_sha256: Optional[str] = None,
    verify_lock: bool = True,
) -> Tuple[Dict[str, Any], Path, str]:
    """Resolve, SHA-256 verify, load, and schema-validate a WOOF-RDA config."""
    path = resolve_config_path(engine, background=background, config_arg=config_arg)
    digest = verify_config_sha256(path, expected_sha256=expected_sha256, strict_builtin=verify_lock)
    try:
        cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise RefusedInputError(f"Failed to parse YAML config {path}: {exc}") from exc

    eng = engine.strip().lower()
    src = background.strip().lower()
    if eng == "4dvar":
        validate_fourdvar_config(cfg)
        cfg_src = str(cfg.get("background", "")).strip().lower()
        if cfg_src != src:
            raise RefusedInputError(
                f"BACKGROUND MISMATCH: --background {src} does not match config background={cfg_src!r} in {path.name}"
            )
    else:
        validate_fast_config(cfg)
    return cfg, path, digest
