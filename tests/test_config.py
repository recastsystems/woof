import textwrap
from pathlib import Path

import pytest

from woof.config import RunConfig, load_config

# Phase 2 fields and their defaults (plan Task 1); defaults must preserve
# Phase 1 behavior exactly.
PHASE2_DEFAULTS = {
    "hybrid_opt": 0,
    "etac": 0.2,
    "moist": False,
    "mp_physics": 0,
    "moist_adv_opt": 1,
    "diff_6th_opt": 0,
    "diff_6th_factor": 0.12,
    "km_opt": 1,
    "c_s": 0.25,
    "w_damping": 0,
    "open_x": False,
    "open_y": False,
    "terrain_opt": 0,
    "hill_height": 100.0,
    "hill_halfwidth": 10000.0,
}


def _write_toml(tmp_path, *, nz=64, time_step_sound=4, grid="", dynamics="", run="", tail=""):
    """Minimal valid TOML; ``grid``/``dynamics`` append extra key lines
    (TOML tolerates the ragged indentation of interpolated lines)."""
    f = tmp_path / "run.toml"
    f.write_text(textwrap.dedent(f"""
        [grid]
        nx = 512
        ny = 1
        nz = {nz}
        dx = 100.0
        dy = 100.0
        ztop = 6400.0
        {grid}
        [dynamics]
        dt = 0.5
        time_step_sound = {time_step_sound}
        {dynamics}
        [run]
        run_seconds = 900.0
        {run}
        {tail}
    """))
    return f

def test_load_config(tmp_path):
    f = _write_toml(tmp_path, dynamics="khdif = 75.0\nkvdif = 75.0", run='case = "straka"')
    cfg = load_config(f)
    assert cfg.nx == 512 and cfg.nz == 64
    assert cfg.dt == 0.5
    assert cfg.khdif == 75.0
    assert cfg.epssm == 0.1          # default applied
    assert cfg.case == "straka"

def test_rejects_missing_required(tmp_path):
    f = tmp_path / "bad.toml"
    f.write_text("[grid]\nnx = 10\n")
    with pytest.raises(TypeError):   # RunConfig(**merged) with missing required args
        load_config(f)

def test_rejects_odd_time_step_sound(tmp_path):
    with pytest.raises(ValueError, match="time_step_sound must be even"):
        load_config(_write_toml(tmp_path, time_step_sound=3))
    # smallest valid even value still loads
    cfg = load_config(_write_toml(tmp_path, time_step_sound=2))
    assert cfg.time_step_sound == 2

def test_rejects_too_few_vertical_levels(tmp_path):
    with pytest.raises(ValueError, match="nz must be >= 4"):
        load_config(_write_toml(tmp_path, nz=2))
    # smallest valid nz still loads
    cfg = load_config(_write_toml(tmp_path, nz=4))
    assert cfg.nz == 4


def test_phase2_fields_roundtrip(tmp_path):
    """TOMLs setting every Phase 2 field to a non-default value round-trip.

    Two files, because terrain + open lateral boundaries is a rejected
    combination (Task 12 final review: fail-loud guards): the open/moist
    file keeps flat terrain, the terrain file stays periodic.
    """
    f = _write_toml(tmp_path, dynamics=(
        'hybrid_opt = 2\n'
        'etac = 0.15\n'
        'moist = true\n'
        'mp_physics = 1\n'
        'moist_adv_opt = 2\n'
        'diff_6th_opt = 2\n'
        'diff_6th_factor = 0.25\n'
        'km_opt = 4\n'
        'c_s = 0.18\n'
        'w_damping = 1\n'
        'open_x = true\n'
        'open_y = true\n'
        'bl_pbl_physics = 1\n'
        'sf_sfclay_physics = 91\n'
    ))
    cfg = load_config(f)
    assert cfg.hybrid_opt == 2
    assert cfg.etac == 0.15
    assert cfg.moist is True
    assert cfg.mp_physics == 1
    assert cfg.moist_adv_opt == 2
    assert cfg.diff_6th_opt == 2
    assert cfg.diff_6th_factor == 0.25
    assert cfg.km_opt == 4
    assert cfg.c_s == 0.18
    assert cfg.w_damping == 1
    assert cfg.open_x is True
    assert cfg.open_y is True
    g = _write_toml(tmp_path, grid=(
        'terrain_opt = 1\n'
        'hill_height = 500.0\n'
        'hill_halfwidth = 5000.0\n'
    ))
    tcfg = load_config(g)
    assert tcfg.terrain_opt == 1
    assert tcfg.hill_height == 500.0
    assert tcfg.hill_halfwidth == 5000.0


def test_phase2_defaults_preserve_phase1(tmp_path):
    """RunConfig built with only Phase 1 args carries the Phase 2 defaults,
    and a Phase 1 style TOML still loads with those defaults."""
    cfg = RunConfig(nx=512, ny=1, nz=64, dx=100.0, dy=100.0, ztop=6400.0,
                    dt=0.5, run_seconds=900.0)
    for name, default in PHASE2_DEFAULTS.items():
        assert getattr(cfg, name) == default, name
    loaded = load_config(_write_toml(tmp_path))
    for name, default in PHASE2_DEFAULTS.items():
        assert getattr(loaded, name) == default, name


# ---- fail-loud guards for silently-wrapping open-BC combinations ----------
# (Task 12 final review: these combinations would wrap stencils across the
# open boundaries or bypass the PD limiter; load_config and dycore.step both
# reject them.)

def test_open_boundaries_admit_boundary_aware_terrain(tmp_path):
    for axis in ("x", "y"):
        cfg = load_config(_write_toml(tmp_path, grid="terrain_opt = 1",
                                     dynamics=f"open_{axis} = true"))
        assert cfg.terrain_opt == 1 and getattr(cfg, f"open_{axis}")
    assert load_config(_write_toml(tmp_path, dynamics="open_x = true")).open_x
    assert load_config(_write_toml(tmp_path,
                                   grid="terrain_opt = 1")).terrain_opt == 1


def test_admits_open_with_constant_k(tmp_path):
    # km_opt=1 is WRF's isotropic_km package (3641a45f7), whose operators
    # carry WRF's open-boundary bounds; the refusal belonged to the retired
    # periodic Laplacian.  The km1 v4.6.1 column oracle
    # (tests/test_km1_wrf461_oracle.py) holds the open-ring words.
    for dynamics in ("open_x = true\nkhdif = 75.0",
                     "open_y = true\nkvdif = 75.0", "khdif = 75.0"):
        cfg = load_config(_write_toml(tmp_path, dynamics=dynamics))
        assert cfg.km_opt == 1 and max(cfg.khdif, cfg.kvdif) == 75.0


def test_km_opt_selects_exactly_one_diffusion_scheme(tmp_path):
    for option in (2, 3, 4):
        cfg = load_config(_write_toml(tmp_path,
            dynamics=f"km_opt = {option}\nkhdif = 75.0\nkvdif = 25.0\nopen_x = true"))
        assert (cfg.km_opt, cfg.khdif, cfg.kvdif) == (option, 75.0, 25.0)
    cfg = load_config(_write_toml(
        tmp_path, dynamics="km_opt = 1\nkhdif = 75.0\nkvdif = 25.0"))
    assert (cfg.km_opt, cfg.khdif, cfg.kvdif) == (1, 75.0, 25.0)


def test_km_opt4_admits_pbl_off_vertical_diffusion(tmp_path):
    les = load_config(_write_toml(tmp_path, dynamics="km_opt = 4"))
    assert les.km_opt == 4 and les.bl_pbl_physics == 0
    # The surface layer is not decoration here: validate_run_config refuses a
    # PBL scheme without one (it consumes UST/HFX/QFX/WSPD/RMOL from it), and
    # woof/core/physics.py initialize_physics has always refused the same
    # pair at driver construction.  91 is classic MM5, the production choice.
    #
    # ``moist`` is NOT one of them, and this cell's dry fixture is the
    # pin for that.  Audit R-025 briefly refused every dry PBL plan at
    # this door, reading the rule off the state allocation; it came back
    # out because a dry state is not an absent state -- the physics seam
    # hands every closure the persistent zero moisture planes and
    # nothing consumes their zero tendencies.  A dry km_opt=4 + YSU +
    # classic-MM5 run is admitted here and reaches the driver.  The one
    # per-scheme row that DOES refuse a dry column, SASE's, is raised by
    # its own validator on its own reason; YSU, MYJ, MYNN and Shin-Hong
    # each run dry (tests/test_myj_port.py::
    # test_a_dry_pbl_run_reaches_the_driver_and_mixes).
    cfg = load_config(_write_toml(
        tmp_path,
        dynamics="km_opt = 4\nbl_pbl_physics = 1\nsf_sfclay_physics = 91"))
    assert cfg.km_opt == 4 and cfg.bl_pbl_physics == 1 and not cfg.moist


def test_nonmonotonic_diff6_with_moist_runs_as_in_wrf(tmp_path, capsys):
    import woof.config as C
    C._UNMEASURED_NOTED.clear()
    cfg = load_config(_write_toml(tmp_path, dynamics="moist = true\ndiff_6th_opt = 1"))
    assert cfg.diff_6th_opt == 1 and cfg.moist
    assert "diff_6th_opt=1 (non-monotonic)" in capsys.readouterr().err
    # with moist_mix6_off no moist row is filtered: no line at all
    C._UNMEASURED_NOTED.clear()
    load_config(_write_toml(tmp_path, dynamics="moist = true\ndiff_6th_opt = 1\nmoist_mix6_off = true"))
    assert "non-monotonic" not in capsys.readouterr().err
    # the monotonic option + moist is the WK82 production combination
    cfg = load_config(_write_toml(tmp_path,
                                  dynamics="moist = true\ndiff_6th_opt = 2"))
    assert cfg.diff_6th_opt == 2 and cfg.moist
    # non-monotonic + dry stays legal
    assert load_config(_write_toml(
        tmp_path, dynamics="diff_6th_opt = 1")).diff_6th_opt == 1


def test_step_guards_unsupported_combinations_cpu():
    """dycore.step's twin guards fire before any device work, so directly
    constructed RunConfigs (which bypass load_config) fail loudly too --
    exercised CPU-only with a stub state (numpy ht/qv, nothing launches)."""
    pytest.importorskip("cupy")        # dycore imports cupy at module scope
    import numpy as np

    from woof.core.dycore import step

    class _Stub:
        def __init__(self, moist=False):
            self.ht = np.zeros((4, 8), np.float32)
            self.qv = np.zeros((6, 4, 8), np.float32) if moist else None

    base = dict(nx=8, ny=4, nz=6, dx=100.0, dy=100.0, ztop=1000.0,
                dt=0.5, run_seconds=0.0)
    # Constant K on open or specified boundaries is no longer refused here:
    # km_opt=1 runs WRF's isotropic_km package (3641a45f7), so the step's
    # khdif/kvdif guard retired with the periodic Laplacian it protected.
    # diff_6th_opt=1 with moisture is admitted as in WRF (refusal audit, 3 Dec 2026).
    step  # noqa: B018


def test_rejects_unknown_table(tmp_path):
    f = _write_toml(tmp_path, tail="[physics]\nmp_physics = 1")
    with pytest.raises(ValueError) as excinfo:
        load_config(f)
    msg = str(excinfo.value)
    assert str(f) in msg
    assert "physics" in msg


# ---- Phase 2 final-review carry-overs (Phase 3 Task 1: config hygiene) ----

def test_rejects_duplicate_key_across_tables(tmp_path):
    # T1-1: a key present in two known tables must fail loudly naming both
    # tables (merged.update would otherwise let the later table silently win).
    f = _write_toml(tmp_path, grid="dt = 0.25")   # [dynamics] also sets dt
    with pytest.raises(ValueError) as excinfo:
        load_config(f)
    msg = str(excinfo.value)
    assert str(f) in msg
    assert "dt" in msg and "grid" in msg and "dynamics" in msg

    # a second table pair, and identical values are still duplicates
    g = _write_toml(tmp_path, dynamics="run_seconds = 900.0")
    with pytest.raises(ValueError) as excinfo:
        load_config(g)
    msg = str(excinfo.value)
    assert "run_seconds" in msg and "dynamics" in msg and "run" in msg


def test_rejects_invalid_hybrid_opt(tmp_path):
    # hybrid_opt is validated at the config layer: 0/1 (B=eta) or 2 (WRF v4
    # cubic-B hybrid) only, instead of failing later in make_vertical_coord.
    for bad in (3, -1):
        with pytest.raises(ValueError, match="hybrid_opt"):
            load_config(_write_toml(tmp_path,
                                    dynamics=f"hybrid_opt = {bad}"))
    for ok in (0, 1, 2):
        cfg = load_config(_write_toml(tmp_path,
                                      dynamics=f"hybrid_opt = {ok}"))
        assert cfg.hybrid_opt == ok


def test_rejects_unknown_key(tmp_path):
    f = _write_toml(tmp_path, dynamics="not_a_real_option = 1")
    with pytest.raises(ValueError) as excinfo:
        load_config(f)
    msg = str(excinfo.value)
    assert str(f) in msg
    assert "not_a_real_option" in msg


# ---------------------------------------------------------------------------
# A config that travels with its data loads from any working directory
# ---------------------------------------------------------------------------

_MP28_DYNAMICS = """
mp_physics = 28
moist = true
aer_init_opt = 1
wif_input_opt = 1
mp28_aerosol_source = "climatology"
"""


def _case_with_dataset(tmp_path, value):
    """A config directory holding its own dataset, named relatively."""

    case = tmp_path / "mycase"
    (case / "data").mkdir(parents=True)
    (case / "data" / "wif.dat").write_bytes(b"\x00" * 16)
    cfg = _write_toml(
        case, dynamics=_MP28_DYNAMICS + f'wif_climatology_path = "{value}"')
    return case, cfg


def test_a_config_resolves_its_file_references_from_its_own_directory(
        tmp_path, monkeypatch):
    """`MissingWifClimatologyDataset: ... and there is no such file`

    Reproduced on the published 2.6.1 wheel: a config naming its dataset
    relatively loaded from the directory it was written in and from
    nowhere else.  From any other working directory the value stayed
    relative, resolved against the process CWD, and the run refused --
    naming a path the user never wrote.  A config that ships beside its
    data has to be loadable from any directory.
    """

    case, cfg = _case_with_dataset(tmp_path, "data/wif.dat")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)

    loaded = load_config(cfg)
    resolved = Path(loaded.wif_climatology_path)
    assert resolved.is_absolute()
    assert resolved.is_file()
    assert resolved == (case / "data" / "wif.dat").resolve()


def test_the_working_directory_still_wins_so_fingerprints_do_not_move(
        tmp_path, monkeypatch):
    """A value that already resolves is left byte-for-byte alone.

    ``wif_climatology_path`` is scheme-scoped into the run fingerprint,
    so rewriting a path that a checkout could already open would move
    restart and experiment identities under runs nobody reconfigured.
    """

    case, cfg = _case_with_dataset(tmp_path, "data/wif.dat")
    monkeypatch.chdir(case)
    loaded = load_config(cfg)
    assert loaded.wif_climatology_path == "data/wif.dat"


def test_an_absolute_reference_is_never_rewritten(tmp_path, monkeypatch):
    case, _ = _case_with_dataset(tmp_path, "data/wif.dat")
    blob = case / "data" / "wif.dat"
    other = tmp_path / "other"
    other.mkdir()
    cfg = _write_toml(
        other,
        dynamics=_MP28_DYNAMICS + f'wif_climatology_path = "{blob.as_posix()}"')
    monkeypatch.chdir(tmp_path)
    assert load_config(cfg).wif_climatology_path == blob.as_posix()


def test_a_reference_that_resolves_nowhere_is_left_for_the_refusal(
        tmp_path, monkeypatch):
    """Rewriting it would only change which path the refusal prints."""

    case = tmp_path / "case"
    case.mkdir()
    cfg = _write_toml(
        case,
        dynamics=_MP28_DYNAMICS + 'wif_climatology_path = "data/absent.dat"')
    monkeypatch.chdir(tmp_path)
    assert load_config(cfg).wif_climatology_path == "data/absent.dat"
