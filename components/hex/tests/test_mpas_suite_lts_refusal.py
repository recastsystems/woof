"""Local time stepping on the MPAS suite route: full-step LTS runs (active and shadow); what is not carried is
refused by name instead of ignored (HEX-PHYSICS-PARITY run group 2 #8)."""
from argparse import Namespace
from types import SimpleNamespace

from woof.hex.forecast_door import mpas_suite_lts_refusal
from woof.hex.mpasphys.lts_v842 import admission_refusal, lts_requested, shadow_requested


def _args(**values):
    base = dict(fullstep_local_timestep=False, local_timestep=False, fullstep_lts_mode=None,
                fullstep_lts_max_rate=None, fullstep_lts_buffer_rings=None, samehost_devices=None)
    base.update(values)
    return Namespace(**base)


def test_full_step_lts_is_admitted_on_the_mpas_suite_route() -> None:
    for mode in (None, "shadow", "active"):
        assert mpas_suite_lts_refusal(_args(fullstep_local_timestep=True, fullstep_lts_mode=mode), environ={}) is None
    assert lts_requested(_args(fullstep_local_timestep=True, fullstep_lts_mode="active"))
    assert not lts_requested(_args(fullstep_local_timestep=True))
    assert shadow_requested(_args(fullstep_local_timestep=True))
    assert mpas_suite_lts_refusal(_args(), environ={}) is None


def test_what_is_not_carried_is_refused_by_name() -> None:
    message = mpas_suite_lts_refusal(_args(local_timestep=True), environ={})
    assert message is not None and message.startswith("--local-timestep is the acoustic rate ladder")
    message = mpas_suite_lts_refusal(_args(fullstep_lts_mode="active"), environ={})
    assert message is not None and "LTS-only knobs need --fullstep-local-timestep" in message
    # Active LTS on several cards runs the classes cut into blocks (hex 0.4.6); the shadow stays on one device.
    assert mpas_suite_lts_refusal(_args(fullstep_local_timestep=True, fullstep_lts_mode="active",
                                        samehost_devices="0,1"), environ={}) is None
    assert admission_refusal(_args(fullstep_local_timestep=True, fullstep_lts_mode="active", samehost_devices="0,1"),
                             SimpleNamespace(dimensions=dict(nCells=10, nCellsSolve=10), configs={}),
                             SimpleNamespace(table_key="mpasphys_v842")) is None
    message = mpas_suite_lts_refusal(_args(fullstep_local_timestep=True, samehost_devices="0,1"), environ={})
    assert message is not None and "shadow runs on one device" in message
    # A moving segment carries the controller's own LTS flags; the moving-route admission judges it.
    assert mpas_suite_lts_refusal(_args(fullstep_local_timestep=True, local_timestep=True),
                                  environ={"WOOF_HEX_MOVING_CONTROL": "/x/control.json"}) is None


def test_class_executor_admission_names_each_gap() -> None:
    layout = SimpleNamespace(dimensions=dict(nCells=10, nCellsSolve=10), configs={})
    config = SimpleNamespace(table_key="mpasphys_v842")
    assert admission_refusal(_args(fullstep_local_timestep=True, fullstep_lts_mode="active"), layout, config) is None
    # --restart-from runs on the classes (a checkpoint seals every class and the coordinator's interface).
    assert admission_refusal(_args(restart_from="x.pkl"), layout, config) is None
    for name, value in (("da_analysis", "a.nc"), ("iau_window_seconds", 3600.0), ("balance_series", True),
                        ("chemistry_config", "c.json"), ("lbc_dir", "lbc")):
        refusal = admission_refusal(_args(**{name: value}), layout, config)
        assert refusal is not None, name
    assert "config_sst_update" in admission_refusal(_args(), SimpleNamespace(
        dimensions=dict(nCells=10, nCellsSolve=10), configs=dict(config_sst_update=True)), config)
    assert "limited-area" in admission_refusal(_args(), SimpleNamespace(
        dimensions=dict(nCells=12, nCellsSolve=10), configs={}), config)


def test_correct_mode_class_executor_is_admitted() -> None:
    """F-LTS-F000 (the f000 first call from every class) and F-LTS-RACE (the physics edge projection read past
    its tendency arrays on the classes' outermost halo ring) are fixed, so the refusal that cited them is gone:
    correct mode, the door default, runs the class executor as exact mode does."""
    layout = SimpleNamespace(dimensions=dict(nCells=10, nCellsSolve=10), configs={})
    active = _args(fullstep_local_timestep=True, fullstep_lts_mode="active")
    for mode in ("correct", "exact"):
        assert admission_refusal(active, layout, SimpleNamespace(table_key="mpasphys_v842", mode=mode)) is None


def _page_paragraph(opening: str) -> str:
    from pathlib import Path
    text = (Path(__file__).resolve().parents[1] / "docs" / "fullstep-local-timestep.md").read_text()
    start = text.index(opening)
    end = text.find("\n\n", start)
    return " ".join(text[start:end if end > 0 else None].split())


def _listed(paragraph: str) -> set[str]:
    import re
    body = re.sub(r"\s*\([^)]*\)", "", paragraph.split(": ", 1)[1]).rstrip(".")
    return {re.sub(r"^and ", "", item.strip()) for item in body.split(",")}


def test_the_page_lists_what_the_code_refuses_and_runs() -> None:
    """The MPAS-suite LTS page named several cards, restart, stochastic forcing, limited-area meshes and the forked
    RRFS dycore as refused after the code had stopped refusing them, so a reader did not try runs that work.  The
    page's two lists are held to admission_refusal and the door here."""
    import json
    from woof.hex.stochastic import member_number, member_options

    forcing = json.dumps(member_options(member_number("member-001"), seed=53, source_members=1, ensemble_size=2))
    closed = SimpleNamespace(dimensions=dict(nCells=10, nCellsSolve=10), configs={})
    v842 = SimpleNamespace(table_key="mpasphys_v842")

    def refused(*, layout=closed, config=v842, **values):
        return admission_refusal(_args(fullstep_local_timestep=True, fullstep_lts_mode="active", **values),
                                 layout, config)

    def door(**values):
        return mpas_suite_lts_refusal(_args(**values), environ={})

    # What the page says runs on the classes: each is admitted, and each is named in the "runs" paragraph.
    runs = _page_paragraph("Runs on the classes on this route:")
    admitted = {
        "several cards": refused(samehost_devices="0,1") or door(fullstep_local_timestep=True,
                                                                fullstep_lts_mode="active", samehost_devices="0,1"),
        "stochastic forcing on one card": refused(stochastic=forcing),
        "checkpoints and resumes": refused(checkpoint_hours=6.0) or refused(restart_from="x.pkl"),
        "lateral boundaries are bound": refused(lbc_dir="lbc", layout=SimpleNamespace(
            dimensions=dict(nCells=12, nCellsSolve=10), configs=dict(config_apply_lbcs=True))),
        "forked RRFS dycore": refused(config=SimpleNamespace(table_key="mpasphys_rrfs_44c0849")),
    }
    for phrase, refusal in admitted.items():
        assert refusal is None, (phrase, refusal)
        assert phrase in runs, phrase

    # What the page says is refused: exactly the refusals the code names, item for item.
    named = {
        "`--local-timestep`": door(local_timestep=True),
        "DA cycling": refused(da_analysis="a.nc"),
        "IAU": refused(iau_window_seconds=3600.0) and refused(layout=SimpleNamespace(
            dimensions=dict(nCells=10, nCellsSolve=10), configs=dict(config_IAU_option="on"))),
        "the JEDI background": refused(jedi_background="b.nc"),
        "chemistry": refused(chemistry_config="c.json"),
        "the balance series": refused(balance_series=True),
        "nest triggers": refused(nest_triggers="t.json"),
        "a native-file restart": refused(layout=SimpleNamespace(
            dimensions=dict(nCells=10, nCellsSolve=10), configs=dict(config_do_restart=True))),
        "timed surface updating": refused(layout=SimpleNamespace(
            dimensions=dict(nCells=10, nCellsSolve=10), configs=dict(config_sst_update=True))),
        "a limited-area mesh without its lateral boundaries bound": refused(layout=SimpleNamespace(
            dimensions=dict(nCells=12, nCellsSolve=10), configs={})),
        "stochastic forcing on several cards": refused(stochastic=forcing, samehost_devices="0,1"),
        "the shadow mode on several cards": door(fullstep_local_timestep=True, samehost_devices="0,1"),
    }
    for phrase, refusal in named.items():
        assert refusal, phrase
    assert _listed(_page_paragraph("Refused by name on this route")) == set(named)
