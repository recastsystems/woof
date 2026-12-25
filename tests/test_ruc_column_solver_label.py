"""RUC's restart identity says where its columns run, and old headers resume.

Breakage: every RUC checkpoint and identity record said
``"column_solver": "host-fp32"`` and the published restrictions said each
column went through a host FP32 loop ("This is the scheme's scaling
blocker"), while the default route is the fused card kernel of
``woof.core.ruc_fused``.  CPU only.
"""
from woof.core.ruc_runtime import (RUC_COLUMN_SOLVER, RUC_COLUMN_SOLVER_EARLIER,
                                    RUC_RUNTIME_RESTRICTIONS, RucRuntimeParameters)
from woof.io.restart import _json_sha256, _with_current_column_solver


def _setup(declared):
    payload = {"class": "woof.core.ruc_runtime.RucRuntimeParameters",
               "declared_identity": declared}
    payload["sha256"] = _json_sha256(payload)
    return {"schema_version": 2, "land_surface": {"scheme_id": 3, "parameters": payload},
            "cumulus": {"scheme_id": 0}}


def test_the_identity_names_the_card_solver_and_no_host_loop_limit():
    identity = RucRuntimeParameters().restart_identity()
    assert identity["column_solver"] == RUC_COLUMN_SOLVER == "device-fp32"
    names = [name for name, _what, _why in RUC_RUNTIME_RESTRICTIONS]
    assert "the_column_loop_runs_on_the_host" not in names
    assert not any("host FP32" in what for _name, what, _why in RUC_RUNTIME_RESTRICTIONS)


def test_a_checkpoint_with_the_earlier_label_resumes_and_tables_still_bind():
    live_identity = RucRuntimeParameters().restart_identity()
    live = _setup(live_identity)
    for earlier in RUC_COLUMN_SOLVER_EARLIER:
        stored = _setup({**live_identity, "column_solver": earlier})
        assert stored != live
        assert _with_current_column_solver(stored) == live
        # Only the one word is read across: a table byte that moved still differs.
        moved = _setup({**live_identity, "column_solver": earlier, "xice_threshold": 0.25})
        assert _with_current_column_solver(moved) != live
    # A header with no RUC parameters is returned as it is.
    other = {"land_surface": {"scheme_id": 2, "parameters": {"class": "x", "sha256": "y"}}}
    assert _with_current_column_solver(other) is other
