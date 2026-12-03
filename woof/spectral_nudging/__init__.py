"""GPU spectral nudging and prepared regional forecast integration."""
from .config import NudgingConfig, NudgingOptions


def build_nudger(config, bindings, **kwargs):
    """Off reads no fields, imports no CUDA code and allocates no buffers."""
    if not config.enabled:
        return None
    from .gpu import SpectralNudger
    return SpectralNudger(config, bindings, **kwargs)


#: The owners a prepared route binds on a domain state, in the order the
#: history seam checks them.  Each is absent (None) on a state no route bound.
_SEAM_OWNERS = ("_spectral_nudging_owner", "_px_inputs_owner",
                "_surface_fdda_owner")


def refuse_unbound_analyses(model, experiment):
    """Refuse a [nudging] domain that no route bound analysis forcing to.

    Lives here, not in :mod:`woof.core.model`: that module is a clock module
    under an AST audit that bans reflection
    (tests/test_clock.py::test_no_float_elapsed_accumulation_audit), and the
    owners are optional attributes only this package sets.
    """
    nudging = getattr(experiment, "nudging", None)
    if nudging is None:
        return
    for node in model.walk_parent_first():
        if (nudging.for_domain(node.cfg.grid_id) is not None
                and getattr(node.state, "_spectral_nudging_owner", None) is None
                and getattr(node.state, "_surface_fdda_owner", None) is None):
            raise ValueError("NUDGING_ANALYSES_UNBOUND: this domain has no prepared analysis forcing; use the prepared forecast route")


def check_owners_at_seam(state):
    """Each bound owner's own check before a history frame of ``state``."""
    for name in _SEAM_OWNERS:
        owner = getattr(state, name, None)
        if owner is not None:
            owner.check_at_seam()


__all__ = ["NudgingConfig", "NudgingOptions", "build_nudger",
           "check_owners_at_seam", "refuse_unbound_analyses"]
