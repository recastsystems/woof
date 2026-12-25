"""Lazy dispatch. Active temporal interfaces remain unavailable pending gates."""


def shadow_start_refusal(*, mode=None, max_rate=None, grid=None):
    """Before any preparation, the refusal the full-step shadow would raise when the forecast starts, or None.

    The shadow (``--fullstep-local-timestep`` without ``--fullstep-lts-mode active``) is attached when the mesh's
    geometry gives two or more rate classes (:func:`attach_fullstep_lts`), and it then refuses a driver source that
    is not the audited one (:func:`woof.hex.cuda_fullstep_lts_shadow.installed_driver_refusal`).  ``grid``: the
    mesh (grid or init) file when the door has one, so a mesh with one class is not refused; None: a plan of a
    graded mesh that is not built yet."""
    if mode not in (None, 'shadow') or (max_rate is not None and int(max_rate) == 1):
        return None
    if grid is not None:
        from .fullstep_lts_census import read_mesh_edges
        edges = read_mesh_edges(grid)
        if edges is not None:
            import numpy as np
            from .fullstep_lts import geometric_rates
            if np.all(geometric_rates(*edges, 16 if max_rate is None else int(max_rate)) == 1):
                return None
    from .cuda_fullstep_lts_shadow import installed_driver_refusal
    return installed_driver_refusal()


def attach_fullstep_lts(driver, policy, *, sink=None, global_cell_ids=None):
    # This check precedes all diagnostic imports and geometry/device work.
    if not policy.fullstep_local_timestep:
        return None
    from .config_fullstep_lts import validate_fullstep_lts_request
    validate_fullstep_lts_request(policy)
    if policy.fullstep_lts_max_rate == 1:
        return None
    from .fullstep_lts import geometric_rates
    from .cuda_fullstep_lts_shadow import FullStepShadow, observed_mesh
    import numpy as np
    if np.all(geometric_rates(*observed_mesh(driver), policy.fullstep_lts_max_rate) == 1):
        return None
    return FullStepShadow(driver,dt=float(driver.config.config_dt),max_rate=policy.fullstep_lts_max_rate,
                          target=policy.fullstep_lts_target_transport,global_cell_ids=global_cell_ids,sink=sink)
