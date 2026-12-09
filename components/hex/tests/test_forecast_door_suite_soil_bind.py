"""The forecast door sets a suite row's soil width before the mesh bind compares the row's soil count with it.

THE BREAKAGE THIS PREVENTS (woof hex 0.7.1 seal, 3 Dec 2026, 1 km door-built decks on the published pair): the bind
compared a row's soil count against the frozen lane's four before the driver rebound the width for
mynn_ruc_gsl_column (RUC, nine levels), so a nine-level row was refused ('column physics requires 4') and a four-level
row passed the bind and stopped at host preparation ('tslb shape (1, N, 4) is not (1, N, 9)').  CPU tier, stand-ins
for the binding and the driver.
"""

from __future__ import annotations

import types

from woof.hex import forecast_door


def _bind(backend: str) -> list[int]:
    seen: list[int] = []
    proof = types.SimpleNamespace(N_SOIL_LEVELS=4)

    class Adapter:
        @staticmethod
        def soil_levels_for(name: str) -> int:
            return 9

    def rebind(levels: int) -> None:
        proof.N_SOIL_LEVELS = int(levels)

    driver = types.SimpleNamespace(
        proof=proof, _rebind_soil_levels=rebind,
        _suite_adapter=lambda row: Adapter if row.name == "mynn_ruc_gsl_column" else None)

    class Binding:
        class MeshBindingError(Exception):
            pass

        @staticmethod
        def bind_mesh(proof_module, mesh, **options):
            seen.append(proof_module.N_SOIL_LEVELS)
            return {}

    request = types.SimpleNamespace(
        physics_backend=backend, mesh="m", grid="g", static="s", convection="auto", pbl_cadence="auto",
        time_integration_order=2, acoustic_substeps=6, radiation_seconds=1800.0, dt_seconds=6.0,
        max_wind_m_s=None, dynamics_overrides=())
    forecast_door._bind(Binding, driver, request)
    return seen


def test_the_ruc_row_binds_against_nine_soil_levels():
    assert _bind("mynn_ruc_gsl_column") == [9]


def test_the_frozen_row_binds_against_four():
    assert _bind("wsm6_column") == [4]
