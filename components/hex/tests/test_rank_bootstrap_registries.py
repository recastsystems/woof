"""A rank process (one process per card) starts with the forecast process's run-time registrations.

THE BREAKAGE (woof.hex.run_time_registry): the physics resolver registers an engine cumulus scheme, an engine species
row, a synthesized profile and its backend row when a run selects them.  A rank process started empty and ran the
door's mesh bind first, so every multi-card run of such a selection (``--physics
config_convection_scheme=cu_kain_fritsch`` or ``cu_tiedtke`` on any suite; the ``tempo_edmf`` suite's GFS SAS) stopped
in ranks 1..N-1 with ``convection request 'kain-fritsch' is not one of ['auto', 'off', 'gf', 'ntiedtke']``.

These checks run :func:`samehost_rank_group_v841.bootstrap` in a freshly spawned interpreter, as a rank process
does, against a stand-in mesh binding whose bind is the real convection admission the binding performs
(``convection_admission.convection_decision``) and nothing else; the run itself is proven on cards.
"""
from __future__ import annotations

import json
import subprocess
import sys
import textwrap

import pytest

BINDING = textwrap.dedent('''
    from woof.hex import convection_admission

    class MeshBindingError(RuntimeError):
        pass

    def bind_mesh(proof, mesh, *, grid, static, forecast=None, convection="auto", pbl_cadence="auto", **options):
        # The binding's own cumulus admission (drivers/mpas_mesh_binding.py, bind_mesh), on a 60 km mesh.
        decision = convection_admission.convection_decision(nominal_dx_m=60000.0, requested=convection)
        return {"rebound": False, "convection_admission": decision}
''')

# The forecast process: register what the resolver registers for the selection, build the rank spec, then start one
# rank process the way the rank group does (a fresh interpreter: spawn) and bootstrap it from the spec.
PARENT = textwrap.dedent('''
    import json, multiprocessing, sys
    from types import SimpleNamespace

    def names():
        try:
            from woof.hex import run_time_registry
        except ImportError:   # a hexcore without the replay: the cumulus registry alone
            from woof.hex import convection_admission
            return {"convection": list(convection_admission._CONSTRUCTOR_NAMES)}
        return run_time_registry.names(run_time_registry.snapshot())

    def child(data, buffers, queue):
        try:
            import pickle
            from woof.hex.drivers import samehost_rank_group_v841 as group
            spec = pickle.loads(data, buffers=buffers)     # as the rank link delivers it
            driver, record = group.bootstrap(spec)
            queue.put({"ok": True, "registered": names(),
                       "replayed": record.get("registrations_replayed")})
        except BaseException as error:
            queue.put({"ok": False, "error": f"{type(error).__name__}: {error}"})

    if __name__ == "__main__":
        repo, convection, how = sys.argv[1], sys.argv[2], sys.argv[3]
        from woof.hex import convection_admission
        if how == "resolver":
            from woof.hex.physics_suites import PhysicsSelectionRefusal, resolve_physics
            try:
                physics = resolve_physics(None, {"config_convection_scheme": "cu_" + convection.replace("-", "_")},
                                          mesh="x1.163842", nominal_dx_m=60000.0)
            except PhysicsSelectionRefusal as error:
                # The resolver refuses before any rank exists (no engine seam in this process): say so to the test.
                print("RESULT " + json.dumps({"ok": False, "error": f"PhysicsSelectionRefusal: {error}"}))
                sys.exit(0)
            convection = physics.convection
        else:
            convection_admission.register_engine_scheme(
                "cu_" + convection.replace("-", "_"), constructor_name=convection, cu_physics=1, label=convection)
        from woof.hex.drivers import samehost_rank_group_v841 as group
        request = SimpleNamespace(
            mesh="x1.163842", grid="grid.nc", static="static.nc", convection=convection, pbl_cadence="auto",
            time_integration_order=2, acoustic_substeps=4, radiation_seconds=1800.0, dt_seconds=300.0,
            max_wind_m_s=None, dynamics_overrides=(),
            # The door's request always names its column-physics row (ForecastRequest.physics_backend); the bind
            # reads it to set the soil width before the mesh bind (forecast_door._bind).
            physics_backend=physics.backend_row if how == "resolver" else "wsm6_column")
        argv = ["--init", "init.nc", "--init-source", "probe", "--hours", "1", "--history-every-minutes", "60",
                "--output", "out", "--cache-root", "cache"]
        if how == "resolver":
            # The driver argv the door builds for this selection: the child re-resolves it after its bind.
            argv += ["--physics", "config_convection_scheme=cu_" + convection.replace("-", "_"),
                     "--physics-mesh", "x1.163842", "--physics-backend", physics.backend_row]
        spec = group.replay_spec({"repo": repo, "request": request, "driver_argv": argv})
        from woof.hex.rank_processes import _dumps     # the rank link's own pickling
        buffers = []
        data = _dumps(spec, buffers)
        context = multiprocessing.get_context("spawn")
        queue = context.Queue()
        process = context.Process(target=child, args=(data, [bytes(b) for b in buffers], queue))
        process.start()
        result = queue.get(timeout=600)
        process.join(60)
        result["parent"] = names()
        result["convection"] = convection
        print("RESULT " + json.dumps(result))
''')


def _run(tmp_path, convection, how):
    repo = tmp_path / "drivers"
    repo.mkdir()
    (repo / "mpas_mesh_binding.py").write_text(BINDING, encoding="utf-8")
    script = tmp_path / "parent.py"
    script.write_text(PARENT, encoding="utf-8")
    done = subprocess.run([sys.executable, str(script), str(repo), convection, how],
                          capture_output=True, text=True, timeout=900, cwd=tmp_path)
    lines = [line for line in done.stdout.splitlines() if line.startswith("RESULT ")]
    assert lines, done.stdout[-2000:] + done.stderr[-4000:]
    return json.loads(lines[-1][len("RESULT "):])


def test_a_rank_process_admits_an_engine_cumulus_the_forecast_process_registered(tmp_path):
    result = _run(tmp_path, "kain-fritsch", "entry-point")
    assert result["ok"], result["error"]
    assert "cu_kain_fritsch" in result["registered"]["convection"]
    assert result["registered"] == result["parent"]
    assert result["replayed"]["convection"] == 1


def test_a_rank_process_holds_every_row_the_resolver_registered(tmp_path):
    """The resolver's own registrations (scheme, profile, backend row) for an engine cumulus on the generic seam;
    needs an engine whose generic column seam plans in this process."""
    result = _run(tmp_path, "tiedtke", "resolver")
    # Skipped only where the resolver itself cannot plan the selection (no CuPy, so the engine's generic column seam
    # does not import); any other refusal, in the forecast process or the rank, still fails.
    if not result["ok"] and "column seam could not be imported" in result.get("error", ""):
        pytest.skip(result["error"][:300])
    assert result["ok"], result["error"]
    assert result["registered"] == result["parent"]
    assert result["registered"]["convection"] == ["cu_tiedtke"]
    assert result["registered"]["profiles"] and result["registered"]["backend_rows"]


def test_the_snapshot_replays_in_registration_order(monkeypatch):
    from woof.hex import convection_admission, run_time_registry
    for name in ("_CONSTRUCTOR_NAMES", "_CU_PHYSICS", "_LABELS", "_REQUESTED_SCHEMES"):
        monkeypatch.setattr(convection_admission, name, dict(getattr(convection_admission, name)))
    monkeypatch.setattr(convection_admission, "REQUESTS", convection_admission.REQUESTS)
    monkeypatch.setattr(convection_admission, "ADMITTED_CONVECTION_SCHEMES",
                        convection_admission.ADMITTED_CONVECTION_SCHEMES)
    convection_admission.register_engine_scheme("cu_probe_b", constructor_name="probe-b", cu_physics=91, label="B")
    convection_admission.register_engine_scheme("cu_probe_a", constructor_name="probe-a", cu_physics=92, label="A")
    record = run_time_registry.snapshot()
    assert [item[0] for item in record["convection"]][-2:] == ["cu_probe_b", "cu_probe_a"]
    # Replaying an equal entry is accepted; a different one under the same name is refused by the entry point.
    assert run_time_registry.replay({"convection": record["convection"]})["convection"] == len(record["convection"])
    with pytest.raises(convection_admission.ConvectionAdmissionError):
        run_time_registry.replay({"convection": [("cu_probe_a", "probe-a", 93, "A")]})
