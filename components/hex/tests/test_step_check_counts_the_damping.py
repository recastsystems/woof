"""The step check's sound limit is the run's: MPAS's divergence damping lowers it.

THE BREAKAGE THIS PREVENTS (to 0.7.15): the check left the damping out and took steps the run cannot hold: 24 s with two
sub-steps on a 2.25 km region lost stability after four minutes, and NCAR's compiled model died at 33.3 s at 3 km."""
import math

import numpy as np
import pytest

from woof.hex.timestep_admission import (ACOUSTIC_COURANT_LIMIT, CourantPolicy, SplitExplicitSchedule,
                                        TimestepAdmissionError, admit_timestep, damped_acoustic_limit,
                                        edge_length_authority)

SOUND = CourantPolicy().max_sound_speed_m_s
#: No wind to speak of: the sound limit alone decides.
CALM = CourantPolicy(max_characteristic_speed_m_s=1.0)


def _growth(dt, *, spacing, length, smdiv=0.1, substeps=2, splits=3, count=600, n=12):
    """How far noise grows in ``count`` acoustic sub-steps of sound at the check's speed on a regular hexagon mesh.

    The sub-step is MPAS's: momentum from the pressure, pressure from the new momentum, then the damping, whose
    coefficient 2 * smdiv * length / dtau multiplies half the pressure change of this sub-step over an edge and is
    taken off (atm_divergence_damping_3d: divCell is minus that change)."""
    dtau = dt / (splits * substeps)
    area, side = math.sqrt(3.0) / 2.0 * spacing ** 2, spacing / math.sqrt(3.0)
    ahead = [lambda f: np.roll(f, -1, 0), lambda f: np.roll(f, -1, 1), lambda f: np.roll(np.roll(f, -1, 0), 1, 1)]
    behind = [lambda f: np.roll(f, 1, 0), lambda f: np.roll(f, 1, 1), lambda f: np.roll(np.roll(f, 1, 0), -1, 1)]
    noise = np.random.default_rng(3)
    p = noise.normal(size=(n, n))
    u = [noise.normal(size=(n, n)) / SOUND for _ in range(3)]
    first = np.abs(p).max()
    for _ in range(count):
        u = [v - dtau * (a(p) - p) / spacing for v, a in zip(u, ahead)]
        change = -dtau * SOUND ** 2 * side / area * sum(v - b(v) for v, b in zip(u, behind))
        p = p + change
        share = 2.0 * smdiv * length / dtau / (2.0 * SOUND ** 2)
        u = [v - share * (a(change) - change) for v, a in zip(u, ahead)]
        if not np.abs(p).max() < 1e12:
            return math.inf
    return np.abs(p).max() / first


@pytest.mark.parametrize("spacing, nominal", [(1822.0, 2250.0), (2427.0, 3000.0), (47_094.6, 60_000.0)])
@pytest.mark.parametrize("substeps", [2, 4])
def test_steps_just_under_and_just_over_the_limit(spacing, nominal, substeps):
    authority = edge_length_authority(np.array([spacing, nominal]), nominal_m=nominal)
    schedule = SplitExplicitSchedule(2, substeps)
    limit = admit_timestep(1.0, authority, policy=CALM, schedule=schedule).maximum_admitted_dt_seconds
    assert admit_timestep(0.99 * limit, authority, policy=CALM, schedule=schedule).acoustic_courant_limit < 0.66
    assert _growth(0.99 * limit, spacing=spacing, length=nominal, substeps=substeps) < 10.0
    with pytest.raises(TimestepAdmissionError, match="under the divergence damping"):
        admit_timestep(1.02 * limit, authority, policy=CALM, schedule=schedule)
    assert _growth(1.02 * limit, spacing=spacing, length=nominal, substeps=substeps) > 1e3


def test_the_two_steps_that_were_taken_and_died():
    region = edge_length_authority(np.array([1822.0, 2250.0]), nominal_m=2250.0)
    with pytest.raises(TimestepAdmissionError, match="--acoustic-substeps 3 or more"):
        admit_timestep(24.0, region, schedule=SplitExplicitSchedule(2, 2))
    admit_timestep(24.0, region, schedule=SplitExplicitSchedule(2, 4))
    with pytest.raises(TimestepAdmissionError):
        admit_timestep(100.0 / 3.0, edge_length_authority(np.array([2427.0, 3000.0]), nominal_m=3000.0),
                       schedule=SplitExplicitSchedule(2, 2))


@pytest.mark.parametrize("ratio", [1.13, 1.2, 1.274, 1.4, 1.6])
@pytest.mark.parametrize("substeps", [2, 4])
def test_every_meshs_own_step_passes(ratio, substeps):
    """6 s per km of nominal spacing; the shortest edge of the meshes on file is 1/1.13 to 1/1.40 of it."""
    for nominal in (2250.0, 3000.0, 15_000.0, 60_000.0, 120_000.0):
        admit_timestep(6.0 * nominal / 1000.0, edge_length_authority(np.array([nominal / ratio]), nominal_m=nominal),
                       schedule=SplitExplicitSchedule(2, substeps))


def test_no_damping_has_the_plain_limit_and_too_much_has_none():
    assert damped_acoustic_limit(0.0, 3000.0, 2400.0) == ACOUSTIC_COURANT_LIMIT == pytest.approx(2.0 / math.sqrt(6.0))
    # config_len_disp left at the coarse end's 15 km on a mesh with 3 km cells
    with pytest.raises(TimestepAdmissionError, match="no timestep is stable"):
        admit_timestep(1.0, edge_length_authority(np.array([3000.0])), schedule=SplitExplicitSchedule(len_disp_m=15000.0))
    assert _growth(1.0, spacing=3000.0, length=15000.0, count=200) == math.inf


def test_the_mpas_door_reads_the_runs_damping(tmp_path):
    from netCDF4 import Dataset
    from test_mpas_route_flags import _parse, _start, forecast_door, native_route

    start = _start(tmp_path / "init.nc", wind=40.0, spacing=2427.0)
    with Dataset(start, "a") as dataset:
        dataset.createVariable("nominalMinDc", "f4", ())[...] = 3000.0

    def refusal(*lines):
        namelist = tmp_path / "namelist.atmosphere"
        namelist.write_text("&nhyd_model\n config_dt = 30.0\n config_number_of_sub_steps = 2\n" + "".join(
            f" {line}\n" for line in lines) + "/\n&physics\n config_physics_suite = 'convection_permitting'\n/\n")
        arguments = _parse("--physics-namelist", str(namelist), "--init", str(start))
        config, text = native_route(arguments, default_mode="correct")
        text = forecast_door.bind_native_dynamics(arguments, forecast_door.bind_native_step(arguments, text))
        return forecast_door.native_step_refusal(arguments, config, text)

    assert "config_smdiv 0.1 over 3000 m" in refusal()
    assert refusal("config_smdiv = 0.02") is None


def test_the_mesh_receipt_names_the_same_lengths_as_the_step_check(tmp_path):
    """The receipt's mesh block left the nominal spacing out, so its record of the lengths was not the check's own."""
    from types import SimpleNamespace as NS
    from netCDF4 import Dataset
    from woof.hex.drivers import mpas_mesh_binding as binding

    path = tmp_path / "static.nc"
    with Dataset(path, "w") as dataset:
        for name, size in (("nEdges", 3), ("nVertLevels", 55), ("nSoilLevels", 4)):
            dataset.createDimension(name, size)
        dataset.createVariable("dcEdge", "f8", ("nEdges",))[:] = [2400.0, 3000.0, 3100.0]
        dataset.createVariable("nominalMinDc", "f4", ())[...] = 3000.0
    row = NS(name="m", nominal_dx_m=3000.0, n_levels=55, n_soil_levels=4)
    told = binding._inspect_static(path, row, {})["edge_length_authority"]
    assert told["nominal_m"] == 3000.0 and told == binding._static_edge_authority(path).as_dict()
