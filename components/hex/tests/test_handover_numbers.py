"""A hex region cut from a kept hex parent hands on number concentrations with the mass (woof.hex.handover_numbers).

THE BREAKAGE (init-from-any-run proof, 2026-10-24): parent -> child routes handed hydrometeor mass with number 0.  On
the hex-region route the start and boundary remaps moved the six water masses only, and parent_state copied a number
only when the parent's init already held one (it never does).  Mass with no number is sized at the scheme's limits.
"""
from types import SimpleNamespace

import numpy as np
import pytest
from netCDF4 import Dataset

from woof.hex import handover_numbers as hn


def native(nlev=4, ncell=5, *, qr=None, nr=None):
    """Native fields as analysis_remap.native_fields returns them: a warm, moist, 1 kg m-3 column."""
    shape = (nlev, ncell)
    rho = np.full(shape, 1.0, np.float32)
    theta = np.full(shape, 300.0, np.float32)
    qv = np.full(shape, 0.01, np.float32)
    fields = dict(rho=rho, theta=theta, theta_m=theta * (1 + 461.6 / 287 * qv), qv=qv,
                  qc=np.zeros(shape, np.float32), qi=np.zeros(shape, np.float32),
                  qs=np.zeros(shape, np.float32), qg=np.zeros(shape, np.float32),
                  qr=np.zeros(shape, np.float32) if qr is None else qr)
    if nr is not None:
        fields["nr"] = nr
    return fields


def test_a_missing_rain_number_is_diagnosed_from_the_rain_mass_never_zero():
    qr = np.zeros((4, 5), np.float32)
    qr[1, 2] = 4.5e-4          # A's 0.45 g/kg of rain, carried in with no number
    fields = native(qr=qr)
    receipt = hn.complete_numbers(fields, ("ni", "nr", "nc", "nwfa", "nifa"), scheme=28, xland=None)
    nr = fields["nr"]
    assert nr[1, 2] > 0 and np.count_nonzero(nr) == 1
    assert receipt["diagnosed"] == {"nr": 1} and receipt["cold_zero"] == ["nwfa", "nifa"]
    # make_RainNumber at the Marshall-Palmer intercept (warm): N = N0/lambda, lambda = (pi rho_w N0 / (rho q))^1/4.
    lam = (np.pi * 1000.0 * 8.0e6 / (1.01 * 4.5e-4)) ** 0.25
    assert nr[1, 2] == pytest.approx(8.0e6 / lam / 1.01, rel=2e-2)
    # Every number the region now carries is defined everywhere the planes are.
    assert all(fields[name].shape == qr.shape for name in hn.NUMBER_SPECIES)


def test_a_published_number_is_carried_and_only_its_holes_under_mass_are_filled():
    qr = np.full((4, 5), 1e-4, np.float32)
    nr = np.full((4, 5), 1234.0, np.float32)
    nr[0, 0] = 0.0             # a carried plane with a hole under mass
    fields = native(qr=qr, nr=nr.copy())
    receipt = hn.complete_numbers(fields, ("nr",), scheme=8, xland=None)
    assert receipt["carried"] == ["nr"] and receipt["diagnosed"] == {"nr": 1}
    assert fields["nr"][0, 0] > 0
    assert np.array_equal(fields["nr"].ravel()[1:], nr.ravel()[1:])


def test_an_exact_run_or_a_row_without_thompson_relations_diagnoses_nothing():
    qr = np.full((4, 5), 1e-4, np.float32)
    fields = native(qr=qr)
    receipt = hn.complete_numbers(fields, ("nr",), scheme=None, xland=None)
    assert receipt["cold_zero"] == ["nr"] and not fields["nr"].any()
    assert hn.diagnose_scheme(["--physics-backend=thompson_aero_column"]) == 28
    assert hn.diagnose_scheme(["--physics-backend=thompson_aero_column", "--physics-mode=exact"]) is None
    assert hn.diagnose_scheme(None) is None   # the frozen WSM6 row carries no number


def test_the_region_carries_its_rows_numbers_and_any_the_parent_publishes(tmp_path):
    frame = tmp_path / "cuda-history.nc"
    with Dataset(frame, "w") as d:
        d.createDimension("Time", None)
        d.createDimension("nCells", 5)
        d.createDimension("nVertLevels", 4)
        d.createVariable("nr", "f4", ("Time", "nCells", "nVertLevels"))[0] = np.ones((5, 4))
    assert hn.frame_number_species(frame) == ("nr",)
    # A WSM6 region under a parent that publishes nr still carries it (real data, never dropped)...
    assert hn.region_number_species(None, frame) == ("nr",)
    # ...and a Thompson region carries its whole number row.
    assert hn.region_number_species(["--physics-backend=thompson_aero_column"], frame) == hn.NUMBER_SPECIES


def test_a_boundary_frame_publishes_the_numbers_beside_the_masses(tmp_path):
    from woof.hex import nest_boundary
    from woof.hex import analysis_remap as transfer
    from datetime import datetime

    nlev, ncell, nedge = 4, 5, 7
    species = transfer.SPECIES + ("ni", "nr", "nc")
    qr = np.zeros((nlev, ncell), np.float32)
    qr[1, 2] = 4.5e-4
    fields = native(nlev, ncell, qr=qr)
    hn.complete_numbers(fields, ("ni", "nr", "nc"), scheme=28, xland=None)
    scalars = np.stack([fields[name] for name in species]).astype(np.float32)
    state = SimpleNamespace(rho=np.ones((nlev, ncell), np.float32), rho_u=np.zeros((nlev, nedge), np.float32),
                            rho_w=np.zeros((nlev + 1, ncell), np.float32), scalars=scalars)
    saved = SimpleNamespace(theta_m=fields["theta_m"], normal_velocity=np.zeros((nlev, nedge), np.float32),
                            vertical_velocity=np.zeros((nlev + 1, ncell), np.float32))
    vertical = SimpleNamespace(zz=np.ones((nlev, ncell), np.float32))
    out = tmp_path / "lbc"
    out.mkdir()
    nest_boundary.publish_frame(out, datetime(2024, 5, 6, 19), state, saved, vertical, species,
                                dict(parent="p.nc", parent_sha256="0" * 64))
    (path,) = out.glob("*.nc")
    with Dataset(path) as d:
        assert {"lbc_ni", "lbc_nr", "lbc_nc", "lbc_qr"} <= set(d.variables)
        lbc_nr = np.asarray(d["lbc_nr"][0]).T
        lbc_qr = np.asarray(d["lbc_qr"][0]).T
    # No boundary point brings rain mass in without a rain number.
    assert not ((lbc_qr > 0) & (lbc_nr <= 0)).any() and lbc_nr[1, 2] > 0


def _loaded(fields, species):
    scalars = np.stack([fields[name] for name in species]).astype(np.float32)
    return SimpleNamespace(state=SimpleNamespace(scalars=scalars), saved_diagnostics=None, vertical=None)


def test_an_exact_region_under_a_numberless_parent_publishes_no_number(tmp_path, monkeypatch):
    """Release review 2.9.7 MEDIUM 21: with nothing carried or diagnosed (exact mode, or no Thompson relations, under
    the default WSM6 parent that publishes no number), ni/nr/nc were written as +0 boundary planes and driven at the
    rings as number 0 under the driven mass.  They are now left out, so the region keeps the six-mass boundary."""
    from datetime import datetime
    from woof.hex import analysis_remap as transfer
    from woof.hex import nest_boundary

    nlev, ncell, nedge = 4, 5, 7
    qr = np.full((nlev, ncell), 1e-4, np.float32)
    fields = native(nlev, ncell, qr=qr)
    monkeypatch.setattr(transfer, "native_fields", lambda state, saved, vertical, species: fields)
    loaded = _loaded(fields, transfer.SPECIES)
    scheme = hn.diagnose_scheme(["--physics-backend=thompson_aero_column", "--physics-mode=exact"])
    assert scheme is None
    order, receipt = hn.complete_state_numbers(loaded, transfer.SPECIES, ("ni", "nr", "nc", "nwfa", "nifa"),
                                               scheme=scheme, xland=None, prefix=True)
    assert order == transfer.SPECIES and receipt["published"] == []
    assert loaded.state.scalars.shape[0] == len(transfer.SPECIES)
    monkeypatch.undo()
    state = SimpleNamespace(rho=np.ones((nlev, ncell), np.float32), rho_u=np.zeros((nlev, nedge), np.float32),
                            rho_w=np.zeros((nlev + 1, ncell), np.float32), scalars=loaded.state.scalars)
    saved = SimpleNamespace(theta_m=fields["theta_m"], normal_velocity=np.zeros((nlev, nedge), np.float32),
                            vertical_velocity=np.zeros((nlev + 1, ncell), np.float32))
    out = tmp_path / "lbc"
    out.mkdir()
    nest_boundary.publish_frame(out, datetime(2024, 5, 6, 19), state, saved,
                                SimpleNamespace(zz=np.ones((nlev, ncell), np.float32)), order,
                                dict(parent="p.nc", parent_sha256="0" * 64))
    (path,) = out.glob("*.nc")
    with Dataset(path) as d:
        assert not {"lbc_ni", "lbc_nr", "lbc_nc", "lbc_nwfa", "lbc_nifa"} & set(d.variables)
        assert "lbc_qr" in d.variables


def test_a_boundary_series_publishes_only_the_contiguous_prefix_it_has(monkeypatch):
    """A carried aerosol number after a cold hydrometeor number is not published on the ring (the door drives the
    contiguous prefix of the row's block); diagnosed numbers are."""
    from woof.hex import analysis_remap as transfer

    fields = native(qr=np.full((4, 5), 1e-4, np.float32))
    fields["nwfa"] = np.full((4, 5), 1.0e9, np.float32)
    monkeypatch.setattr(transfer, "native_fields", lambda state, saved, vertical, species: fields)
    species = transfer.SPECIES + ("nwfa",)
    order, receipt = hn.complete_state_numbers(_loaded(fields, species), species, ("ni", "nr", "nc", "nwfa"),
                                               scheme=None, xland=None, prefix=True)
    assert order == transfer.SPECIES and receipt["carried"] == ["nwfa"]
    # Diagnosed (fast mode, Thompson row): ni/nr/nc ride; nifa (cold) is cut.
    fields = native(qr=np.full((4, 5), 1e-4, np.float32))
    order, receipt = hn.complete_state_numbers(_loaded(fields, transfer.SPECIES), transfer.SPECIES,
                                               ("ni", "nr", "nc", "nifa"), scheme=28, xland=None, prefix=True)
    assert order == transfer.SPECIES + ("ni", "nr", "nc")
    # The analysis (no prefix rule) keeps a carried number past a cold one.
    fields = native(qr=np.full((4, 5), 1e-4, np.float32))
    fields["nwfa"] = np.full((4, 5), 1.0e9, np.float32)
    order, _ = hn.complete_state_numbers(_loaded(fields, species), species, ("ni", "nr", "nc", "nwfa"),
                                         scheme=None, xland=None)
    assert order == transfer.SPECIES + ("nwfa",)


def _frame(path, *names):
    with Dataset(path, "w") as d:
        d.createDimension("Time", None)
        d.createDimension("nCells", 5)
        d.createDimension("nVertLevels", 4)
        for name in names:
            d.createVariable(name, "f4", ("Time", "nCells", "nVertLevels"))[0] = np.ones((5, 4))
    return path


P3_ROW = ("qv", "qc", "qr", "qi", "ni", "nr", "qir", "qib")


def test_a_picked_scheme_without_cupy_stops_by_name(monkeypatch):
    """THE BREAKAGE: a P3 region prepared without CuPy was taken for its suite's WSM6, and nothing said so."""
    import importlib.util
    from woof.hex import physics_suites
    found = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a: None if name == "cupy" else found(name, *a))

    def refuses(suite, overrides, **kw):
        raise physics_suites.PhysicsSelectionRefusal([], context=suite)

    monkeypatch.setattr(physics_suites, "resolve_physics", refuses)
    with pytest.raises(RuntimeError, match="config_microp_scheme=mp_p3 cannot be read on a machine without CuPy"):
        hn.region_row_names(["--physics=config_microp_scheme=mp_p3"], nominal_dx_m=3000.0)
    assert hn._row_mp(hn.region_row_names(["--physics-suite=arwen_mpas_column"])) == 6      # no choice of its own


@pytest.mark.parametrize("args, mp", [
    (["--physics-suite=arwen_mpas_column", "--physics=config_microp_scheme=mp_p3"], 50),
    (["--physics-suite", "arwen_mpas_column", "--physics", "config_microp_scheme=mp_p3"], 50),
    (["--physics=config_microp_scheme=mp_p3"], 50),
    (["--physics-suite=arwen_mpas_column", "--physics=config_microp_scheme=mp_thompson"], 8),
    (["--physics-suite=arwen_mpas_column"], 6),
    (["--physics-suite=arwen_mpas_column", "--physics=config_microp_scheme=no_such_scheme"], 6)])
def test_a_scheme_picked_by_itself_is_the_regions_row(args, mp):
    """THE BREAKAGE: --physics picks were not read, so a P3 region was taken for its suite's WSM6."""
    if any("config_microp_scheme" in a for a in args):
        pytest.importorskip("cupy")       # the engine's column seam imports it; no card is used
    names = hn.region_row_names(args, nominal_dx_m=3000.0)
    assert hn._row_mp(names) == mp
    assert (names == P3_ROW) is (mp == 50)
    assert hn.diagnose_scheme(args, nominal_dx_m=3000.0) == (mp if mp != 6 else None)


def test_a_p3_region_takes_its_parents_rime_and_no_other_region_does(tmp_path, monkeypatch):
    """THE BREAKAGE: the rime mass and volume were in no handed-on list, so a P3 region cut from a P3 parent started
    its graupel and hail as unrimed snow and drove unrimed ice in at its rings."""
    frame = _frame(tmp_path / "cuda-history.nc", "ni", "nr", "qir", "qib")
    assert hn.frame_number_species(frame) == ("ni", "nr", "qir", "qib")
    monkeypatch.setattr(hn, "region_row_names", lambda *a, **k: P3_ROW)
    assert hn.region_number_species(None, frame) == ("ni", "nr", "qir", "qib")
    assert hn.diagnose_scheme(None) == 50
    monkeypatch.setattr(hn, "region_row_names", lambda *a, **k: ("qv", "qc", "qr", "qi", "qs", "qg", "ni", "nr"))
    assert hn.region_number_species(None, frame) == ("ni", "nr")


def test_a_parent_with_snow_and_graupel_gives_a_p3_region_rimed_ice():
    """THE BREAKAGE: P3 reads no snow or graupel, so a P3 region cut from a Thompson or WSM6 parent started, and was
    driven at its rings, without most of the storm's frozen water."""
    fields = native()
    qi, qs, qg = (np.zeros((4, 5), np.float32) for _ in range(3))
    qi[2, 1] = qi[3, 3] = 1.0e-4
    qs[2, 1], qg[1, 4] = 5.0e-4, 2.0e-3
    fields.update(qi=qi.copy(), qs=qs, qg=qg)
    numbers = ("ni", "nr", "qir", "qib")
    cloud = hn.diagnose("ni", fields, xland=None)
    receipt = hn.complete_numbers(fields, numbers, scheme=50, xland=None)
    assert receipt["snow_and_graupel_to_ice"] == 2 and receipt["cold_zero"] == []
    assert np.array_equal(fields["qi"], qi + qs + qg) and np.array_equal(fields["qir"], qs + qg)
    assert not fields["qs"].any() and not fields["qg"].any()
    assert fields["qib"][2, 1] == pytest.approx(5.0e-6) and fields["qib"][1, 4] == pytest.approx(5.0e-6)
    # Cloud ice alone keeps its own number; the rest gets an exponential's, far under P3's 48.8 mg ceiling.
    assert fields["ni"][3, 3] == cloud[3, 3] > 0
    assert 1.0e-9 < 2.0e-3 / fields["ni"][1, 4] < 5.0e-6
    assert hn.published_numbers(numbers, receipt, prefix=True) == numbers
    # An exact run hands the masses on as before, and so does a region of another scheme.
    for scheme, wanted in ((None, numbers), (8, ("ni", "nr"))):
        fields = native()
        fields.update(qi=qi.copy(), qs=qs.copy(), qg=qg.copy())
        hn.complete_numbers(fields, wanted, scheme=scheme, xland=None)
        assert np.array_equal(fields["qs"], qs) and np.array_equal(fields["qi"], qi)


def test_a_p3_parents_frame_has_no_snow_or_graupel_and_is_read(tmp_path, monkeypatch):
    """THE BREAKAGE: the history of a P3 run holds no qs or qg, and the region cut from it stopped with
    "qs=None is refused: requested scalar is absent from the input stream"."""
    from woof.hex import analysis_remap as transfer
    from woof.hex import driver, nest_boundary

    frame = _frame(tmp_path / "cuda-history.nc", "qv", "qc", "qr", "qi", "ni", "nr", "qir", "qib")
    with Dataset(frame, "a") as d:
        d.createDimension("nEdges", 7)
        d.createVariable("indexToCellID", "i4", ("nCells",))[:] = np.arange(5)
        d.createVariable("indexToEdgeID", "i4", ("nEdges",))[:] = np.arange(7)
        d.createVariable("normal_u", "f4", ("nEdges",))[:] = 0.0  # a frame without the edge wind is refused before this

    def loader(path, mesh, vertical, *, scalar_names, **_):
        with Dataset(path) as d:
            missing = [name for name in scalar_names if name not in d.variables]
            if missing:
                raise ValueError(f"{missing[0]}=None is refused")
            block = np.stack([np.asarray(d[name][0]).T * (1 + i) for i, name in enumerate(scalar_names)])
        return SimpleNamespace(scalars=block), None, None

    monkeypatch.setattr(driver, "load_mpas_initial_state", loader)
    geometry = SimpleNamespace(mesh=SimpleNamespace(is_regional=True), vertical=None, terrain_metrics=None)
    species = transfer.SPECIES + ("ni", "nr", "qir", "qib")
    block = nest_boundary.load_history(frame, frame, geometry, species).state.scalars
    assert [float(plane.max()) for plane in block] == [1, 2, 3, 4, 0, 0, 5, 6, 7, 8]
    # A region of another scheme would take the rimed ice for cloud ice, so it is still refused.
    with pytest.raises(ValueError, match="qs=None"):
        nest_boundary.load_history(frame, frame, geometry, transfer.SPECIES + ("ni", "nr"))


def test_p3s_rime_pair_is_in_every_list_its_ice_is_in():
    """The boundary reader, the driven block, the ensemble recentre and the zoom roster name the pair beside qi."""
    from woof.hex import lbc, recentre, zoom_roster
    from woof.hex.species_row import MASS_COMPONENT, VOLUME, engine_species_row, species_row_for_scheme

    row = species_row_for_scheme("mp_p3")
    assert row.names() == P3_ROW and all(item.transported for item in row.species)
    for name in ("qir", "qib"):
        assert lbc.LBC_OPTIONAL_SCALAR_VARIABLES[f"lbc_{name}"] == ("Time", "nCells", "nVertLevels")
        assert recentre.FIELD_KINDS[name] == "count" and name in zoom_roster.UNTOUCHED
    # The packages whose row comes from the engine's plan: the pair is a mass and a volume there too, never a count.
    derived = engine_species_row(scheme_name="p3-test", mp_physics=53,
                                 species=("qv", "qc", "qr", "qi", "nc", "ni", "nr", "qir", "qib", "qzi"),
                                 mass_species=("qv", "qc", "qr", "qi"))
    kinds = {item.name: item.species_class for item in derived.species}
    assert (kinds["qir"], kinds["qib"]) == (MASS_COMPONENT, VOLUME)
    units = {item.name: item.units for item in derived.species}
    assert (units["qir"], units["qib"], units["ni"]) == ("kg kg^{-1}", "m^3 kg^{-1}", "kg^{-1}")


def test_an_engine_that_cannot_number_convective_ice_is_named(monkeypatch):
    import importlib.util

    from woof.hex.cuda_suite_physics_v841 import unnumbered_convective_ice as notice
    found = {"fed": None}
    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec",
                        lambda name, *a: found["fed"] if name == "woof.core.fed_numbers" else real(name, *a))
    assert "woof 3.0.16" in notice({"mp_physics": 50, "cu_physics": 3})
    assert notice({"mp_physics": 50, "cu_physics": 0}) is None
    assert notice({"mp_physics": 8, "cu_physics": 3}) is None
    found["fed"] = object()
    assert notice({"mp_physics": 50, "cu_physics": 3}) is None
