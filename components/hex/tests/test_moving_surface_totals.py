"""What a move does to run totals, to open water's skin and to the lagged latent heating, on both physics routes."""
from copy import deepcopy
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from woof.hex.moving_physics import largest_donors, restore_remapped_backend
from woof.hex.moving_remap import ConservativeMap
from woof.hex.mpasphys import moving_v842 as mv
from test_moving_patch import octants

SURFACE = ("xland", "xice", "isltyp", "ivgtyp", "sst", "skintemp", "isice_lu", "tslb", "smois", "sh2o", "snow", "snowh", "snowc")
DIAG = ("rainnc", "i_rainnc", "rainc", "snownc", "frainnc", "acswdnb", "acsnow", "t_oml", "t_oml_initial", "sstsk", "hpbl",
        "soilt1", "tsnav", "smfr3d")
SOIL = ("tslb", "smois", "sh2o", "smfr3d")
INTEGER = ("isltyp", "ivgtyp", "i_rainnc", "isice_lu")


def mesh_of(cells):
    return SimpleNamespace(attrs={"sphere_radius": 6371229.0},
                           arrays={key: cells.centers[:, i] * 6371229.0 for i, key in enumerate(("xCell", "yCell", "zCell"))})


def two_meshes():
    old, new = octants(), octants(0.35)
    return ConservativeMap.build(old, new), mesh_of(old), mesh_of(new)


def layout(configs=None):
    root = ET.Element("registry")
    streams = ET.SubElement(ET.SubElement(root, "streams"), "stream", name="restart")
    fields = []
    for pool, names in (("sfc_input", SURFACE), ("diag_physics", DIAG)):
        struct = ET.SubElement(root, "var_struct", name=pool)
        for name in names:
            dims = [] if name == "isice_lu" else ["nSoilLevels", "nCells"] if name in SOIL else ["nCells"]
            ET.SubElement(struct, "var", name=name, dimensions=" ".join((*dims, "Time")))
            ET.SubElement(streams, "var", name=name)
            fields.append(dict(pool=pool, name=name, pool_name=name, kind="integer" if name in INTEGER else "real",
                               dimensions=dims, shape=[4 if d == "nSoilLevels" else 8 for d in dims], components=[], nlevels=1))
    return SimpleNamespace(root=root, fields=fields, enabled=lambda element: True, configs=configs or {},
                           dimensions={"nCells": 8})


class Pools:
    def __init__(self, **words):
        self.words = {}
        for pool, names in (("sfc_input", SURFACE), ("diag_physics", DIAG)):
            for name in names:
                shape = (1,) if name == "isice_lu" else (4, 8) if name in SOIL else (8,)
                value = np.zeros(shape, np.int32 if name in INTEGER else np.float32)
                value[...] = words.get(name, 0)
                self.words[pool, name] = value

    def get_field(self, pool, name, *, level=1):
        return self.words[pool, name].copy()

    def put_field(self, pool, name, value, *, level=1, nlevels=1):
        self.words[pool, name] = np.array(value)


#: Four land and four water octants; each new octant covers two old ones, one of each kind for some.
OLD = dict(xland=[1, 1, 1, 1, 2, 2, 2, 2], isltyp=[3, 3, 3, 3, 14, 14, 14, 14], ivgtyp=[7, 7, 7, 7, 17, 17, 17, 17],
           isice_lu=15, sst=[300, 301, 302, 303, 290, 292, 294, 296], skintemp=[270, 271, 272, 273, 290, 292, 294, 296],
           tslb=280, rainnc=[10, 0, 40, 3, 99, 5, 0, 60], rainc=[1, 2, 3, 4, 5, 6, 7, 8], snownc=[1, 0, 4, 0, 9, 0, 0, 0],
           frainnc=[0, 7, 0, 2, 0, 11, 0, 3],
           acswdnb=np.arange(8) * 1.0e6, acsnow=np.arange(8), hpbl=np.arange(8) * 100)
NEW = dict(OLD, sst=[300, 301, 302, 303, 291, 293.5, 293, 299], skintemp=[250, 250, 250, 250, 291, 293.5, 293, 299])
OPEN = np.array(OLD["xland"]) == 2


def mpas_move(old, new, configs=None, seen_sst=True, land="sf_noah"):
    weights, source_mesh, target_mesh = two_meshes()
    shape = layout(configs)
    source, target = Pools(**old), Pools(**new)
    rows = [row for row in shape.fields if row["dimensions"]]
    pools = {mv._key(row, 1): source.words[row["pool"], row["name"]] for row in rows
             if seen_sst or row["name"] != "sst"}
    physics = dict(suite="mesoscale_reference", pools=pools, isice=15, window=None,
                   fields={f"{row['pool']}.{row['name']}": {} for row in rows},
                   categories={name: source.words["sfc_input", name] for name in mv.CATEGORY_FIELDS})
    route = mv.MovingRoute(carrier=dict(physics=physics, mesh=source_mesh), operator="op")
    session = SimpleNamespace(native=target, config=SimpleNamespace(suite="mesoscale_reference", selectors={"land_surface": land}),
                              precipitation_window=None, surface_service=None)
    receipt = route.restore_physics(session, shape, weights, target_mesh)
    return weights, source.words, target.words, receipt


def test_the_mpas_route_conserves_the_rain_of_the_run():
    weights, old, new, receipt = mpas_move(OLD, NEW)
    for name in ("rainnc", "rainc", "snownc", "frainnc", "acswdnb"):
        before = (old["diag_physics", name].astype(float) * weights.source_area).sum()
        after = (new["diag_physics", name].astype(float) * weights.target_area).sum()
        assert after == pytest.approx(before, rel=2e-7), name
        np.testing.assert_allclose(new["diag_physics", name], weights.intensive(old["diag_physics", name]), rtol=1e-6)
    assert np.all(new["diag_physics", "snownc"] <= new["diag_physics", "rainnc"])
    assert "diag_physics.rainnc.1" in receipt["methods"]["conservative overlap (run total)"]
    # the snow that melted into a soil column stays with that column
    assert set(new["diag_physics", "acsnow"]) <= set(old["diag_physics", "acsnow"])


@pytest.mark.parametrize("land", ["sf_noah", "sf_ruc"])
def test_ice_with_no_old_ice_under_it_comes_from_the_members_start(land):
    """It took the snow and the ice temperatures of the nearest old ice cell, wherever that was."""
    def member(ice, share, snow, skin, ground):
        words = dict(OLD, sst=np.full(8, 272.0), xice=np.zeros(8), snow=np.zeros(8), snowh=np.zeros(8), snowc=np.zeros(8),
                     tslb=np.full((4, 8), 280.0), smois=1.0, skintemp=np.array(OLD["skintemp"], float))
        for name, value in dict(xland=1, isltyp=16, ivgtyp=15, xice=share, snow=snow, snowh=snow / 250, snowc=1).items():
            words[name] = np.array(words[name], float)
            words[name][ice] = value
        words["skintemp"][ice] = share * skin + (1 - share) * 272.0
        words["tslb"][:, ice] = np.linspace(ground, 271.4, 4)[:, None]
        return words
    old = dict(member([4], 0.9, 206.0, 240.0, 262.0), soilt1=np.where(np.arange(8) == 4, 251.0, 280.0), tsnav=-22.0)
    weights, _, new, receipt = mpas_move(old, member([4, 6], 0.8, 17.0, 250.0, 268.0), {"config_frac_seaice": True}, land=land)
    under = weights.overlap.tocsr()[:, 4].toarray().ravel() > 0
    assert under[4] and not under[6]                                       # cell 6 lies over old water
    word = lambda name, cell, pool="sfc_input": new[pool, name][..., cell]
    assert word("snow", 4) == 206 and word("snow", 6) == 17 and word("snowc", 6) == 1
    assert word("snowh", 6) == pytest.approx(17 / 250)
    np.testing.assert_allclose(word("tslb", 4), np.linspace(262, 271.4, 4), rtol=1e-6)
    np.testing.assert_allclose(word("tslb", 6), np.linspace(268, 271.4, 4), rtol=1e-6)
    assert word("skintemp", 6) == pytest.approx(0.8 * 250 + 0.2 * 272, abs=1e-3)
    assert not word("sh2o", 6).any() and np.all(word("smfr3d", 6, "diag_physics") == 1)      # ice holds no liquid
    # RUC forms the snow's temperatures from the ice's skin and top in its first step only: a moved member never runs it.
    skin = 250.0 if land == "sf_ruc" else 0.8 * 250 + 0.2 * 272
    assert word("soilt1", 4, "diag_physics") == 251 and word("tsnav", 4, "diag_physics") == -22
    assert word("soilt1", 6, "diag_physics") == pytest.approx((skin + 268) / 2, abs=1e-3)
    assert word("tsnav", 6, "diag_physics") == pytest.approx((skin + 268) / 2 - 273.15, abs=1e-3)
    assert receipt["surface_donors"]["cells_from_the_start"] == dict(ice=1, land=0)


def test_land_with_no_old_land_under_it_comes_from_the_members_start():
    """It took the soil and the snow of the nearest old land: a metre of Greenland's snow on a cell off Iceland."""
    island = dict(NEW, snow=np.zeros(8), tslb=np.full((4, 8), 285.0), smois=0.3, sh2o=0.1)
    for name, value in dict(xland=1, isltyp=3, ivgtyp=7, snow=12.0, skintemp=271.0).items():
        island[name] = np.array(island[name], float)
        island[name][6] = value
    island["tslb"][:, 6] = [272.0, 273.0, 276.0, 278.0]
    old = dict(OLD, snow=np.where(OPEN, 0.0, 300.0), smois=0.2, sh2o=0.2, soilt1=260.0, tsnav=-13.0, smfr3d=0.4)
    for name in ("xland", "isltyp", "ivgtyp"):                    # new 6 lies over old 2 and 6: both water
        old[name] = np.array(old[name])
        old[name][2] = old[name][6]
    _, _, new, receipt = mpas_move(old, island)
    word = lambda name, pool="sfc_input": new[pool, name][..., 6]
    assert word("snow") == 12 and word("skintemp") == 271 and word("tslb").tolist() == [272, 273, 276, 278]
    np.testing.assert_allclose(word("smois"), 0.3, rtol=1e-6)
    np.testing.assert_allclose(word("sh2o"), [0.1, 0.1, 0.3, 0.3], rtol=1e-6)             # no ice above freezing
    assert word("soilt1", "diag_physics") == 272 and not word("smfr3d", "diag_physics").any()
    assert receipt["surface_donors"]["cells_from_the_start"] == dict(ice=0, land=1)
    kept = np.flatnonzero(~OPEN)
    assert set(new["sfc_input", "snow"][kept]) == {300.0} and set(new["diag_physics", "soilt1"][kept]) == {260.0}


def test_a_bucketed_total_is_joined_before_the_mean():
    counts = np.array([3, 0, 1, 0, 2, 0, 0, 5])
    weights, old, new, _ = mpas_move(dict(OLD, i_rainnc=counts), NEW, {"config_bucket_rainnc": 100.0})
    total = old["diag_physics", "rainnc"].astype(float) + 100.0 * counts
    carried = new["diag_physics", "rainnc"].astype(float) + 100.0 * new["diag_physics", "i_rainnc"]
    np.testing.assert_allclose(carried, weights.intensive(total), rtol=1e-6)
    assert np.all((new["diag_physics", "rainnc"] >= 0) & (new["diag_physics", "rainnc"] <= 100))


def like_mean(weights, old, kind):
    """The area mean of ``old`` over the old cells where ``kind`` holds that lie under each new cell."""
    part = weights.overlap.toarray() * np.asarray(kind)
    return part @ np.asarray(old, float) / np.where(part.sum(axis=1) > 0, part.sum(axis=1), 1)


@pytest.mark.parametrize("route", ["mpas", "arwen"])
def test_the_skin_of_dry_land_is_the_mean_over_the_old_cells_of_its_kind(route):
    """It was the skin of one old cell: 0.25 K more between a moved and an unmoved run's 2 m temperature over snow."""
    old = dict(OLD)
    for name in ("xland", "isltyp", "ivgtyp"):                                     # no water at all: two old land cells under each new one
        old[name] = np.full(8, OLD[name][0])
    old["skintemp"], snow = np.array([262, 250, 264, 252, 281, 254, 283, 256.0]), np.array([9, 9, 9, 9, 0, 9, 0, 9.0])
    new = dict(NEW, **{name: old[name] for name in ("xland", "isltyp", "ivgtyp")})
    if route == "mpas":
        weights, _, words, _ = mpas_move(dict(old, snow=snow), dict(new, snow=np.zeros(8)))
        skin, held = words["sfc_input", "skintemp"], words["sfc_input", "snow"]
    else:
        weights, _, moved, _ = arwen_move(old=dict(old, snow=snow), new=new, ruc=True)
        skin, held = (moved["seam"]["arrays"]["fields/" + name][0] for name in ("tsk", "snow"))
    covered = weights.overlap.toarray() > 0
    assert (covered.sum(axis=1) == 2).any()
    for kind in (snow > 0, snow == 0):
        mine = (held > 0) == (snow[kind][0] > 0)
        np.testing.assert_allclose(skin[mine], like_mean(weights, old["skintemp"], kind)[mine], rtol=1e-6)
    assert skin[held > 0].max() < 265 and (held > 0).any() and (held == 0).any()    # no bare ground in the skin of snow


@pytest.mark.parametrize("seen_sst", [True, False])
def test_the_mpas_route_keeps_open_water_on_the_members_own_sst(seen_sst):
    weights, _, new, _ = mpas_move(OLD, NEW, seen_sst=seen_sst)
    skin = new["sfc_input", "skintemp"]
    np.testing.assert_array_equal(skin[OPEN], np.float32(NEW["sst"])[OPEN])
    np.testing.assert_allclose(skin[~OPEN], like_mean(weights, OLD["skintemp"], ~OPEN)[~OPEN], rtol=1e-6)    # no water in it
    assert not new["diag_physics", "t_oml"].any() and not new["diag_physics", "sstsk"].any()   # schemes that are off


@pytest.mark.parametrize("written", [True, False])          # MPAS writes the mixed layer's temperature into the SST
def test_a_mixed_layers_cooling_moves_with_the_region(written):
    wake = np.where(OPEN, -2.0, 0.0)
    old = dict(OLD, t_oml=np.array(OLD["sst"]) + wake, t_oml_initial=OLD["sst"], skintemp=np.where(OPEN, np.array(OLD["sst"]) + wake, 270))
    if written:
        old["sst"] = np.where(OPEN, old["t_oml"], OLD["sst"])
    _, _, new, _ = mpas_move(old, NEW)
    own = np.float32(NEW["sst"])[OPEN]
    np.testing.assert_allclose(new["diag_physics", "t_oml_initial"][OPEN], own, rtol=1e-6)
    np.testing.assert_allclose(new["diag_physics", "t_oml"][OPEN], own - 2.0, rtol=1e-6)
    np.testing.assert_allclose(new["sfc_input", "skintemp"][OPEN], own - 2.0, rtol=1e-6)


def arwen_backend(words, heating, wet=True, ruc=False):
    arrays = {f"fields/{name}": np.asarray(words[name], np.int32 if name in INTEGER else np.float32)[None, :]
              for name in ("xland", "isltyp", "ivgtyp", "sst")}
    arrays["fields/xice"] = np.zeros((1, 8), np.float32)
    arrays["fields/tsk"] = np.asarray(words["skintemp"], np.float32)[None, :]
    arrays["fields/tslb"] = np.asarray(words["skintemp"], np.float32)[None, None, :] + 1.0
    arrays["fields/soilt1"] = arrays["fields/tsk"] + 2.0
    arrays["fields/smfr3d"] = arrays["fields/tslb"] * 1.0e-3
    arrays["scratch/rain"] = np.asarray(words["rainnc"], np.float32)[None, :]
    if ruc:
        arrays.update({"fields/tsnav": arrays["fields/tsk"] - 270.0, "fields/snow": np.float32(words.get("snow", np.array(words["skintemp"]) - 200.0))[None, :],
                       "fields/snowc": np.ones((1, 8), np.float32), "fields/qvg": arrays["fields/tsk"] * 1.0e-5})
    identity = {"xice_threshold": 0.02, **({"physics": {"sf_surface_physics": 3}} if ruc else {})}
    return dict(identity={}, seam=dict(identity=identity, arrays=arrays,
                scalars=dict(elapsed_seconds=1800.0, carriers={}, kf_history_time=None)), adapter={},
                lagged_heating={"rt_diabatic_tend": heating})


def arwen_move(heating=None, old=OLD, ruc=False, new=NEW):
    weights, source_mesh, target_mesh = two_meshes()
    source, fresh = arwen_backend(old, heating, ruc=ruc), arwen_backend(new, None, ruc=ruc)
    where = SimpleNamespace(cell_l2g=np.arange(8), n_owned_cells=8)
    restored = []
    backend = SimpleNamespace(restart_state=lambda: deepcopy(fresh), restore_restart_state=restored.append)
    receipt = restore_remapped_backend(backend, dict(backends=[source], layouts=[where], mesh=source_mesh, time_seconds=1800.0),
                                       weights, where, base_dt=18.75, rate=8, target_mesh=target_mesh)
    return weights, source, restored[0], receipt


def test_the_arwen_route_keeps_land_out_of_the_waters_skin():
    weights, source, moved, receipt = arwen_move()
    arrays, old = moved["seam"]["arrays"], source["seam"]["arrays"]
    np.testing.assert_array_equal(arrays["fields/tsk"][0, OPEN], np.float32(NEW["sst"])[OPEN])
    np.testing.assert_array_equal(arrays["fields/sst"][0, OPEN], np.float32(NEW["sst"])[OPEN])
    assert set(arrays["fields/tsk"][0, ~OPEN]) <= set(old["fields/tsk"][0, ~OPEN])
    assert receipt["water_skin_columns_settled"] == int(OPEN.sum())
    # one land column's skin, soil and snow-pack words stay together
    land = ~OPEN
    np.testing.assert_array_equal(arrays["fields/tslb"][0, 0, land], arrays["fields/tsk"][0, land] + 1.0)
    np.testing.assert_array_equal(arrays["fields/soilt1"][0, land], arrays["fields/tsk"][0, land] + 2.0)
    np.testing.assert_array_equal(arrays["fields/smfr3d"], arrays["fields/tslb"] * np.float32(1.0e-3))
    np.testing.assert_allclose(arrays["scratch/rain"], weights.intensive(old["scratch/rain"]), rtol=1e-6)


def test_the_arwen_route_gives_land_with_no_old_land_under_it_the_members_start():
    old = dict(OLD)
    for name in ("xland", "isltyp", "ivgtyp"):                    # new 1 lies over old 1 and 5: both water
        old[name] = np.array(old[name])
        old[name][1] = old[name][5]
    weights, source, moved, receipt = arwen_move(old=old, ruc=True)
    arrays, before = moved["seam"]["arrays"], source["seam"]["arrays"]
    assert receipt["land_state"]["columns_from_the_start"] == 1
    word = lambda name, cell: arrays["fields/" + name][0, ..., cell].item()
    assert (word("tsk", 1), word("tslb", 1), word("snow", 1)) == (250, 251, 50)
    assert word("soilt1", 1) == 250.5 and word("tsnav", 1) == pytest.approx(250.5 - 273.15, abs=1e-4)
    donors = [0, 0, 2, 3]
    for cell in (0, 2, 3):                                        # old land under it: the old column, whole
        for name in ("snow", "tsnav", "qvg"):
            assert word(name, cell) == before["fields/" + name][0, donors[cell]]
    skin = like_mean(weights, old["skintemp"], np.array(old["xland"]) == 1)[[0, 2, 3]]       # and the skin of the land there
    np.testing.assert_allclose(arrays["fields/tsk"][0, [0, 2, 3]], skin, rtol=1e-6)
    np.testing.assert_allclose(arrays["fields/soilt1"][0, [0, 2, 3]], skin + 2.0, rtol=1e-6)


def test_the_arwen_route_carries_the_lagged_latent_heating():
    heating = np.arange(24, dtype=np.float32).reshape(3, 8) * 1.0e-4
    weights, _, moved, receipt = arwen_move(heating)
    carried = moved["lagged_heating"]["rt_diabatic_tend"]
    assert receipt["lagged_heating_carried"] and carried.dtype == np.float32 and carried.flags.c_contiguous
    np.testing.assert_array_equal(carried, weights.intensive(heating).astype(np.float32))
    assert arwen_move(None)[2]["lagged_heating"]["rt_diabatic_tend"] is None     # nothing had been formed yet


def test_gfs_v17_takes_lands_skin_as_the_mean_over_the_old_cells_of_its_kind(monkeypatch):
    """The GFS host holds its own copies of the skin; they came from one old cell while the suite's own was a mean."""
    from woof.core import gfs_surface

    from woof.hex import moving_gfs_v17 as mg
    weights, _, _ = two_meshes()
    rows = ("tsfc", "tsfcl", "tsurf_lnd", "tsfc_wat", "weasd", "slmsk")
    monkeypatch.setattr(gfs_surface, "FIELDS", rows)
    snow, land = np.array([9, 9, 9, 9, 0, 9, 0, 9.0]), np.array([1, 1, 1, 1, 1, 1, 0, 1.0])
    skin = np.array([262, 250, 264, 252, 281, 254, 293, 256.0])

    def host(skin, snow, table):
        arrays = {"sea_land_ice_mask": land, "surface_skin_temperature": skin, "surface_skin_temperature_over_land":
                  np.where(land == 1, skin, 9.96921e36), "surface_skin_temperature_after_iteration_over_land": np.zeros(8),
                  "ground_temperature": skin + 1, "lwe_thickness_of_surface_snow_amount": snow}
        state = {"schema": "s", "ncol": 8, "nlev": 3, "kdt": 1, "arrays": arrays, "scalars": {}}
        if table:
            state["surface"] = np.stack([skin, skin, skin, skin, snow, land]).astype(np.float32)
        return state

    where = SimpleNamespace(cell_l2g=np.arange(8), n_owned_cells=8)
    donors = largest_donors(weights).copy()
    donors[land == 0], donors[(land == 1) & (land[donors] == 0)] = 6, 7
    for table in (False, True):
        state, receipt = mg.carry([host(skin, snow, table)], host(skin * 0 + 240, snow * 0, table), payload_layouts=[where],
                                  weights=weights, layout=where, donors=donors, step=1, ocean_evolves=True)
        a, held = state["arrays"], snow[donors]
        for old_kind, mine in (((snow > 0), (held > 0) & (land == 1)), ((snow == 0) & (land == 1), (held == 0) & (land == 1))):
            expected = like_mean(weights, skin, old_kind)[mine]
            for name in ("surface_skin_temperature", "surface_skin_temperature_over_land"):
                np.testing.assert_allclose(a[name][mine], expected, rtol=1e-6)
            if table:
                np.testing.assert_allclose(state["surface"][:3, mine], np.tile(expected, (3, 1)), rtol=1e-6)
        assert a["surface_skin_temperature"][land == 0] == 293 and a["surface_skin_temperature_over_land"][land == 0] > 1e30
        assert not a["surface_skin_temperature_after_iteration_over_land"].any()                    # not formed yet
        np.testing.assert_array_equal(a["ground_temperature"], skin[donors] + 1)                      # Noah-MP's column stays whole
        if table:
            np.testing.assert_array_equal(state["surface"][3], np.float32(skin[donors]))
        assert receipt["land_skin_means"] == 7


@pytest.mark.parametrize("nsst", [True, False])
def test_gfs_v17_water_stands_on_the_new_members_reference_temperature(nsst):
    """The GFS ocean skin's reference temperature does not change in a forecast; the warm layer rides on it."""
    from types import SimpleNamespace

    from scipy import sparse

    from woof.hex import moving_gfs_v17 as mg

    def host(reference, warm, kind):
        reference, warm = np.asarray(reference, float), np.asarray(warm, float)
        arrays = {"sea_surface_temperature": reference + warm, "surface_skin_temperature_over_water": reference + warm - 0.2,
                  "surface_skin_temperature": reference + warm - 0.2, "sea_land_ice_mask": np.asarray(kind, float),
                  "heat_content_in_diurnal_thermocline": warm.copy(),
                  "surface_skin_temperature_over_land": np.full(len(warm), 280.0)}
        if nsst:
            arrays["reference_sea_surface_temperature"] = reference
        return {"schema": "s", "ncol": len(warm), "nlev": 3, "kdt": 1, "arrays": arrays, "scalars": {}}

    old = host([290.0, 285.0, 300.0], [0.5, 1.0, 0.0] if nsst else [0.0] * 3, [0, 0, 1])
    new = host([291.0, 288.0, 295.0], [0.0] * 3, [0, 0, 1])
    weights = SimpleNamespace(source_area=np.ones(3), target_area=np.ones(3), overlap=sparse.identity(3, format="csr"),
                              intensive=lambda v: np.asarray(v, float))
    layout = SimpleNamespace(cell_l2g=np.arange(3), n_owned_cells=3)
    state, receipt = mg.carry([old], new, payload_layouts=[layout], weights=weights, layout=layout,
                              donors=np.arange(3), step=1)
    warm = [0.5, 1.0] if nsst else [0.0, 0.0]
    a = state["arrays"]
    np.testing.assert_allclose(a["sea_surface_temperature"], [291.0 + warm[0], 288.0 + warm[1], 300.0])
    np.testing.assert_allclose(a["surface_skin_temperature_over_water"], [290.8 + warm[0], 287.8 + warm[1], 299.8])
    np.testing.assert_allclose(a["heat_content_in_diurnal_thermocline"][:2], warm)
    np.testing.assert_allclose(a["surface_skin_temperature_over_land"], 280.0)
    assert receipt["water_columns_settled"] == 2
    if nsst:
        np.testing.assert_allclose(a["reference_sea_surface_temperature"], [291.0, 288.0, 300.0])
    kept, _ = mg.carry([old], new, payload_layouts=[layout], weights=weights, layout=layout, donors=np.arange(3),
                       step=1, ocean_evolves=True)
    np.testing.assert_allclose(kept["arrays"]["sea_surface_temperature"][:2], [290.0 + warm[0], 285.0 + warm[1]])
