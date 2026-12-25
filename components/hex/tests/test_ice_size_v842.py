"""RP17, SW4 and LW2: correct mode hands RRTMG's tables the size they are laid out in; exact mode keeps MPAS's radii.

The conversion's own text is compiled for the processor and the optical depth is read from RRTMG's table."""
import ctypes
import json
import re
import shutil
import subprocess
import tempfile
from importlib import resources
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from woof.hex.mpasphys import ice_size_v842 as ice_size
from woof.hex.mpasphys import rrtmg_lw_v842 as lw
from woof.hex.mpasphys import rrtmg_sw_v842 as sw
from woof.hex.mpasphys.rrfs import radiation_rrfs

F = np.float32
SCHEMES = ("mp_thompson", "mp_thompson_aerosols", "mp_tempo", "mp_wsm6", "mp_nssl2m")
FIRST, LAST = lw.MODEL_FIELDS, sw.FIELD_NAMES
AREA = 1.5 / 917.0                                 # optical depth of 1 kg/m2 of solid ice with r = 1 m: 2 x area


@pytest.fixture(scope="module")
def convert(tmp_path_factory):
    """``convert(row, {field: (columns, layers)}, fields_first) -> the fields after it``, by the kernel's own text."""
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("host C++ compiler unavailable")
    from woof.core.rrtmg_legacy_prep import _RETAB
    folder = tmp_path_factory.mktemp("sizes")
    parameters = re.search(r"void hex_cloud_sizes\((.*?)\) \{", ice_size.SOURCE, re.S)[1]
    names = ", ".join(p.split()[-1].lstrip("*") for p in parameters.split(","))
    (folder / "k.cc").write_text(
        "#include <cmath>\nusing std::fmaxf;\n#define __global__\nstruct Dim { int x, y; };\n"
        "static Dim blockIdx, threadIdx; static const Dim blockDim = {1, 1};\n" + ice_size.SOURCE +
        f'\nextern "C" void every({parameters}) {{\n'
        f"    for (blockIdx.x = 0; blockIdx.x < nc * nz; ++blockIdx.x) hex_cloud_sizes({names}); }}\n")
    subprocess.run([compiler, "-std=c++17", "-O1", "-shared", "-fPIC", "-w", str(folder / "k.cc"), "-o", str(folder / "k.so")],
                   check=True)
    library = ctypes.CDLL(str(folder / "k.so"))
    table = np.asarray(_RETAB, F).copy()

    class Device:
        """``convert``'s own launch, sent to the processor."""
        def __call__(self, grid, block, args):
            c = {np.int32: ctypes.c_int, np.int64: ctypes.c_longlong, np.float32: ctypes.c_float}
            library.every(*[a.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if isinstance(a, np.ndarray) else c[type(a)](a)
                            for a in args])

    def run(sizes, fields, fields_first):
        order = LAST if fields_first else FIRST
        packed = np.ascontiguousarray(np.stack([np.asarray(fields[n], F) for n in order], 0 if fields_first else 1))
        kept, ice_size._kernel = ice_size._kernel, lambda: (Device(), table)
        try:
            ice_size.convert(sizes, packed, fields_first=fields_first)
        finally:
            ice_size._kernel = kept
        return {n: packed[j] if fields_first else packed[:, j] for j, n in enumerate(order)}
    return run


def sounding(t, qi, qs, rc, ri, rs):
    """Two columns by the layers of the longest argument; radii in um."""
    layers = max(np.size(x) for x in (t, qi, qs, rc, ri, rs))
    layer = lambda x, unit=1.0: np.broadcast_to(np.asarray(x, np.float64) * unit, (2, layers)).astype(F)
    return dict(p3d=layer(3e4), t3d=layer(t), dz8w=layer(500.0), pi3d=layer(0.7), qv3d=layer(1e-4), qc3d=layer(1e-4),
                qi3d=layer(qi), qs3d=layer(qs), cldfra3d=layer(1.0), re_cloud=layer(rc, 1e-6), re_ice=layer(ri, 1e-6),
                re_snow=layer(rs, 1e-6))


def extinction(size_um):
    """m2/kg of RRTMG's ice table (Fu 1996) at 0.44-0.63 um by its own size."""
    from woof.core import rrtmg_legacy
    table = np.asarray(rrtmg_legacy._sw_tables().extice3)
    return 1000.0 * np.interp(size_um, 5.0 + 3.0 * np.arange(46), (table if table.shape[0] == 46 else table.T)[:, 9])


def drivers_read(out):
    """(ice, snow) path factor and size (um) as MPAS's preparation takes them (module_ra_rrtmg_lw.F:12071-12127)."""
    rei, res = np.maximum(5.0, out["re_ice"] * 1e6), np.maximum(10.0, out["re_snow"] * 1e6)
    thin = np.where(res > 130.0, (130.0 / res) ** 2, 1.0)
    return (out["qi3d"], rei), (out["qs3d"] * thin, np.minimum(res, 130.0))


@pytest.mark.parametrize("fields_first", [False, True], ids=["longwave", "shortwave"])
@pytest.mark.parametrize("scheme", SCHEMES)
def test_the_optical_depth_is_twice_the_projected_area(convert, scheme, fields_first):
    """Of the scheme's own particles, for ice and snow and past the end of the table; MPAS's radii miss it by half."""
    row = ice_size.ROWS[scheme]
    ri, rs = np.array([12.0, 30.0, 60.0, 90.0, 120.0]), np.array([30.0, 60.0, 130.0, 300.0, 900.0])
    given = sounding(230.0, 5e-5, 2e-4, 9.0, ri, rs)
    out = convert(row, given, fields_first)
    solid_i = row.ice * ri * 1e-6
    solid_s = (row.snow * rs if row.snow else np.full(5, ice_size.FLAKE_UM)) * 1e-6
    (qi, dge_i), (qs, dge_s) = drivers_read(out)
    assert qi * extinction(dge_i) == pytest.approx(np.tile(5e-5 * AREA / solid_i, (2, 1)), rel=0.02)
    assert qs * extinction(dge_s) == pytest.approx(np.tile(2e-4 * AREA / solid_s, (2, 1)), rel=0.03)
    (qi, dge_i), (qs, dge_s) = drivers_read(given)
    assert np.all(qi * extinction(dge_i) > 1.3 * 5e-5 * AREA / solid_i)
    wrong = (qs * extinction(dge_s))[0] / (2e-4 * AREA / solid_s)
    assert np.abs(np.log(wrong)).max() > np.log(1.5)
    for name in ("p3d", "t3d", "dz8w", "pi3d", "qv3d", "qc3d", "cldfra3d"):
        assert np.array_equal(out[name], given[name]), name


def test_droplets_and_layers_without_a_size(convert):
    given = sounding([210.0, 240.0, 270.0], 1e-5, 1e-5, [2.49, 20.0, 60.0], 4.99, 9.99)
    wsm, thompson = (convert(ice_size.ROWS[s], given, False) for s in ("mp_wsm6", "mp_thompson"))
    assert thompson["re_cloud"] == pytest.approx(given["re_cloud"])
    assert wsm["re_cloud"][0] * 1e6 == pytest.approx([2.49, 20.0 / 6 ** (1 / 3), 60.0 / 6 ** (1 / 3)], rel=1e-5)
    # The wrapper's temperature table (its 75th value from 254 K up) in Dge, as its scheme-less branch gives it
    # (module_ra_rrtmg_lw.F:12079-12087).
    from woof.core.rrtmg_legacy_prep import _RETAB
    want = 1.0315 * np.array([_RETAB[min(int(t - 179.0), 75) - 1] for t in (210.0, 240.0, 270.0)])
    assert thompson["re_ice"][0] * 1e6 == pytest.approx(want, rel=1e-5)
    # The background of the first call, before any microphysics: flakes, not dust of 10 um.
    for out in (wsm, thompson):
        assert out["re_snow"][0] * 1e6 == pytest.approx(ice_size.DGE_PER_RADIUS * ice_size.FLAKE_UM, rel=1e-5)
    # NSSL writes 10.01 um where it has no ice: cloud ice there is the boundary layer's and takes the temperature's size.
    nssl = convert(ice_size.ROWS["mp_nssl2m"], sounding([270.0], 1e-5, 0.0, 2.51, 10.01, 25.0), False)
    assert nssl["re_ice"][0] * 1e6 == pytest.approx(want[2:], rel=1e-5)


def test_the_rows_are_arwens():
    engine = pytest.importorskip("woof.core.ice_size")
    assert ice_size.DGE_PER_RADIUS == pytest.approx(engine.DGE_PER_RADIUS)
    for scheme, mp_physics in (("mp_thompson", 8), ("mp_thompson_aerosols", 28), ("mp_tempo", 900), ("mp_wsm6", 6),
                               ("mp_nssl2m", 18)):
        mine, theirs = ice_size.ROWS[scheme], engine.row(mp_physics)
        assert (mine.droplet, mine.ice) == pytest.approx((theirs.droplet, theirs.ice.factor)), scheme
        if mine.snow:
            assert mine.snow == pytest.approx(theirs.snow.factor) and theirs.snow.power == 1.0
        else:
            assert ice_size.FLAKE_UM == pytest.approx(theirs.snow.factor) and theirs.snow.power == 0.0


def test_both_routes_ask_for_it_by_default_and_exact_mode_does_not():
    options = {"config_microp_scheme": "mp_thompson", "config_microp_re": True}
    for finding in (ice_size.FINDING, ice_size.FORK_LONGWAVE, ice_size.FORK_SHORTWAVE):
        assert ice_size.active(SimpleNamespace(corrections=(finding,), options=options), finding) == ice_size.THOMPSON
        assert ice_size.active(SimpleNamespace(corrections=(), options=options), finding) is None
        # The scheme's radii are not read: RRTMG sizes ice by temperature, already in its table's size.
        off = dict(options, config_microp_re=False)
        assert ice_size.active(SimpleNamespace(corrections=(finding,), options=off), finding) is None
    assert ice_size.FINDING in lw.CORRECTIONS and ice_size.FINDING in sw.CORRECTIONS
    assert ice_size.FORK_LONGWAVE in radiation_rrfs.LONGWAVE_CORRECTIONS
    assert ice_size.FORK_SHORTWAVE in radiation_rrfs.SHORTWAVE_CORRECTIONS
    table = json.loads(resources.files("woof.hex").joinpath("data/profiles/mpas-physics-suites.v1.json").read_text())
    for block, long, short in (("mpasphys_v842", "RP17", "RP17"), ("mpasphys_rrfs", "LW2", "SW4"),
                               ("mpasphys_rrfs_44c0849", "LW2", "SW4")):
        slots = table[block]["slots"]
        assert long in slots["radiation_lw"]["cuda_entries"]["rrtmg_lw"]["corrections"], block
        assert short in slots["radiation_sw"]["cuda_entries"]["rrtmg_sw"]["corrections"], block

    from woof.hex.mpasphys.driver_v842 import resolve_namelist
    suite = "&physics\nconfig_physics_suite='convection_permitting'\n{}/"
    for text, wanted in (("config_microp_re=.true.\n", True), ("", False)):
        run = resolve_namelist(suite.format(text), physics_mode="correct", default_backend="hex-cuda")
        assert (ice_size.FINDING in run.corrections) == wanted
    exact = resolve_namelist(suite.format("config_microp_re=.true.\n"), physics_mode="exact", default_backend="hex-cuda")
    assert not exact.corrections


@pytest.mark.gpu
def test_the_real_solvers_answer_it():
    """An ice cloud over a summer column: the ground gets more sun and space more heat, by what the area says."""
    cp = pytest.importorskip("cupy")
    import test_co2_for_the_date as every
    from radiation_table_files import longwave, shortwave
    longwave_pair, shortwave_pair = longwave(), shortwave()
    if not (longwave_pair and shortwave_pair):
        pytest.skip("the RRTMG tables of the physics resources are not on this machine")
    model, pw, tw, surface = every.column()
    cloud = (model["p3d"] > 2.5e4) & (model["p3d"] < 4.0e4)
    model.update(qi3d=np.where(cloud, 5e-5, 0.0), cldfra3d=np.where(cloud, 1.0, 0.0), re_ice=np.where(cloud, 4e-5, 4.99e-6),
                 re_snow=np.full_like(model["p3d"], 9.99e-6))
    row = lambda values: cp.asarray(np.asarray(values, F)[None])
    controls = dict(icloud=1, cldovrlp=2, idcor=0, julday=180, has_reqc=1, has_reqi=1, has_reqs=1, o3input=0)
    tables = lw.load_tables_device(longwave_pair[0], decoder=longwave_pair[1])
    fields = cp.stack([row(model[n]) for n in lw.MODEL_FIELDS], 1)
    kept = fields.copy()
    olr = {}
    for sizes in (None, ice_size.THOMPSON):
        out = lw.rrtmg_lwrad_device(fields, cp.stack([row(pw), row(tw)], 1), row([surface[n] for n in lw.SURFACE_FIELDS]),
                                    tables, **controls, cloud_sizes=sizes)
        olr[sizes is not None] = float(out["olr"][0])
    assert bool((fields == kept).all())                    # the caller's sounding is not touched
    with tempfile.TemporaryDirectory() as folder:
        engine = sw.MPASShortwave.from_mpas_data(shortwave_pair[0], decoder=shortwave_pair[1],
                                                 decoded_directory=Path(folder) / "decoded")
        sun = {on: float(engine.rrtmg_swrad(
            {n: row(model[n]) for n in sw.FIELD_NAMES}, {n: cp.full(1, surface[n], cp.float32) for n in sw.SURFACE_NAMES},
            row(pw), row(tw), xtime=0.0, gmt=12.0, radt=0.0, degrad=F(np.pi / 180), declin=F(0.4), solcon=F(1361.0),
            pin=cp.zeros(2, "f"), o3clim=cp.zeros((1, 2), "f"), **controls,
            cloud_sizes=ice_size.THOMPSON if on else None)["swdnb"][0]) for on in (False, True)}
    print("outgoing longwave", olr, "sunshine", sun)
    assert 5.0 < olr[True] - olr[False] < 60.0
    assert 20.0 < sun[True] - sun[False] < 200.0
