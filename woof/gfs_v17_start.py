"""gfs_v17 start door, engine side: the GFS v17 initial state and fixed fields on an MPAS mesh.

Experimental, opt-in: only the ``gfs_v17`` suite calls it.  No other suite reads a field it writes, so every other
start is unchanged.

What it does, on the card (``woof/core/kernels/gfs_v17_start.cu``):

* every surface field GFS v17 carries, from the public GFS surface analysis (``gfs.tHHz.sfcanl.nc``, C768 Gaussian):
  NSST (tref, z_c, c_0, c_d, w_0, w_d, xt, xs, xu, xv, xz, xtts, xzts, d_conv, dt_cool, qrain; ifd and zm cold),
  sea ice (fice, hice, tisfc, the two ice-layer temperatures), snow (weasd, snowd), soil (stc, smc, slc on GFS's four
  layers, tg3), the land, soil and vegetation data GFS's fix files put on its grid (vtype IGBP, stype STATSGO, slope
  type, vfrac, shdmin, shdmax, snoalb, the four albedo climatologies, facsf, facwf), roughness per surface, canopy
  water, the surface diagnostics a cold start reads (f10m, ffmm, ffhh, uustar, t2m, q2m, tprcp, srflag);
* remapped surface-type aware (masked bilinear, then nearest same-type point), categorical fields by nearest
  same-type point;
* prognostic ozone o3mr on the MPAS layers from the analysis O3MR on its 41 isobaric levels (0.01 to 1000 hPa),
  bilinear on the 0.25 degree grid then linear in ln p;
* the Noah-MP prognostic state by the GFS cold start (ccpp-physics GFS_phys_time_vary.fv3.F90, ``noahmp_init``),
  because the 2024 operational analysis (GFS v16, Noah) carries no Noah-MP state.

Data handling is on the card (CuPy RawModule) and in the engine's Rust decoder (``met_intermediate``); this module
only orchestrates and writes the fields.
"""
from __future__ import annotations

import json
import re
import struct
import subprocess
import time
from pathlib import Path

import numpy as np

KERNELS = Path(__file__).resolve().parent / "core" / "kernels" / "gfs_v17_start.cu"
MIN_SEAICE = 0.15          # GFS v17's min_seaice (global-workflow be3c205 dev/parm/config/gfs/config.fcst.j2:277)
CON_T0C = 273.15           # physcons con_t0c
ZS = (-0.1, -0.4, -1.0, -2.0)   # GFS four-layer soil interfaces (lsoil_lsm 4)
DZS = (0.1, 0.3, 0.6, 1.0)

SEA, LAND, ICE = 1, 2, 4    # source class bits (1 << slmsk)

# (output name, sfcanl variable, class) ; class: land / water (sea or ice) / sea / ice / own (the cell's own type) / any
SURFACE_ROWS = (
    # NSST (nstf_name 2,1,0,0,0; nst_anl true)
    ("gfs_tref", "tref", "water"), ("gfs_z_c", "zc", "water"), ("gfs_c_0", "c0", "water"), ("gfs_c_d", "cd", "water"),
    ("gfs_w_0", "w0", "water"), ("gfs_w_d", "wd", "water"), ("gfs_xt", "xt", "water"), ("gfs_xs", "xs", "water"),
    ("gfs_xu", "xu", "water"), ("gfs_xv", "xv", "water"), ("gfs_xz", "xz", "water"), ("gfs_xtts", "xtts", "water"),
    ("gfs_xzts", "xzts", "water"), ("gfs_d_conv", "dconv", "water"), ("gfs_dt_cool", "dtcool", "water"),
    ("gfs_qrain", "qrain", "water"),
    # sea ice
    ("gfs_fice", "icec", "water"), ("gfs_hice", "icetk", "ice"), ("gfs_tisfc", "tisfc", "ice"),
    ("gfs_tiice1", "soilt1", "ice"), ("gfs_tiice2", "soilt2", "ice"),
    # surface temperature per surface
    ("gfs_tsfco", "tmpsfc", "sea"), ("gfs_tsfcl", "tmpsfc", "land"), ("gfs_tsfc", "tmpsfc", "own"),
    # roughness per surface (sfcanl sfcr, as GFS writes it)
    ("gfs_zorlw", "sfcr", "sea"), ("gfs_zorll", "sfcr", "land"), ("gfs_zorli", "sfcr", "ice"),
    # snow on the cell's own surface
    ("gfs_weasd", "weasd", "own"), ("gfs_snowd", "snod", "own"),
    # soil (land)
    ("gfs_stc1", "soilt1", "land"), ("gfs_stc2", "soilt2", "land"), ("gfs_stc3", "soilt3", "land"),
    ("gfs_stc4", "soilt4", "land"),
    ("gfs_smc1", "soilw1", "land"), ("gfs_smc2", "soilw2", "land"), ("gfs_smc3", "soilw3", "land"),
    ("gfs_smc4", "soilw4", "land"),
    ("gfs_slc1", "soill1", "land"), ("gfs_slc2", "soill2", "land"), ("gfs_slc3", "soill3", "land"),
    ("gfs_slc4", "soill4", "land"),
    ("gfs_tg3", "tg3", "land"), ("gfs_canopy", "cnwat", "land"),
    # fixed land, vegetation and albedo fields as GFS's fix files put them on its grid
    ("gfs_vfrac", "veg", "land"), ("gfs_shdmin", "shdmin", "land"), ("gfs_shdmax", "shdmax", "land"),
    ("gfs_snoalb", "snoalb", "land"),
    ("gfs_alvsf", "alvsf", "own"), ("gfs_alvwf", "alvwf", "own"), ("gfs_alnsf", "alnsf", "own"),
    ("gfs_alnwf", "alnwf", "own"), ("gfs_facsf", "facsf", "own"), ("gfs_facwf", "facwf", "own"),
    # surface diagnostics a cold start reads
    ("gfs_f10m", "f10m", "own"), ("gfs_ffmm", "ffmm", "own"), ("gfs_ffhh", "ffhh", "own"),
    ("gfs_uustar", "fricv", "own"), ("gfs_t2m", "tmp2m", "own"), ("gfs_q2m", "spfh2m", "own"),
    ("gfs_tprcp", "tprcp", "own"), ("gfs_srflag", "crain", "own"),
    ("gfs_orog", "orog", "any"),
)
CATEGORICAL_ROWS = (("gfs_vtype", "vtype", "land"), ("gfs_stype", "sotyp", "land"), ("gfs_slope", "sltyp", "land"))

# (mesh statistics name, GFS name): MPAS PR #1408 statistics (<mesh>.gwd-kim2026.nc: var2d con oa ol elvmax) are GFS's
# hprime(1..10,14); the GSL generator's ls/ss sets (<mesh>.ugwp_oro_data.nc) are drag_suite's *_ls / *ss inputs.
OROGRAPHY_ROWS = (("var2d", "gfs_hprime"), ("con", "gfs_oc"),
                  ("oa1", "gfs_oa1"), ("oa2", "gfs_oa2"), ("oa3", "gfs_oa3"), ("oa4", "gfs_oa4"),
                  ("ol1", "gfs_clx1"), ("ol2", "gfs_clx2"), ("ol3", "gfs_clx3"), ("ol4", "gfs_clx4"),
                  ("elvmax", "gfs_elvmax"),
                  ("var2dls", "gfs_var_ls"), ("conls", "gfs_oc1_ls"), ("oa1ls", "gfs_oa1_ls"), ("oa2ls", "gfs_oa2_ls"),
                  ("oa3ls", "gfs_oa3_ls"), ("oa4ls", "gfs_oa4_ls"), ("ol1ls", "gfs_ol1_ls"), ("ol2ls", "gfs_ol2_ls"),
                  ("ol3ls", "gfs_ol3_ls"), ("ol4ls", "gfs_ol4_ls"),
                  ("var2dss", "gfs_varss"), ("conss", "gfs_oc1ss"), ("oa1ss", "gfs_oa1ss"), ("oa2ss", "gfs_oa2ss"),
                  ("oa3ss", "gfs_oa3ss"), ("oa4ss", "gfs_oa4ss"), ("ol1ss", "gfs_ol1ss"), ("ol2ss", "gfs_ol2ss"),
                  ("ol3ss", "gfs_ol3ss"), ("ol4ss", "gfs_ol4ss"))

NOAHMP_SCALARS = ("tvxy", "tgxy", "tahxy", "canicexy", "canliqxy", "eahxy", "cmxy", "chxy", "fwetxy", "sneqvoxy",
                  "alboldxy", "qsnowxy", "wslakexy", "taussxy", "waxy", "wtxy", "zwtxy", "xlaixy", "xsaixy",
                  "lfmassxy", "stmassxy", "rtmassxy", "woodxy", "stblcpxy", "fastcpxy", "smcwtdxy", "deeprechxy",
                  "rechxy", "snowxy")
NOAHMP_LAYERED = (("snicexy", 3), ("snliqxy", 3), ("tsnoxy", 3), ("smoiseq", 4), ("zsnsoxy", 7))

O3_VTABLE = ("GRIB1| Level| From |  To  | metgrid  | metgrid | metgrid                                 |GRIB2|GRIB2|GRIB2|GRIB2|\n"
             "Param| Type |Level1|Level2| Name     | Units   | Description                             |Discp|Catgy|Param|Level|\n"
             "-----+------+------+------+----------+---------+-----------------------------------------+-----------------------+\n"
             " 154 | 100  |   *  |      | O3MR     | kg kg-1 | Ozone mixing ratio                      |  0  | 14  | 192 | 100 |\n"
             "-----+------+------+------+----------+---------+-----------------------------------------+-----------------------+\n")


def _module(precision="double"):
    import cupy as cp
    src = KERNELS.read_text(encoding="utf-8")
    real = "double" if precision == "double" else "float"
    # strict numerics: no fused multiply-add, so the double path rounds as the -ffp-contract=off Fortran does
    opts = (f"-DGFS_V17_START_REAL={real}", "--fmad=false") if precision == "double" else (f"-DGFS_V17_START_REAL={real}",)
    from woof.certify.kernel_manifest import record_module
    _mod = cp.RawModule(code=src, options=opts)
    record_module('gfs_v17:gfs_v17_start:_module', source=src, options=opts, module=_mod)
    return _mod


# ------------------------------------------------------------------------------------------------ noahmptable.tbl
def read_noahmp_table(path):
    """The values the cold start reads, from noahmptable.tbl's MODIS (IGBP) and STATSGO groups, as noahmp_tables reads them."""
    text = Path(path).read_text()
    groups = {}
    for m in re.finditer(r"&(\w+)(.*?)\n\s*/", text, re.S):
        body = "\n".join(line.split("!")[0] for line in m.group(2).splitlines())
        vals = {}
        for km in re.finditer(r"([A-Za-z_][\w]*)\s*=\s*(.*?)(?=(?:[A-Za-z_][\w]*\s*=)|\Z)", body, re.S):
            raw = [t for t in re.split(r"[,\s]+", km.group(2).strip()) if t]
            out = []
            for t in raw:
                if "*" in t and not t.startswith("'"):
                    k, v = t.split("*", 1)
                    out.extend([v] * int(k))
                else:
                    out.append(t)
            vals[km.group(1).upper()] = out
        groups[m.group(1).lower()] = vals
    veg = groups["noahmp_modis_parameters"]
    cat = groups.get("noahmp_modis_veg_categories", {})
    soil = groups["noahmp_soil_stas_parameters"]
    mvt = 30
    num = lambda xs: np.array([float(x.replace("d", "e").replace("D", "e")) for x in xs], dtype=np.float64)
    nveg = int(float(cat.get("NVEG", veg.get("NVEG", ["20"]))[0]))
    laim = np.zeros((12, mvt))
    for i, mon in enumerate(("JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC")):
        laim[i, :nveg] = num(veg["LAI_" + mon])[:nveg]
    sla = np.zeros(mvt); sla[:nveg] = num(veg["SLA"])[:nveg]
    flags = {k: int(float(veg[k.upper()][0])) for k in ("isurban", "iswater", "isbarren", "isice")}
    soilv = {k: num(soil[k]) for k in ("BB", "MAXSMC", "WLTSMC", "SATDW", "SATDK", "SATPSI")}
    return {"mvt": mvt, "nveg": nveg, "laim": laim, "sla": sla, **flags,
            "bexp": soilv["BB"], "smcmax": soilv["MAXSMC"], "smcwlt": soilv["WLTSMC"],
            "dwsat": soilv["SATDW"], "dksat": soilv["SATDK"], "psisat": soilv["SATPSI"]}


# ------------------------------------------------------------------------------------------------ Noah-MP cold start
def noahmp_cold_start(inputs, table, month, precision="double"):
    """GPU Noah-MP cold start.  ``inputs``: dict of numpy arrays landfrac, tsfcl, snowd, canopy, weasd, vtype, stype,
    tg3 (n,), stc, smc, slc (4, n).  Returns a dict of numpy outputs (layered ones as (layers, n)); stc/smc/slc and
    weasd come back as the block leaves them."""
    import cupy as cp
    dt = np.float64 if precision == "double" else np.float32
    mod = _module(precision)
    k = mod.get_function("noahmp_cold_start")
    n = int(inputs["landfrac"].shape[0])
    d = lambda a: cp.asarray(np.ascontiguousarray(a, dtype=dt))
    di = lambda a: cp.asarray(np.ascontiguousarray(a, dtype=np.int32))
    io = {name: d(inputs[name]) for name in ("stc", "smc", "slc", "weasd")}
    outs = {name: cp.empty(n, dtype=dt) for name in NOAHMP_SCALARS}
    lay = {name: cp.empty((m, n), dtype=dt) for name, m in NOAHMP_LAYERED}
    err = cp.zeros(1, dtype=np.int32)
    args = [np.int32(n), np.int32(month), np.int32(table["mvt"]), dt(CON_T0C),
            np.int32(table["isbarren"]), np.int32(table["isice"]), np.int32(table["isurban"]), np.int32(table["iswater"]),
            d(table["laim"]), d(table["sla"]), d(table["bexp"]), d(table["smcmax"]), d(table["smcwlt"]),
            d(table["dwsat"]), d(table["dksat"]), d(table["psisat"]), d(ZS), d(DZS),
            d(inputs["landfrac"]), d(inputs["tsfcl"]), d(inputs["snowd"]), d(inputs["canopy"]), io["weasd"],
            di(inputs["vtype"]), di(inputs["stype"]), d(inputs["tg3"]), io["stc"], io["smc"], io["slc"]]
    args += [outs[name] for name in NOAHMP_SCALARS[:-1]]
    args += [outs["snowxy"]] + [lay[name] for name, _ in NOAHMP_LAYERED] + [err]
    block = 128
    k(((n + block - 1) // block,), (block,), tuple(args))
    cp.cuda.Stream.null.synchronize()
    result = {name: cp.asnumpy(v) for name, v in outs.items()}
    result.update({name: cp.asnumpy(v) for name, v in lay.items()})
    result.update({name: cp.asnumpy(v) for name, v in io.items()})
    result["errflg"] = int(err.get()[0])
    return result


# ------------------------------------------------------------------------------------------------ WPS intermediate
def read_wps_intermediate(path, field):
    """(levels Pa, slabs (nlev, ny, nx) float32, lat0, dlat, lon0, dlon) of one field of a WPS intermediate file."""
    raw = Path(path).read_bytes()
    pos, end = 0, len(raw)
    endian = ">" if struct.unpack(">i", raw[:4])[0] == 4 else "<"

    def record():
        nonlocal pos
        (size,) = struct.unpack(endian + "i", raw[pos:pos + 4])
        body = raw[pos + 4:pos + 4 + size]
        pos += size + 8
        return body

    levels, slabs, geo = [], [], None
    while pos < end:
        record()  # version
        h = record()
        name = h[24 + 4 + 32:24 + 4 + 32 + 9].decode().strip()
        xlvl = struct.unpack(endian + "f", h[24 + 4 + 32 + 9 + 25 + 46:24 + 4 + 32 + 9 + 25 + 46 + 4])[0]
        nx, ny, iproj = struct.unpack(endian + "3i", h[-12:])
        p = record()
        record()  # is_wind_grid_rel
        data = record()
        if name != field:
            continue
        if iproj != 0:
            raise ValueError(f"{path}: {field} is on projection {iproj}; the start door reads the lat-lon GFS grid")
        lat0, lon0, dlat, dlon = struct.unpack(endian + "4f", p[8:24])
        geo = (float(lat0), float(dlat), float(lon0), float(dlon), nx, ny)
        levels.append(float(xlvl))
        slabs.append(np.frombuffer(data, dtype=endian + "f4").reshape(ny, nx).astype(np.float32))
    if not levels:
        raise ValueError(f"{path} holds no {field}")
    order = np.argsort(levels)[::-1]
    return np.array(levels)[order], np.stack([slabs[i] for i in order]), geo


def decode_ozone(grib, workdir, met_intermediate, date):
    """O3MR of a GFS pgrb2 analysis through the engine's Rust decoder (WPS intermediate)."""
    workdir = Path(workdir); workdir.mkdir(parents=True, exist_ok=True)
    vt = workdir / "Vtable.GFS-O3MR"
    vt.write_text(O3_VTABLE)
    out = workdir / f"O3:{date[:13]}"
    if out.exists():
        out.unlink()
    subprocess.run([str(met_intermediate), "--vtable", str(vt), "--date", date, "--map-source", "ncep-gfs",
                    "--out", str(out), str(grib)], check=True, capture_output=True, text=True)
    return out


# ------------------------------------------------------------------------------------------------ fix-file tiles
def remap_tiles_categorical(files, var, lat, lon, is_land, dres=0.1, maxr=512):
    """A categorical GFS fix field on its cubed-sphere tiles (``geolat``/``geolon`` beside ``var``, missing <= 0) to
    the mesh's land cells: the tiles' points binned on the card onto a ``dres`` raster, then the nearest bin with a
    value (land) for every land cell.  Water cells get 0.  Returns (values (n,), cells that found none)."""
    import cupy as cp
    from netCDF4 import Dataset
    plat, plon, pval = [], [], []
    for path in sorted(files):
        with Dataset(path) as d:
            d.set_auto_mask(False)
            plat.append(np.asarray(d["geolat"][:], np.float32).ravel())
            plon.append(np.asarray(d["geolon"][:], np.float32).ravel())
            v = d[var]
            pval.append(np.asarray(v[0] if v.ndim == 3 else v[:], np.float32).ravel())
    plat, plon, pval = (np.concatenate(x) for x in (plat, plon, pval))
    mod = _module("double")
    nx, ny = int(round(360.0 / dres)), int(round(180.0 / dres))
    grid = cp.zeros(nx * ny, dtype=cp.float64)
    gtype = cp.full(nx * ny, SEA, dtype=cp.uint8)
    block = 256
    # deterministic binning: the last tile point of a bin wins (raster_points let the GPU's write order decide)
    winner = cp.full(nx * ny, -1, dtype=cp.int32)
    g_pval = cp.asarray(pval)
    mod.get_function("raster_points_winner")(((plat.size + block - 1) // block,), (block,),
        (np.int32(plat.size), cp.asarray(plat), cp.asarray(plon), g_pval, np.int32(nx), np.int32(ny),
         np.float64(dres), winner))
    mod.get_function("raster_points_fill")(((nx * ny + block - 1) // block,), (block,),
        (np.int32(nx * ny), winner, g_pval, grid, gtype))
    slat = cp.asarray(-90.0 + dres * (np.arange(ny) + 0.5))
    n = lat.size
    out = cp.empty((1, n), dtype=cp.float64)
    how = cp.empty(n, dtype=cp.int32)
    want = cp.full(n, LAND, dtype=cp.uint8)
    mod.get_function("remap_gauss_masked")(((n + block - 1) // block,), (block,),
        (np.int32(n), cp.asarray(lat), cp.asarray(lon), want, np.int32(nx), np.int32(ny), slat,
         np.float64(dres / 2), np.float64(dres), gtype, np.int32(1), grid, np.int32(1), np.int32(maxr), out, how))
    values = np.where(is_land, np.rint(np.nan_to_num(cp.asnumpy(out[0]), nan=0.0)), 0.0)
    return values, int(((cp.asnumpy(how) == 2) & is_land).sum())


# ------------------------------------------------------------------------------------------------ the door
def build_start(init, sfcanl, ozone_met, out, month, *, precision="double", table=None, orography=(),
                soil_color_tiles=(), log=print):
    """Write every gfs_v17 start and fixed field into ``out`` (a copy of the hex init with the mesh).  Returns the receipt."""
    import cupy as cp
    from netCDF4 import Dataset
    times = {}
    t0 = time.perf_counter()
    mod = _module("double")
    remap = mod.get_function("remap_gauss_masked")
    with Dataset(init) as ds:
        lat = np.asarray(ds["latCell"][:], dtype=np.float64)
        lon = np.asarray(ds["lonCell"][:], dtype=np.float64)
        landmask = np.asarray(ds["landmask"][:]).astype(np.int32)
        rho = np.asarray(ds["rho"][0], dtype=np.float64)
        theta = np.asarray(ds["theta"][0], dtype=np.float64)
        qv = np.asarray(ds["qv"][0], dtype=np.float64)
    n = lat.size
    nlev = rho.shape[1]
    times["read_mesh_s"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    with Dataset(sfcanl) as s:
        slat = np.asarray(s["grid_yt"][:], dtype=np.float64)
        slon = np.asarray(s["grid_xt"][:], dtype=np.float64)
        if np.ndim(s["lat"]) == 2 and abs(slat[0]) < 2 and slat.size > 1 and np.all(np.diff(slat) == 1):
            slat = np.asarray(s["lat"][:, 0], dtype=np.float64)
            slon = np.asarray(s["lon"][0, :], dtype=np.float64)
        names = sorted({row[1] for row in SURFACE_ROWS + CATEGORICAL_ROWS} | {"land"})
        # missing points (masked, NaN or the 9.99e20-class fill) become NaN and never feed a cell: THE BREAKAGE THIS
        # PREVENTS (15 km, 1 Dec): a land cell whose nearest land point had a fill vegetation type cast it to an int
        # index far outside the Noah-MP tables and the cold start read out of bounds (cudaErrorIllegalAddress)
        fields = {}
        for v in names:
            raw = np.ma.masked_invalid(np.ma.asarray(s[v][0] if s[v].ndim == 3 else s[v][:]).astype(np.float64))
            raw = np.ma.masked_where(np.abs(raw.filled(0.0)) > 1e19, raw)
            fields[v] = raw.filled(np.nan)
        units = {v: getattr(s[v], "units", "") for v in names}
    ny, nx = fields["land"].shape
    dlon = 360.0 / nx
    stype = (1 << np.clip(np.rint(np.nan_to_num(fields["land"], nan=0.0)), 0, 2).astype(np.uint8)).astype(np.uint8)
    times["read_sfcanl_s"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    g_lat, g_lon = cp.asarray(lat), cp.asarray(lon)
    g_slat = cp.asarray(slat)
    g_stype = cp.asarray(stype.ravel())
    block = 256
    grid = ((n + block - 1) // block,)

    # the nearest same-type search is not bounded: a mesh land cell on an island GFS's C768 mask leaves as sea
    # (15 km, Tahiti: the nearest GFS land point is 30.6 degrees away) takes the nearest GFS land point there is,
    # as every other land cell does, instead of no value (THE BREAKAGE: three NaN land cells at 15 km)
    def run(names, want, categorical=False):
        stack = np.stack([fields[v] for v in names]).reshape(len(names), -1)
        valid = np.isfinite(stack).all(axis=0)
        if categorical:
            valid &= (stack > 0).all(axis=0)
        g_type = cp.asarray(np.where(valid, stype.ravel(), 0).astype(np.uint8))
        src = cp.asarray(np.where(valid, stack, 0.0))
        o = cp.empty((len(names), n), dtype=cp.float64)
        how = cp.empty(n, dtype=cp.int32)
        remap(grid, (block,), (np.int32(n), g_lat, g_lon, want, np.int32(nx), np.int32(ny), g_slat,
                               np.float64(slon[0]), np.float64(dlon), g_type, np.int32(len(names)), src,
                               np.int32(1 if categorical else 0), np.int32(max(nx, ny)), o, how))
        return o, how

    is_land = landmask == 1
    # first pass: ice concentration over water decides which water cells are ice-covered
    want_water = cp.asarray(np.where(is_land, LAND, SEA | ICE).astype(np.uint8))
    fice_o, _ = run(["icec"], want_water)
    fice = cp.asnumpy(fice_o[0])
    fice = np.where(is_land, 0.0, fice)
    is_ice = (~is_land) & (fice >= MIN_SEAICE)
    fice = np.where(fice >= MIN_SEAICE, fice, 0.0)
    slmsk = np.where(is_land, 1, np.where(is_ice, 2, 0)).astype(np.int32)
    own = np.where(is_land, LAND, np.where(is_ice, ICE, SEA)).astype(np.uint8)
    wants = {"land": np.full(n, LAND, np.uint8), "water": np.full(n, SEA | ICE, np.uint8),
             "sea": np.full(n, SEA, np.uint8), "ice": np.full(n, ICE, np.uint8), "own": own,
             "any": np.full(n, SEA | LAND | ICE, np.uint8)}
    out_fields, how_counts = {}, {}
    for cls in ("land", "water", "sea", "ice", "own", "any"):
        rows = [r for r in SURFACE_ROWS if r[2] == cls]
        if not rows:
            continue
        o, how = run([r[1] for r in rows], cp.asarray(wants[cls]))
        o = cp.asnumpy(o)
        h = cp.asnumpy(how)
        how_counts[cls] = {"bilinear": int((h == 0).sum()), "nearest": int((h == 1).sum()), "none": int((h == 2).sum())}
        for i, r in enumerate(rows):
            out_fields[r[0]] = o[i]
    # each category from the nearest land point where that category itself is valid
    for r in CATEGORICAL_ROWS:
        o, how = run([r[1]], cp.asarray(wants["land"]), categorical=True)
        out_fields[r[0]] = np.rint(cp.asnumpy(o)[0])
        how_counts["categorical_" + r[1]] = {"nearest": int((cp.asnumpy(how) == 1).sum()),
                                             "none": int(((cp.asnumpy(how) == 2) & is_land).sum())}
    cp.cuda.Stream.null.synchronize()
    times["remap_surface_gpu_s"] = time.perf_counter() - t0

    # surface-type consistency: fields of a surface the cell does not have take GFS's values for absence
    out_fields["gfs_fice"] = fice
    out_fields["gfs_slmsk"] = slmsk.astype(np.float64)
    out_fields["gfs_landfrac"] = is_land.astype(np.float64)
    out_fields["gfs_lakefrac"] = np.zeros(n)
    for name in ("gfs_hice", "gfs_tisfc", "gfs_tiice1", "gfs_tiice2", "gfs_zorli"):
        out_fields[name] = np.where(is_ice, out_fields[name], 0.0)
    out_fields["gfs_tisfc"] = np.where(is_ice, out_fields["gfs_tisfc"], out_fields["gfs_tsfco"])
    for name in [r[0] for r in SURFACE_ROWS if r[2] == "land"] + [r[0] for r in CATEGORICAL_ROWS]:
        if name in ("gfs_tsfcl",):
            continue
        out_fields[name] = np.where(is_land, out_fields[name], 0.0)
    out_fields["gfs_tsfcl"] = np.where(is_land, out_fields["gfs_tsfcl"], out_fields["gfs_tsfc"])
    out_fields["gfs_tg3"] = np.where(is_land, out_fields["gfs_tg3"], out_fields["gfs_tsfc"])
    for name in [r[0] for r in SURFACE_ROWS if r[2] in ("water", "sea")]:
        if name == "gfs_fice":
            continue
        out_fields[name] = np.where(is_land, 0.0, out_fields[name])
    out_fields["gfs_tref"] = np.where(is_land, out_fields["gfs_tsfc"], out_fields["gfs_tref"])
    out_fields["gfs_tsfco"] = np.where(is_land, out_fields["gfs_tsfc"], out_fields["gfs_tsfco"])
    if soil_color_tiles:
        t0 = time.perf_counter()
        out_fields["gfs_scolor"], missing = remap_tiles_categorical(soil_color_tiles, "soil_color", lat, lon, is_land)
        how_counts["soil_color_land_cells_without_source"] = missing
        times["soil_color_gpu_s"] = time.perf_counter() - t0
    # GFS's own units for the state it reads: the gaussian sfcanl.nc writes snod in m and veg in %, while GFS's
    # snowd (snwdph, surface_snow_thickness_water_equivalent) is mm and vfrac is a fraction. THE BREAKAGE THIS
    # PREVENTS (60 km, 1 Dec, end-to-end comparison with the Fortran): snod handed on in m made noahmp_init's snd = snowd/1000 a thousand
    # times too thin, so all 2,134 snow-covered non-glacier land cells (median 28 mm SWE, 0.25 m deep) started with
    # no Noah-MP snow layer; veg in % put vfrac up to 99 on 36,003 of 46,469 land cells.
    if units.get("snod", "").strip().lower() in ("m", "meters", "metre", "metres", "meter"):
        out_fields["gfs_snowd"] = out_fields["gfs_snowd"] * 1000.0
        units["snod"] = "mm"
    if units.get("veg", "").strip() == "%" or np.nanmax(out_fields["gfs_vfrac"]) > 1.0:
        out_fields["gfs_vfrac"] = out_fields["gfs_vfrac"] / 100.0
        units["veg"] = "1"
    out_fields["gfs_ifd"] = np.zeros(n)        # NSST index of time integration: cold (absent from the analysis)
    out_fields["gfs_zm"] = np.zeros(n)         # NSST mixed-layer depth: cold (absent from the analysis)

    # Noah-MP cold start (land cells)
    t0 = time.perf_counter()
    table = table or {}
    nmp_in = {"landfrac": out_fields["gfs_landfrac"], "tsfcl": out_fields["gfs_tsfcl"],
              "snowd": np.where(is_land, out_fields["gfs_snowd"], 0.0),
              "canopy": out_fields["gfs_canopy"], "weasd": np.where(is_land, out_fields["gfs_weasd"], 0.0),
              "vtype": out_fields["gfs_vtype"].astype(np.int32), "stype": out_fields["gfs_stype"].astype(np.int32),
              "tg3": out_fields["gfs_tg3"],
              "stc": np.stack([out_fields[f"gfs_stc{i}"] for i in range(1, 5)]),
              "smc": np.stack([out_fields[f"gfs_smc{i}"] for i in range(1, 5)]),
              "slc": np.stack([out_fields[f"gfs_slc{i}"] for i in range(1, 5)])}
    bad = is_land & ~((nmp_in["vtype"] >= 1) & (nmp_in["vtype"] <= table["nveg"])
                      & (nmp_in["stype"] >= 1) & (nmp_in["stype"] <= table["bexp"].size))
    if bad.any():
        # the cold start indexes the Noah-MP tables by these; out of range is an out-of-bounds read on the card
        idx = np.flatnonzero(bad)[:5]
        raise ValueError(f"{int(bad.sum())} land cells have no valid vegetation/soil type after the remap, e.g. "
                         + ", ".join(f"lat {np.degrees(lat[i]):.3f} lon {np.degrees(lon[i]):.3f} vtype "
                                     f"{nmp_in['vtype'][i]} stype {nmp_in['stype'][i]}" for i in idx)
                         + f" (remap {json.dumps({k: v for k, v in how_counts.items() if k.startswith('categorical')})})")
    nmp = noahmp_cold_start(nmp_in, table, month, precision=precision)
    if nmp["errflg"]:
        raise RuntimeError("Noah-MP cold start: snow-layer logic failed on a column (ccpp errflg 1)")
    times["noahmp_cold_start_gpu_s"] = time.perf_counter() - t0
    for i in range(4):
        out_fields[f"gfs_stc{i+1}"] = np.where(is_land, nmp["stc"][i], out_fields[f"gfs_stc{i+1}"])
        out_fields[f"gfs_smc{i+1}"] = np.where(is_land, nmp["smc"][i], out_fields[f"gfs_smc{i+1}"])
        out_fields[f"gfs_slc{i+1}"] = np.where(is_land, nmp["slc"][i], out_fields[f"gfs_slc{i+1}"])
    out_fields["gfs_weasd"] = np.where(is_land, nmp["weasd"], out_fields["gfs_weasd"])

    # ozone
    t0 = time.perf_counter()
    plev, slabs, (lat0, dlat, lon0, dlon_o, onx, ony) = read_wps_intermediate(ozone_met, "O3MR")
    times["read_ozone_s"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    bil = mod.get_function("remap_latlon_bilinear")
    prof = cp.empty((plev.size, n), dtype=cp.float64)
    bil(grid, (block,), (np.int32(n), g_lat, g_lon, np.int32(onx), np.int32(ony), np.float64(lat0), np.float64(dlat),
                         np.float64(lon0), np.float64(dlon_o), np.int32(plev.size), cp.asarray(slabs), prof))
    pmod = cp.empty((n, nlev), dtype=cp.float64)
    tot = n * nlev
    mod.get_function("mpas_layer_pressure")(((tot + block - 1) // block,), (block,),
        (np.int32(n), np.int32(nlev), cp.asarray(rho), cp.asarray(theta), cp.asarray(qv), pmod))
    o3 = cp.empty((n, nlev), dtype=cp.float64)
    mod.get_function("vinterp_logp")(((tot + block - 1) // block,), (block,),
        (np.int32(n), np.int32(plev.size), cp.asarray(plev), prof, np.int32(nlev), pmod, o3))
    o3 = cp.maximum(o3, 0.0)
    o3_host = cp.asnumpy(o3)
    cp.cuda.Stream.null.synchronize()
    times["ozone_gpu_s"] = time.perf_counter() - t0

    # write: a fresh file holding the init's variables and the new ones, every variable defined in one pass (adding
    # variables to a classic-format file one at a time moves its whole data section each time)
    t0 = time.perf_counter()
    new = []   # (name, dims, dtype, data, attrs)
    noahmp_about = "Noah-MP cold start, ccpp-physics GFS_phys_time_vary noahmp_init (9.99e20 off land)"
    for name, data in out_fields.items():
        src = next((r[1] for r in SURFACE_ROWS + CATEGORICAL_ROWS if r[0] == name), None)
        new.append((name, ("nCells",), "f8", data,
                    {"units": units.get(src, "") if src else "1",
                     "long_name": f"GFS v17 start: {src} of the GFS surface analysis on the MPAS mesh" if src
                     else "GFS v17 start (derived)"}))
    for name in NOAHMP_SCALARS:
        new.append(("gfs_" + name, ("nCells",), "f8", nmp[name], {"long_name": noahmp_about}))
    for name, m in NOAHMP_LAYERED:
        dim = {3: "gfs_nsnow", 4: "gfs_nsoil", 7: "gfs_nsnso"}[m]
        new.append(("gfs_" + name, ("nCells", dim), "f8", nmp[name].T, {"long_name": noahmp_about}))
    new.append(("o3mr", ("Time", "nCells", "nVertLevels"), "f4", o3_host[None].astype(np.float32),
                {"units": "kg kg-1", "long_name": "ozone mixing ratio from the GFS analysis O3MR (41 isobaric levels), "
                                                  "bilinear then linear in ln p"}))
    new.append(("sgs_tke", ("Time", "nCells", "nVertLevels"), "f4", np.zeros((1, n, nlev), np.float32),
                {"units": "m2 s-2", "long_name": "SA-TKE-EDMF subgrid TKE: zero at a cold start (absent from the analysis)"}))
    # orographic statistics the GFS v17 drag (ugwpv1_gsldrag, gwd_opt 2, GSL ls/bl + tofd) reads, under GFS names, from
    # the mesh's own statistics files (made from the 30 arc-second terrain on this mesh by the hex static step)
    oro_names = []
    for path in orography or ():
        with Dataset(path) as od:
            for src_name, gfs_name in OROGRAPHY_ROWS:
                if src_name in od.variables and gfs_name not in {item[0] for item in new}:
                    data = np.asarray(od[src_name][:], dtype=np.float64)
                    if data.shape != (n,):
                        raise ValueError(f"{path}: {src_name} has shape {data.shape}, the mesh has {n} cells")
                    new.append((gfs_name, ("nCells",), "f8", data,
                                {"long_name": f"GFS v17 drag input: {src_name} of {Path(path).name} (mesh statistics)"}))
                    oro_names.append(gfs_name)
    if oro_names:
        for gfs_name in ("gfs_theta", "gfs_gamma", "gfs_sigma"):
            new.append((gfs_name, ("nCells",), "f8", np.zeros(n),
                        {"long_name": "GFS hprime(11..13): passed to drag_suite_psl, not read by it at gwd_opt 2; zero"}))
            oro_names.append(gfs_name)
    new_names = {item[0] for item in new}
    # the start's own file, beside the unchanged init: only the gfs_v17 fields, on the init's mesh dimensions.
    # THE BREAKAGE A MERGED COPY CAUSED: rewriting the whole classic-format init through netCDF took 236 s at 60 km
    # on the box's NVMe (171 s on a test host) and would take about an hour at 15 km (28 GB), all of it holding a card.
    tmp = Path(str(out) + ".part")
    with Dataset(init) as src, Dataset(tmp, "w", format="NETCDF4") as dst:
        dst.set_fill_off()
        dst.setncattr("gfs_v17_start", "woof gfs_v17_start: experimental")
        dst.setncattr("init", str(init))
        for name in ("Time", "nCells", "nVertLevels"):
            dim = src.dimensions[name]
            dst.createDimension(name, None if dim.isunlimited() else len(dim))
        for name, size in (("gfs_nsnow", 3), ("gfs_nsnso", 7), ("gfs_nsoil", 4)):
            dst.createDimension(name, size)
        for name, dims, dtype, data, attrs in new:
            v = dst.createVariable(name, dtype, dims)
            v.setncatts(attrs)
            v[:] = data
    tmp.replace(out)
    times["write_s"] = time.perf_counter() - t0
    receipt = {"schema": "gpuwm.gfs-v17-start/v1", "init": str(init), "sfcanl": str(sfcanl), "ozone_met": str(ozone_met),
               "out": str(out), "cells": n, "levels": nlev, "month": month, "precision": precision,
               "remap": how_counts, "ice_cells": int(is_ice.sum()), "land_cells": int(is_land.sum()),
               "ozone_levels_pa": plev.tolist(), "stage_seconds": {k: round(v, 3) for k, v in times.items()},
               "orography": [str(p) for p in (orography or ())],
               "fields": sorted(list(out_fields) + ["gfs_" + x for x in NOAHMP_SCALARS]
                                + ["gfs_" + x for x, _ in NOAHMP_LAYERED] + ["o3mr", "sgs_tke"] + oro_names)}
    log(json.dumps({"gfs_v17_start_stage_seconds": receipt["stage_seconds"]}))
    return receipt


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="gfs_v17 start door (experimental): GFS v17 start and fixed fields on an MPAS init")
    ap.add_argument("--init", required=True, help="hex init (mesh, levels, state) the fields are added beside")
    ap.add_argument("--out", required=True, help="the gfs_v17 start file to write (every gfs_v17 field, on the init's mesh)")
    ap.add_argument("--sfcanl", required=True)
    ap.add_argument("--pgrb", help="GFS pgrb2 0.25 analysis holding O3MR")
    ap.add_argument("--ozone-met", help="already-decoded O3MR WPS intermediate")
    ap.add_argument("--met-intermediate", help="the engine's met_intermediate decoder")
    ap.add_argument("--date", required=True, help="YYYY-MM-DD_HH:MM:SS")
    ap.add_argument("--noahmp-table", required=True)
    ap.add_argument("--orography", action="append", default=[],
                    help="mesh orographic statistics file (<mesh>.gwd-kim2026.nc, <mesh>.ugwp_oro_data.nc); repeatable")
    ap.add_argument("--soil-color-tile", action="append", default=[],
                    help="GFS fix soil_color tile (C768.mx025.soil_color.tileN.nc); give all six")
    ap.add_argument("--precision", default="double", choices=("double", "float"))
    ap.add_argument("--receipt")
    a = ap.parse_args(argv)
    t0 = time.perf_counter()
    met = a.ozone_met
    if met is None:
        met = decode_ozone(a.pgrb, Path(a.out).parent / "gfs_v17_ozone", a.met_intermediate, a.date)
    decode_s = time.perf_counter() - t0
    receipt = build_start(a.init, a.sfcanl, met, a.out, int(a.date[5:7]), precision=a.precision,
                          table=read_noahmp_table(a.noahmp_table), orography=a.orography,
                          soil_color_tiles=a.soil_color_tile)
    receipt["stage_seconds"]["decode_ozone_rust_s"] = round(decode_s, 3)
    path = Path(a.receipt or (str(a.out) + ".gfs_v17_start.json"))
    path.write_text(json.dumps(receipt, indent=1) + "\n")
    print(path)


if __name__ == "__main__":
    main()
