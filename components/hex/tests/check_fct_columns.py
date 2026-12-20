"""Full-mesh horizontal FCT conservation check, no CUDA driver needed.

Compile the unhoisted device loops as serial C++ with single precision
operators. Use native high-order stencils, zero vertical flux and zero
external sources. Build a single horizontal transport from the supplied
wind and layer density. Stop before any specified-zone copyback. Report
subsets per unit area of the full mesh. --omit-upwind is a negative control.

The optional --hours experiment reverses the initial horizontal mass
flux every second call. This keeps the prescribed divergent flow from
emptying a cell while vertical transport is disabled. Carry all resulting
density and mixing ratio words forward, including any round-off drift.
This is a transport stress test, with no implied forecast time evolution.
"""

import argparse
import ctypes as ct
import json
import subprocess
import tempfile
from pathlib import Path
from types import SimpleNamespace as NS

import netCDF4
import numpy as np
from woof.hex.cuda_transport_v841 import _CUDA_SOURCE
from woof.hex.mpasphys.budget_v842 import WATER, Budget
from woof.hex.transport import build_advection_coefficients


def compile_host(root, capture_vertical=False):
    text = """
#include <cmath>
#define __global__
#define __forceinline__ inline
#define __device__
#define __constant__
#define mpas_add(a,b) ((a)+(b))
#define mpas_sub(a,b) ((a)-(b))
#define mpas_mul(a,b) ((a)*(b))
#define mpas_div(a,b) ((a)/(b))
#define mpas_max fmaxf
#define mpas_abs fabsf
#define mpas_min fminf
#define mpas_copysign copysignf
struct Dim { int x; };
const Dim blockDim{1}, blockIdx{0}, gridDim{1};
""" + _CUDA_SOURCE[
        _CUDA_SOURCE.index("#define C2(") : _CUDA_SOURCE.index(
            'extern "C" __global__ void transport_edge_values('
        )
    ]
    for name, extent in (
        ("transport_target_density_v841", "ncells"),
        ("transport_edge_values_mono_v841", "nedges"),
        ("fct_minmax_source", "ncells"),
        ("transport_vertical_flux", "1"),
        ("fct_vertical_low_order_v841", "ntracers*ncells"),
        ("fct_limit_vertical", "ncells"),
        ("fct_edge_residual_v841", "nedges"),
        ("fct_boundary_residual_v841", "ntracers*nlev*nedges"),
        ("fct_horizontal_low_order_v841", "ncells"),
        ("fct_scale", "ncells"),
        ("fct_limit_horizontal", "nedges"),
        ("fct_finish_v841", "ncells"),
    ):
        start = _CUDA_SOURCE.index('extern "C" __global__ void ' + name + "(")
        function = _CUDA_SOURCE[start : _CUDA_SOURCE.index("\n}", start)]
        if capture_vertical and name == "fct_vertical_low_order_v841":
            # Record both donor calculations without changing the update.
            for old, new in [
                ("float *scale_out)", "float *scale_out, float *lost, float *gained)"),
                (
                    "mass[q] = mpas_sub",
                    "lost[QI3(tracer, interface, cell, nlev, ncells)] = flux; mass[q] = mpas_sub",
                ),
                (
                    "mass[q] = mpas_add",
                    "gained[QI3(tracer, k, cell, nlev, ncells)] = flux; mass[q] = mpas_add",
                ),
            ]:
                assert function.count(old) == 1
                function = function.replace(old, new)
        text += (
            function.replace(
                "{",
                "{\nfor (Dim threadIdx{0}; threadIdx.x < "
                + extent
                + "; ++threadIdx.x) {",
                1,
            )
            + "\n}}\n"
        )
    so = Path(root) / "host.so"
    subprocess.run(
        [
            "c++",
            "-x",
            "c++",
            "-shared",
            "-fPIC",
            "-O3",
            "-ffp-contract=off",
            "-",
            "-o",
            str(so),
        ],
        input=text.encode(),
        check=True,
    )
    dll = ct.CDLL(str(so))

    def launch(name, *args):
        def convert(x):
            if isinstance(x, np.ndarray):
                assert x.flags.c_contiguous and x.dtype in (np.float32, np.int32)
                return x.ctypes.data_as(ct.c_void_p)
            return ct.c_float(x) if isinstance(x, float) else ct.c_int(x)

        func = getattr(dll, name)
        func.restype = None
        func(*(convert(x) for x in args))

    return launch


def replay_horizontal(d, dt, run, omit, zones, hours=0, species=None, pair=None, inspect=False):
    def load(key):
        return np.ascontiguousarray(d[key][:])

    mesh = {k: load(k).astype("f") for k in ("dcEdge", "dvEdge", "deriv_two")}
    for k in ("nEdgesOnCell", "cellsOnCell", "cellsOnEdge", "edgesOnCell"):
        mesh[k] = load(k).astype("i") - int(k != "nEdgesOnCell")
    area = load("areaCell")
    n = area.size
    cells = mesh["cellsOnEdge"]
    e = cells.shape[0]
    dv = mesh["dvEdge"]
    edge_mask = load("bdyMaskEdge").astype("i")
    regional = bool(edge_mask.any())
    cfg = NS(bdy_mask_cell=load("bdyMaskCell")) if regional else None
    coeff = build_advection_coefficients(
        mesh, source_order_v841=True, allow_regional_sentinels=regional
    )
    width = coeff.adv_coefs.shape[-1]
    adv = [
        np.ascontiguousarray(a, dtype=t)
        for a, t in zip(
            (
                coeff.adv_coefs,
                coeff.adv_coefs_3rd,
                coeff.n_adv_cells_for_edge,
                coeff.adv_cells_for_edge,
            ),
            "ffii",
            strict=True,
        )
    ]
    active = np.arange(width) < adv[2][:, None]
    assert np.all((adv[3][active] >= 0) & (adv[3][active] <= n))
    # A culled edge has no exterior wind. Shut its flow off before the
    # gather and point its missing endpoint to the present cell.
    valid = (cells >= 0).all(axis=1)
    coe = np.where(cells < 0, cells[:, ::-1], cells)
    assert coe.min() >= 0 and coe.max() < n
    # A regional high-order stencil may name the inert pool cell. It
    # has zero scalar content, never the value of physical cell zero.
    # Pad only the high-order gather. All physical arrays keep n cells.
    pad = int((adv[3][active] == n).any())
    if pair is not None and pair.alias_missing:
        adv[3][adv[3] == n] = 0
        pad = 0
    counts = mesh["nEdgesOnCell"]
    edges = mesh["edgesOnCell"]
    neighbors = mesh["cellsOnCell"]
    index = np.arange(n)[:, None]
    neighbors = np.where(neighbors < 0, index, neighbors).astype("i")
    sign = np.where(cells[edges, 0] == index, 1, -1).astype("f")
    assert np.all(
        (np.arange(edges.shape[1]) >= counts[:, None])
        | (cells[edges, 0] == index)
        | (cells[edges, 1] == index)
    )
    zz = load("zz").astype("f")
    dz = (np.diff(load("zgrid").astype("d"), axis=1) * zz).mean(axis=0)
    inv_dz = (1 / dz).astype("f")
    inv = (1 / area).astype("f")
    rho = np.ascontiguousarray((load("rho")[0] / zz).T, "f")
    wind = np.ascontiguousarray(load("u")[0].T, "f")
    levels = len(rho)
    for k in range(levels):
        wind[k] *= 0.5 * (rho[k, coe[:, 0]] + rho[k, coe[:, 1]])
    wind[:, ~valid] = 0
    vertical = np.zeros((levels + 1, n), "f")
    target = np.empty_like(rho)
    slots = edges.shape[1]
    names = [s for s in WATER if s in d.variables]
    atm = NS(
        mesh=NS(cells_on_edge=cells, area_cell=area, dv_edge=dv),
        vertical=NS(dzw=dz),
        state=NS(rho=rho),
    )
    ctx = NS(
        cp=np,
        names=names,
        dycore=NS(atmosphere=atm),
        session=NS(
            layout=NS(dimensions={"nCellsSolve": n}),
            native=NS(_fields={("mesh", k) for k in ("latCell", "lonCell")}),
            field=lambda pool, key: load(key),
        ),
    )
    b = Budget(ctx, dt, zones)
    b.cuts(cfg)
    # Use both halves, each with independent cell storage reductions.
    west = np.sin(load("lonCell").astype("d") + np.deg2rad(97.5)) < 0
    for name, member in (("west", west), ("east", ~west)):
        orientation = member[coe[:, 1]].astype("i") - member[coe[:, 0]].astype("i")
        cut = np.flatnonzero(orientation)
        assert 0 < len(cut) < e
        b.masks[name] = (
            np.flatnonzero(member),
            cut,
            b.dz * orientation[cut] / b.area,
            b.weight[member].sum(),
        )
    selected = species or names
    if not set(selected).issubset(names) or len(set(selected)) != len(selected):
        raise ValueError(selected)
    state = {k: np.ascontiguousarray(load(k)[0].T, "f")[None] for k in selected}
    if hours and (hours < 0 or dt <= 0 or 3600 % dt):
        raise ValueError((hours, dt))
    per_hour = int(3600/dt) if hours else 1
    totals = {}
    flagged = 0
    for it in range(max(1, hours)*per_hour):
        b.row.clear()
        run(
            "transport_target_density_v841",
            levels,
            n,
            e,
            slots,
            1,
            dt,
            counts,
            edges,
            sign,
            dv,
            inv,
            wind,
            vertical,
            inv_dz,
            rho,
            rho,
            target,
        )
        assert np.isfinite(target).all() and target.min() > 0
        if pair is not None:
            assert not hours
            pair.geometry(run, dt, area, dz, counts, edges, sign, dv, inv, inv_dz,
                          wind, rho, target, coe, neighbors, adv, edge_mask, pad)
        b.transport_start(NS(rho=rho), NS(rho=target), wind, cfg)
        for name in selected:
            i = names.index(name)
            old = state[name]
            assert old.shape == (1, levels, n) and np.isfinite(old).all()
            zero = np.zeros_like(old)
            source, low, high, output = (np.empty_like(old) for _ in range(4))
            hi, up, res = (np.empty((1, levels, e), "f") for _ in range(3))
            run(
                "transport_edge_values_mono_v841",
                1,
                levels,
                n + pad,
                e,
                width,
                0.25,
                np.pad(old, ((0,0),(0,0),(0,1))) if pad else old,
                wind,
                *adv,
                hi,
            )
            run(
                "fct_minmax_source",
                1,
                levels,
                n,
                slots,
                dt,
                counts,
                neighbors,
                old,
                zero,
                rho,
                source,
                low,
                high,
            )
            b.fct_source(i, zero, dt)
            mass = source * rho
            inc, out = np.zeros_like(old), np.zeros_like(old)
            run(
                "fct_edge_residual_v841",
                1,
                levels,
                n,
                e,
                dt,
                source,
                wind,
                dv,
                coe,
                hi,
                up,
                res,
            )
            if regional:
                run("fct_boundary_residual_v841", 1, levels, e, edge_mask, res)
            run(
                "fct_horizontal_low_order_v841",
                1,
                levels,
                n,
                e,
                slots,
                counts,
                edges,
                sign,
                inv,
                up,
                res,
                mass,
                inc,
                out,
            )
            run("fct_scale", 1, levels, n, low, high, target, mass, inc, out)
            if not omit:
                b.fct_faces(i, up)
            run("fct_limit_horizontal", 1, levels, n, e, coe, inc, out, res)
            b.fct_faces(i, res)
            run(
                "fct_finish_v841",
                1,
                levels,
                n,
                e,
                slots,
                counts,
                edges,
                sign,
                inv,
                inv_dz,
                res,
                vertical,
                target,
                mass,
                output,
            )
            assert np.isfinite(output).all()
            b.fct_stock(i, old, rho, output, target)
            if pair is not None:
                pair.tracer(name, old, output)
            state[name] = output
            del old, zero, source, low, high, output, hi, up, res, inc, out, mass
        failures = []
        for group, (subset, cut, _, fraction) in b.masks.items():
            selection = slice(None) if subset is None else subset
            for key in ["dry", *selected]:
                start = (
                    (b.volume[:, selection] * rho[:, selection]).sum()
                    if key == "dry"
                    else b.row[group + ".stock." + key]
                )
                delta = b.row[group + ".delta." + key]
                influx = b.row[group + ".flux." + key]
                residual = delta - influx
                limit = (abs(start) + abs(delta) + abs(influx)) * 2**-23
                if not abs(residual) <= limit:
                    failures.append((group, key, float(residual)))
                    if inspect:
                        values = target if key == "dry" else state[key][0]
                        q = values[:, selection].astype("d")
                        mass = b.volume[:, selection]
                        if key != "dry":
                            mass = mass * target[:, selection]
                        live = q != 0
                        transition = np.finfo("f").tiny
                        quantum = float(np.nextafter(np.float32(0), np.float32(1)))
                        print(json.dumps(dict(step=it+1, group=group, key=key, stock=start,
                            delta=delta, influx=influx, limit=limit, residual=residual,
                            nonzero=int(live.sum()),
                            subnormal=int((live & (abs(q)<transition)).sum()),
                            max_abs=float(abs(q).max()), quantum=quantum,
                            min_mass_quantum=float(mass.min()*quantum),
                            max_mass_quantum=float(mass.max()*quantum),
                            nonzero_mass_quantum=float(mass[live].sum()*quantum),
                            stored=float((mass*q).sum()),
                            equivalent_W_m2=None if key=="dry" else residual*2.5e6/dt),
                            allow_nan=False), flush=True)
                if hours:
                    series = totals.setdefault((group, key), Hour(start))
                    series.add(start, delta, influx, limit)
                if not hours:
                    print(
                        json.dumps(
                            {
                                "n": n,
                                "levels": levels,
                                "dt_s": dt,
                                "group": group,
                                "cut_edges": len(cut),
                                "area_fraction": fraction,
                                "species": key,
                                "stock": start,
                                "delta": delta,
                                "net": influx,
                                "residual_kg_m2": residual,
                                "spacing_kg_m2": limit,
                                "equivalent_W_m2": None
                                if key == "dry"
                                else residual * 2.5e6 / dt,
                            },
                            allow_nan=False,
                        )
                    )
        for key in ["dry", *selected]:
            assert b.row["west.flux." + key] == -b.row["east.flux." + key]
        if not hours or omit or inspect:
            assert not failures, failures
        flagged += len(failures)
        if hours and (it+1) % per_hour == 0:
            for (group, key), series in totals.items():
                cells, cut, _, fraction = b.masks[group]
                series.report(group, key, n, levels, dt, (it+1)//per_hour,
                              len(cut), fraction)
            totals.clear()
        rho, target = target, rho
        wind *= -1
    assert not flagged, f"{flagged} step checks exceeded the spacing limit"


class Hour:
    def __init__(self, stock):
        self.stock = stock
        self.delta = self.net = self.absolute = self.screen = self.peak = 0.
        self.steps = self.flagged = 0
        self.first = None

    def add(self, start, change, source, limit):
        self.steps += 1
        if not abs(change-source) <= limit:
            self.flagged += 1
            if self.first is None:
                self.first = dict(step=self.steps, stock=start, delta=change,
                                  source=source, residual=change-source, limit=limit)
        self.delta += change
        self.net += source
        self.absolute += abs(change-source)
        self.peak = max(self.peak, abs(change-source))
        self.screen += limit

    def report(self, group, key, n, levels, dt, hour, cuts, fraction):
        residual = self.delta-self.net
        assert self.flagged or self.absolute <= self.screen
        print(json.dumps(dict(n=n, levels=levels, dt_s=dt, steps=self.steps,
                              hour=hour, group=group, species=key, cut_edges=cuts,
                              area_fraction=float(fraction), stock=self.stock,
                              delta=self.delta, net=self.net,
                              residual_kg_m2=residual, spacing_kg_m2=self.screen,
                              flagged=self.flagged, first_flag=self.first,
                              absolute_kg_m2=self.absolute, peak_kg_m2=self.peak,
                              equivalent_W_m2=(None if key == "dry" else
                                               residual * 2.5e6 / 3600)),
                         allow_nan=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input")
    parser.add_argument("--dt", required=True, type=float)
    parser.add_argument("--zones", type=Path)
    parser.add_argument("--omit-upwind", action="store_true")
    parser.add_argument("--hours", type=int, default=0)
    parser.add_argument("--species", nargs="+", choices=WATER)
    parser.add_argument("--first-crossing", action="store_true",
                        help="print stored-word statistics and stop at the first failed step")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp, netCDF4.Dataset(args.input) as dataset:
        if args.zones:
            import os

            prefix = Path(tmp) / "bounds"
            args.zones.resolve(strict=True)
            prefix.with_suffix(".zones.json").symlink_to(args.zones.resolve())
            os.environ["WOOF_HEX_EXPERIMENTAL_BUDGET"] = str(prefix)
        dataset.set_auto_mask(False)
        replay_horizontal(
            dataset, args.dt, compile_host(tmp), args.omit_upwind, args.zones,
            args.hours, args.species, inspect=args.first_crossing,
        )
