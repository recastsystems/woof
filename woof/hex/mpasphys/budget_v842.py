"""Experimental native, owned-cell conservation observations (FP64 reductions).

WOOF_HEX_EXPERIMENTAL_BUDGET is the file prefix. Each rank emits its
own JSON lines, in domain means. Combine ranks with area_m2 weights.
Snow and graupel are subsets of rainncv. Water mass is kg/m2, surface
power W/m2, horizontal column momentum kg/(m s), energy J/m2. The
hydrostatic moist static energy diagnostic omits pressure work and is
not a conservative total energy. Set WOOF_HEX_EXPERIMENTAL_SHADOW=1
to replay Thompson without the cloud fallout fix on scratch arrays.
"""
from contextvars import ContextVar
from functools import lru_cache
import json
import os
from pathlib import Path

_shadow = ContextVar("cloud_fallout_observer", default=None)
_transport = ContextVar("transport_budget", default=None)
WATER = ("qv", "qc", "qr", "qi", "qs", "qg", "qh")


@lru_cache(maxsize=None)
def _decode_kernel(xp):
    # The compiler may enable flush-to-zero even on a mixed float x double
    # product. Read the source as integer bits before any arithmetic, so
    # the least FP32 subnormal contributes exactly 2**-149 in double.
    return xp.ElementwiseKernel("uint32 bits", "float64 result", r"""
        const unsigned int mag = bits & 0x7fffffffU;
        if (mag < 0x00800000U) {
            result = (bits >> 31 ? -1.0 : 1.0) * (double)mag * 0x1p-149;
        } else {
            result = (double)__uint_as_float(bits);
        }
    """, "budget_widen_f32")


def _wide(xp, a):
    if a.dtype == xp.float32 and hasattr(xp, "ElementwiseKernel"):
        return _decode_kernel(xp)(a.view(xp.uint32))
    return a.astype("d", copy=False)


def budget_from_env(c, dt):
    prefix = os.getenv("WOOF_HEX_EXPERIMENTAL_BUDGET")
    if prefix:
        return Budget(c, dt, Path(f"{prefix}-{c.cp.cuda.Device().id}.jsonl"))


class Budget:
    def __init__(self, c, dt, path):
        self.c, self.xp, self.path = c, c.cp, path
        self.dt = float(dt)
        atm = c.dycore.atmosphere
        dims = c.session.layout.dimensions
        self.n = int(dims.get("nCellsSolve", dims.get("nCells")))
        area = c.cp.asarray(atm.mesh.area_cell[:self.n], dtype="d")
        self.area = float(area.sum())
        self.weight = area / self.area
        dz = c.cp.asarray(atm.vertical.dzw, dtype="d").reshape(-1, 1)
        self.dz = dz
        self.volume = dz * self.weight
        self.water = {str(k).lower(): i for i, k in enumerate(c.names) if str(k).lower() in WATER}
        if "qv" not in self.water or self.volume.shape[0] != atm.state.rho.shape[0]:
            raise ValueError(f"incomplete water or layer layout: {c.names}, {self.volume.shape}")
        self.shadow = os.getenv("WOOF_HEX_EXPERIMENTAL_SHADOW") == "1"
        self.row = {}
        self.dry_columns = None
        self.token = None
        self.pending = []

    def field(self, pool, name):
        session = self.c.session
        if (pool, name) in session.native._fields:
            return self.xp.asarray(session.field(pool, name))

    def mean(self, v):
        return (v[:self.n] * self.weight).sum()

    def storage(self, tag, state, *, source=False):
        n = self.n
        if source:
            m = self.volume * self.dt
            if state.rho is not None:
                # Local inputs can cancel in the global mean. Reduce the
                # live forcing before the dynamics reuses its workspace.
                self.dry_columns = (m * state.rho[:, :n]).sum(axis=0)
                self.row[tag+".dry"] = self.dry_columns.sum()
        else:
            m = self.volume * state.rho[:, :n]
            self.row[tag+".dry"] = m.sum()
        for name, i in self.water.items():
            mass = m * _wide(self.xp, state.scalars[i, :, :n])
            self.row[tag+"."+name] = mass.sum()
            if tag not in ("preadjust", "transport", "prepared"):
                continue
            # Negative mass removed by the native clamp is an addition to
            # the water budget even when the clamp arithmetic is exact.
            if tag == "transport":
                self.row["negative."+name] = self.xp.maximum(-mass, 0.).sum()
            for zone in ("interior", "relax", "specified"):
                if zone not in getattr(self, "masks", {}):
                    continue
                local = mass[:, self.masks[zone][0]]
                self.row[zone+"."+tag+"."+name] = local.sum()
                if tag == "transport":
                    self.row[zone+".negative."+name] = self.xp.maximum(-local, 0.).sum()

    def schemes(self, state, saved):
        """Separate held accelerations and dry theta and water rates before assembly."""
        n = self.n
        m = self.volume * state.rho[:, :n] * self.dt
        heat = m * saved.exner[:, :n] * 1004.5
        selectors = self.c.session.config.selectors
        for label, suffix, names in (
                ("pbl", "blten", ("qv", "qc", "qi", "qs")),
                ("convection", "cuten", ("qv", "qc", "qi", "qr", "qs"))):
            scheme = selectors.get(label, "off")
            if scheme == "off":
                continue
            for key in names:
                if key not in self.water:
                    continue
                if label == "pbl" and key == "qs" and scheme != "bl_mynn":
                    continue
                if label == "convection" and key in ("qr", "qs") and scheme != "cu_kain_fritsch":
                    continue
                a = self.field("tend_physics", "r"+key+suffix)
                if a is not None:
                    self.row[label+"."+key] = (m*_wide(self.xp, a[:, :n])).sum()
            for key, var in (("east", "u"), ("north", "v"), ("heat", "th")):
                a = self.field("tend_physics", "r"+var+suffix)
                if a is not None and a.ndim == 2 and a.shape[0] == m.shape[0]:
                    self.row[label+"."+key] = ((heat if var == "th" else m)*a[:, :n]).sum()
        for label in ("lw", "sw"):
            a = self.field("tend_physics", "rthraten"+label)
            if a is not None:
                self.row[label+".heat"] = (heat*a[:, :n]).sum()

    def coupled(self, mass, edge_mass, theta_m, qv, rates, outputs, qv_index,
                rvord, edges, momenta):
        """Independent double-precision check of native physics_get_tend.

        Undo the vapour term in the modified theta rate with the *input*
        moisture rates. Convert the remaining dry rate to sensible power
        at fixed Exner. Edge-normal momentum uses the dual diamond area.
        Work uses the saved velocity, excluding the quadratic increment.
        Absolute errors are reduced before any spatial cancellation.
        """
        atm = self.c.dycore.atmosphere
        results = {}

        def record(field, kind, x):
            key = "coupling."+kind+"."+field
            results[key] = results.get(key, 0.) + x.sum()

        def check(field, actual, expected, magnitude):
            record(field, "actual", actual)
            record(field, "expected", expected)
            record(field, "magnitude", magnitude)
            record(field, "abs_error", abs(actual-expected))

        # Bound live FP64 storage even on the variable global mesh.
        for i in range(0, self.n, 32768):
            idx = slice(i, min(self.n, i+32768))
            w = self.volume[:, idx]*self.dt*1004.5*atm.saved.exner[:, idx]
            coeff = 1. + float(rvord)*qv[:, idx].astype("d")
            heat = water = scale = 0.
            for key in ("rthblten", "rthcuten", "rthratenlw", "rthratensw"):
                if key in rates:
                    v = rates[key][:, idx].astype("d")
                    heat = heat + v
                    scale = scale + abs(v)
            for key in ("rqvblten", "rqvcuten"):
                if key in rates:
                    water = water + _wide(self.xp, rates[key][:, idx])
            vapor = float(rvord)*theta_m[:, idx].astype("d")*water/coeff
            rho = mass[:, idx]
            actual = (outputs["tend_rtheta_physics"][:, idx]-rho*vapor)/coeff
            check("heat", w*actual, (w*rho)*heat, abs(w*rho)*(scale+abs(vapor/coeff)))
            check("vapor", self.volume[:, idx]*self.dt*_wide(self.xp, outputs["scalars_tend"][qv_index, :, idx]),
                  self.volume[:, idx]*self.dt*rho*water, self.volume[:, idx]*self.dt*rho*abs(water))

        if momenta:
            dc = self.xp.asarray(atm.mesh.dc_edge).reshape(-1)
            dv = self.xp.asarray(atm.mesh.dv_edge).reshape(-1)
            for i in range(0, edges, 32768):
                idx = slice(i, min(edges, i+32768))
                w = self.dz*dc[idx]*dv[idx]*(.5*self.dt/self.area)
                velocity = atm.saved.normal_velocity[:, idx]
                actual = w*outputs["tend_ru_physics"][:, idx]
                expected = scale = 0.
                for name, rate in momenta.items():
                    impulse = (w*edge_mass[:, idx])*rate[:, idx]
                    expected = expected + impulse
                    scale = scale + abs(impulse)
                    record("normal", name, impulse)
                    record("work", name, impulse*velocity)
                check("normal", actual, expected, scale)
                check("work", actual*velocity, expected*velocity, scale*abs(velocity))
        self.row.update(results)

    def thermal(self, tag, state, saved):
        """Dry enthalpy at the transport and microphysics interfaces."""
        n = self.n
        m = self.volume * state.rho[:, :n]
        qv = state.scalars[self.water["qv"], :, :n]
        theta = saved.theta_m[:, :n] / (1. + (461.6/287.)*qv.astype("d"))
        self.row[tag+".enthalpy"] = (m * theta * saved.exner[:, :n]).sum() * 1004.5

    def cuts(self, regional):
        """Positive into the subset. Always divide by the *owned* area."""
        xp, n = self.xp, self.n
        m = self.c.dycore.atmosphere.mesh
        cells = xp.asarray(m.cells_on_edge).reshape(-1, 2)
        groups = {"owned": xp.ones(n, bool)}
        if regional is not None:
            mask = xp.asarray(regional.bdy_mask_cell).reshape(-1)[:n]
            from ..regional_v841 import N_RELAX_ZONE
            # Match the native cell sets. Row 1 has no scalar relaxation.
            groups.update(active=mask <= N_RELAX_ZONE, interior=mask <= 1,
                          relax=(mask > 1) & (mask <= N_RELAX_ZONE),
                          specified=mask > N_RELAX_ZONE)
        zones = os.getenv("WOOF_HEX_EXPERIMENTAL_BUDGET", "") + ".zones.json"
        if self.path and Path(zones).is_file():
            region = json.loads(Path(zones).read_text())["regions"][0]
            lat0, lon0 = xp.deg2rad(xp.asarray(region["shape"]["center_deg"], "d"))
            lat, lon = [self.field("mesh", k)[:n].astype("d") for k in ("latCell", "lonCell")]
            a = xp.sin(.5*(lat-lat0))**2 + xp.cos(lat)*xp.cos(lat0)*xp.sin(.5*(lon-lon0))**2
            radius = 12742.44*xp.arcsin(xp.sqrt(xp.clip(a, 0, 1)))
            km = region["shape"]["radius_km"]
            groups.update(core=radius <= km, blend=(radius > km) & (radius <= km+region["transition_km"]))
        self.masks = {}
        for label, member in groups.items():
            pad = xp.concatenate([member.astype("i"), xp.zeros(1, "i")])
            ends = pad[xp.where((cells < 0) | (cells >= n), n, cells)]
            sign = ends[:, 1] - ends[:, 0]
            edge = xp.flatnonzero(sign)
            local = None if label == "owned" else xp.flatnonzero(member)
            self.masks[label] = (local, edge, self.dz * sign[edge] / self.area,
                                 (self.weight * member).sum())

    def transport_start(self, old, current, velocity, regional):
        if not hasattr(self, "masks"):
            self.cuts(regional)
        self.final_rho = current.rho[:, :self.n]
        dv = self.xp.asarray(self.c.dycore.atmosphere.mesh.dv_edge).reshape(-1)
        for label, (local, edge, factor, fraction) in self.masks.items():
            self.row[label+".area"] = fraction
            self.row[label+".flux.dry"] = (factor * velocity[:, edge] * dv[edge]).sum() * self.dt
            cells = slice(0, self.n) if local is None else local
            w = self.volume[:, cells]
            self.row[label+".stock.dry"] = (w * old.rho[:, cells]).sum()
            self.row[label+".source.dry"] = (
                self.xp.asarray(0., dtype="d") if self.dry_columns is None
                else self.dry_columns[cells].sum())
            self.row[label+".delta.dry"] = ((self.final_rho[:, cells].astype("d")
                                             - old.rho[:, cells])*w).sum()

    def fct_faces(self, first, face):
        # Upwind and limited antidiffusive words already include dt and edge length.
        for name, index in self.water.items():
            j = index - first
            if 0 <= j < face.shape[0]:
                for label, (_, edge, factor, _) in self.masks.items():
                    key = label+".flux."+name
                    self.row[key] = self.row.get(key, 0.) + (factor*_wide(self.xp, face[j][:, edge])).sum()

    def fct_source(self, first, source, dt):
        """Reduce before the limiter releases the source buffer."""
        for label, (local, _, _, _) in self.masks.items():
            cells = slice(0, self.n) if local is None else local
            w = self.volume[:, cells]
            for name, index in self.water.items():
                j = index - first
                if 0 <= j < source.shape[0]:
                    self.row[label+".source."+name] = (w*_wide(self.xp, source[j][:, cells])).sum()*dt

    def fct_stock(self, first, old, rho0, output, target):
        # Use the update's own density first, then test replacing it by the live
        # density. The specified zone may subsequently be copied back.
        for label, (local, _, _, _) in self.masks.items():
            cells = slice(0, self.n) if local is None else local
            w = self.volume[:, cells]
            m0 = w*rho0[:, cells]
            m1 = w*target[:, cells]
            difference = w*self.final_rho[:, cells] - m1
            self.row[label+".target.dry"] = (m1-m0).sum()
            for name, index in self.water.items():
                j = index - first
                if 0 <= j < old.shape[0]:
                    a = _wide(self.xp, old[j][:, cells])
                    b = _wide(self.xp, output[j][:, cells])
                    self.row[label+".stock."+name] = (m0*a).sum()
                    self.row[label+".delta."+name] = (m1*b-m0*a).sum()
                    self.row[label+".density."+name] = (difference*b).sum()

    def snapshot(self, tag, current, scalars):
        from types import SimpleNamespace
        self.storage(tag, SimpleNamespace(rho=current.rho, scalars=scalars))

    def land(self, tag):
        land = self.field("sfc_input", "xland")
        if land is None:
            return
        w = self.weight * (land[:self.n] == 1)
        selectors = getattr(getattr(self.c.session, "config", None), "selectors", {})
        names = ("snow", "canwat", "sfcrunoff", "udrunoff", "raincv", "rainncv", "qfx")
        glacier = None
        if selectors.get("land_surface") == "sf_noah":
            # The driver exits before setting fluxes on sea ice. The
            # glacier path overwrites every soil layer with a sentinel.
            ice = self.field("sfc_input", "xice")
            if ice is not None:
                frac = self.c.session.layout.configs["config_frac_seaice"]
                w = w * (ice[:self.n] < (.02 if frac else .5))
            ivg = self.field("sfc_input", "ivgtyp")
            isice = self.field("sfc_input", "isice")
            if ivg is not None and isice is not None:
                glacier = (ivg[:self.n] == isice.reshape(-1)[0])
            names += ("noahres",)
        self.row[tag+".land"] = w.sum()
        for name in names:
            a = self.field("sfc_input" if name == "snow" else "diag_physics", name)
            if a is not None:
                self.row[tag+".land_"+name] = (a[:self.n] * w).sum()
        q = self.field("sfc_input", "smois")
        dz = self.field("sfc_input", "dzs")
        if q is not None and dz is not None and q.ndim == 2 and dz.shape[0] == q.shape[0]:
            thickness = dz[:, None] if dz.ndim == 1 else dz[:, :self.n]
            if glacier is not None:
                self.row[tag+".land_glacier_soil"] = (q[:, :self.n] * (w * glacier) * thickness).sum() * 1000
                w = w * ~glacier
            self.row[tag+".land_soil"] = (q[:, :self.n] * w * thickness).sum() * 1000

    def begin(self, step):
        self.transport_token = _transport.set(self)
        self.step = step
        self.row = {}
        self.dry_columns = None
        self.storage("initial", self.c.dycore.atmosphere.state)
        self.land("initial")
        if self.shadow:
            self.token = _shadow.set(self)

    def end(self, last):
        _transport.reset(self.transport_token)
        self.final_rho = None
        if self.token is not None:
            _shadow.reset(self.token)
            self.token = None
        self.land("final")
        if getattr(self.c.session, "cloudncv", None) is not None:
            self.row["surface.cloudncv"] = self.mean(self.c.session.cloudncv)
            self.row["surface.cloudnc"] = self.mean(self.c.session.cloudnc)
        self.storage("final", self.c.dycore.atmosphere.state)
        for name in ("rainncv", "snowncv", "graupelncv", "hailncv", "raincv",
                     "rainnc", "rainc", "qfx", "hfx", "lh", "gsw", "glw", "grdflx",
                     "swupt", "swdnt", "lwupt", "lwdnt", "swupb", "swdnb", "lwupb", "lwdnb"):
            v = self.field("diag_physics", name)
            if v is not None and v.ndim == 1:
                self.row["surface."+name] = self.mean(v)
        self.emit("step", self.step, self.row, last or self.step == 1 or self.step % 10 == 0)

    def frame(self, step):
        # Only after synchronize has reconstructed winds and dry theta.
        a = self.c.dycore.atmosphere
        n = self.n
        m = self.volume * a.state.rho[:, :n]
        fields = {}
        for name, key in (("uReconstructZonal", "east"), ("uReconstructMeridional", "north")):
            u = self.field("diag", name)[:, :n]
            fields[key] = (m * u).sum()
            fields["ke_"+key] = (m * u * u).sum() * .5
        t = self.field("diag", "theta")[:, :n]
        fields["enthalpy"] = (m * t * a.saved.exner[:, :n]).sum() * 1004.5
        z = a.vertical.zgrid
        if z is not None and z.shape[0] == m.shape[0]+1:
            fields["potential"] = ((m * z[:-1, :n]).sum() + (m * z[1:, :n]).sum()) * 4.905
        self.emit("frame", step, fields, True)

    def emit(self, event, step, row, flush):
        self.pending.append((event, step, tuple(row), self.xp.stack(list(row.values()))))
        if flush:
            data = self.xp.concatenate([x[-1] for x in self.pending])
            values = iter(self.xp.asnumpy(data).tolist())
            with self.path.open("a", encoding="utf8") as out:
                for kind, i, keys, _ in self.pending:
                    out.write(json.dumps(dict(event=kind, step=i, dt=self.dt, n=self.n, area_m2=self.area,
                                              **{k: next(values) for k in keys}), allow_nan=False)+"\n")
            self.pending.clear()


def shadow_driver(launch, fields, p, maths, corrections):
    """Run the same substep on private buffers. Return a comparison to run after launch."""
    b = _shadow.get()
    if b is None or "WB1" not in corrections:
        return
    old = {k: a.copy() for k, a in fields.items()}
    surface = {k: a.copy() for k, a in p["surface"].items()}
    launch(old, surface, p["tables"], dt=p["dt_microp"], device_math_source=maths,
           corrections=tuple(k for k in corrections if k != "WB1"),
           **{k: p[k] for k in ("has_reqc", "has_reqi", "has_reqs")})

    def compare():
        count = b.row.get("other_word_changes", 0)
        for original, current, skip in ((old, fields, ()), (surface, p["surface"], ("cloudncv",))):
            for name, prev in original.items():
                if name not in skip:
                    count = count + (prev.view("u4") != current[name].view("u4")).sum()
        b.row["other_word_changes"] = count
    return compare
