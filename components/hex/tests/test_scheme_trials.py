# SPDX-License-Identifier: Apache-2.0
"""The plume and aerosol cures of MYNN-EDMF (MY7, MY8) and the three named experiments (rrfs.trials): what each text says,
and that a run which asks for no experiment compiles none."""
import ctypes as ct
import math
import re
import shutil
import subprocess
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import pytest

from woof.hex.mpasphys.resources_build import _vendored_maths, tempo_maths
from woof.hex.mpasphys.rrfs import (bl_mynnedmf_c6d08709 as pin6, bl_mynnedmf_c942418 as pin9, bl_mynnedmf_v611 as v611,
                                   driver_rrfs, tempo_v325 as t325, trials)

SUITE = "&physics\nconfig_physics_suite='hrrrv5'\n/\n"          # the suite of a 3 km region, on the newer pin set
CXX = shutil.which("c++")
SHIM = str(Path(__file__).with_name("cuda_on_host.h"))


def _config(mode="correct"):
    return driver_rrfs.resolve_namelist(SUITE, default_backend="hex-cuda", physics_mode=mode, table_key="mpasphys_rrfs_44c0849")


# ---------------------------------------------------------------------------- the two cures of the boundary layer
def test_a_condensing_plume_finds_its_own_temperature():
    """T = exner theta_l + (Lv/cp) qc.  The pinned line divided by the Exner function once more: 0.8 K too warm for 3 g/kg at 700 hPa."""
    exner, thl, qc, xlvcp = (700.0 / 1000.0) ** 0.2857, 300.0, 3e-3, 2.5e6 / 1004.5
    theta = thl + xlvcp / exner * qc
    r6 = {"r6_add": lambda a, b: a + b, "r6_mul": lambda a, b: a * b, "r6_div": lambda a, b: a / b}
    for text in (v611, pin9, pin6):
        found = {}
        for ids in ((), ("MY7",)):
            line = re.findall(r"^t = (r6_add\(r6_mul\(exn, thl\), r6_mul\([^;]*qc\)\));$", text.module_cuda(ids), re.M)
            assert len(line) == 2 and line[0] == line[1]
            found[ids] = eval(line[0], {**r6, "exn": exner, "thl": thl, "qc": qc, "xlvcp": xlvcp})
        assert found["MY7",] == pytest.approx(exner * theta, rel=1e-12)
        assert found[()] - exner * theta > 0.7


def test_a_downdraft_finds_its_own_temperature():
    """The same line for the cloud a downdraft brings along (condensation_ddmf), water and ice: MY7 cured only the updraft's."""
    exner, thl, qc, qi, xlvcp, xlscp = (700.0 / 1000.0) ** 0.2857, 300.0, 2e-3, 1e-3, 2.5e6 / 1004.5, 2.834e6 / 1004.5
    r6 = {"r6_add": lambda a, b: a + b, "r6_mul": lambda a, b: a * b, "r6_div": lambda a, b: a / b}
    for text in (v611, pin9, pin6):
        found = {}
        for ids in ((), ("MY7",)):
            line = re.findall(r"^t = (r6_add\(r6_add\(r6_mul\(exn, thl\)[^;]*qi\)\));$", text.module_cuda(ids), re.M)
            assert len(line) == 2 and line[0] == line[1]
            found[ids] = eval(line[0], {**r6, "exn": exner, "thl": thl, "qc": qc, "qi": qi, "xlvcp": xlvcp, "xlscp": xlscp})
        assert found["MY7",] == pytest.approx(exner * thl + xlvcp * qc + xlscp * qi, rel=1e-12)
        assert found[()] - found["MY7",] > 0.7


def test_sea_air_keeps_its_aerosol():
    for text in (v611, pin6):
        assert "6.e8f" in text.MODULE_CUDA and "MY8" in text.CORRECTIONS
        assert "6.e8f" not in text.module_cuda(("MY8",))
    assert "6.e8f" not in pin9.MODULE_CUDA and "MY8" not in pin9.CORRECTIONS     # the older version has no such limit


def test_the_default_run_takes_them_and_exact_mode_does_not():
    assert {"MY7", "MY8", "TP14", "TP15", "TP16", "TP17"} <= _config().corrections
    assert not _config("exact").corrections
    for text in (v611, pin9, pin6):
        assert text.module_cuda(()) == text.MODULE_CUDA


# ---------------------------------------------------------------------------- the experiments
@pytest.mark.parametrize("key", trials.KEYS)
def test_an_experiment_is_off_until_it_is_asked_for(key):
    plain = _config()
    finding, _, module, _ = trials.TRIALS[key]
    assert trials.configure(plain) is plain and trials.configure(plain, {key: "default"}) is plain
    assert finding not in plain.corrections
    asked = trials.configure(plain, {key: "'experimental'"})
    assert asked.corrections == plain.corrections | {finding}
    with pytest.raises(trials.TrialRefusal, match="exact"):
        trials.configure(_config("exact"), {key: "experimental"})
    with pytest.raises(trials.TrialRefusal, match="not one of"):
        trials.configure(plain, {key: "on"})
    with pytest.raises(trials.TrialRefusal, match="does not use"):
        trials.configure(None, {key: "experimental"})
    text = {"rrfs.tempo_v325": lambda ids: t325._column_source("fast", ids), "rrfs.bl_mynnedmf_v611": v611.module_cuda}[module]
    known = {"rrfs.tempo_v325": t325, "rrfs.bl_mynnedmf_v611": v611}[module].CORRECTIONS
    assert text((*known, finding)) != text(tuple(known)) and finding not in known


def test_the_door_reads_them():
    from woof.hex import physics_default
    assert set(trials.KEYS) <= physics_default._extension_keys()


def _library(work, body, ids, numerics="fast"):
    source = t325.cuda_source(tempo_maths(_vendored_maths()), max_levels=8, numerics=numerics, corrections=ids)
    bank = "__constant__ TempoScalarsF tempo_k" in source
    text = work / f"t{abs(hash(ids))}.cu"
    text.write_text(source + body(lambda n, v: f"tempo_k.{n} = (float)({v});" if bank else f"L->{n}[0] = {v};")
                    + '\nextern "C" long blob_bytes() { return sizeof(TempoBlob); }\n')
    library = text.with_suffix(".so")
    subprocess.run([CXX, "-std=c++17", "-O1", "-fPIC", "-shared", "-w", "-include", SHIM, "-x", "c++", str(text), "-o",
                    str(library)], check=True)
    loaded = ct.CDLL(str(library))
    loaded.blob_bytes.restype = ct.c_long
    return loaded


NODES = r"""
extern "C" void set_up(TempoBlob* L) { %s
  for (int i = 0; i < 37; ++i) { float d = 1 + i %% 9; int e = i / 9;
    L->r_r[i] = d * powf(10.f, e - 6); L->r_g[i] = L->r_r[i]; L->n0r_exp[i] = d * powf(10.f, e + 6); L->n0g_exp[i] = d * powf(10.f, e + 2); } }
extern "C" void nodes(const TempoBlob* blob, int ice, float mass, float n0, int m, float* o) {
  TempoParams P = {blob}; TempoNodes q = ice ? tempo_ice_nodes(P, mass, n0, m) : tempo_rain_nodes(P, mass, n0, m);
  o[0] = q.mass; o[1] = q.low; o[2] = q.wa; o[3] = q.wb; }
extern "C" float tail(float u) { return tempo_snow_tail(u); }
"""


@pytest.mark.skipif(CXX is None, reason="needs a C++ compiler")
def test_a_level_between_the_nodes_gets_the_rate_of_its_own_distribution(tmp_path):
    """A table entry is the intercept of each distribution times a function of its slope.  With the powers of the slope the
    kernel has (mass collected 4 to 6, mass collecting 1 to 3) the level gets its own rate within 5 per cent, also where its
    intercept lies past the table; the entry below it is far under."""
    def body(put):
        return NODES % " ".join(put(n, v) for n, v in (("ntb_r", 37), ("ntb_r1", 37), ("ntb_g", 37), ("ntb_g1", 37), ("nir3", 6), ("nig3", 2)))
    host = _library(tmp_path, body, (*t325.CORRECTIONS, "TX2"))
    host.tail.restype = ct.c_float
    blob = np.zeros(host.blob_bytes() // 8 + 1)
    at = blob.ctypes.data_as(ct.c_void_p)
    host.set_up(at)
    g = np.random.default_rng(1)
    mass = [(1 + i % 9) * 10.0 ** (i // 9 - 6) for i in range(37)]
    first = {0: 6, 1: 2}

    def slope(n0, m):
        return (n0 / m) ** 0.25

    new, old, past = [], [], []
    for _ in range(4000):
        ice, power = int(g.integers(2)), g.uniform(1.0, 6.0)

        def rate(n0, m):
            return n0 * slope(n0, m) ** -power
        m, n0 = 10 ** g.uniform(-4.9, -2.1), 10 ** g.uniform(first[ice] + 0.3, first[ice] + 4.8)
        i = max(j for j in range(37) if mass[j] <= m * (1 + 1e-6)) + 1
        o = np.zeros(4, np.float32)
        host.nodes(at, ice, ct.c_float(m), ct.c_float(n0), i, o.ctypes.data_as(ct.c_void_p))
        table = lambda j: (1 + (j - 1) % 9) * 10.0 ** ((j - 1) // 9 + first[ice])
        got = sum(float(w) * rate(table(int(o[1]) + d), mass[int(o[0]) - 1]) for d, w in ((0, o[2]), (1, o[3])))
        new.append(got / rate(n0, m))
        below = max([table(j) for j in range(1, 38) if table(j) <= n0 * (1 + 1e-6)])
        old.append(rate(below, mass[i - 1]) / rate(n0, m))
        past.append(n0 > 10.0 ** (first[ice] + 4))
    new, old, past = np.array(new), np.array(old), np.array(past)
    inside = np.abs(new - 1) < 0.05
    assert np.abs(np.median(new) - 1) < 0.01 and inside.mean() > 0.97, (np.median(new), inside.mean())
    assert np.median(old[~past]) < 0.9 and np.median(old[past]) < 0.8, (np.median(old[~past]), np.median(old[past]))
    # the riming share: my own sums over the size distribution
    x = np.exp(np.linspace(np.log(1e-5), np.log(40.0), 4000))
    n = (490.6 * np.exp(-20.78 * x) + 17.46 * x ** 0.6357 * np.exp(-3.29 * x)) * x ** 2.55 * x
    for u in (0.0, 0.05, 0.2, 0.6):
        assert host.tail(ct.c_float(u)) == pytest.approx((n * np.exp(-u * x)).sum() / n.sum(), rel=2e-3)


def test_what_the_two_storm_experiments_change():
    plain = t325._column_source("strict", tuple(t325.CORRECTIONS))
    drops, growth = (t325._column_source("strict", (*t325.CORRECTIONS, i)) for i in ("TX1", "TX2"))
    assert "tmax(-0.1f, 1.0f - tempo_exp(2300.0f" in plain and "tmax(-0.1f, 1.0f - tempo_exp(2300.0f" not in drops
    assert "eva_factor = tmin" in plain and "eva_factor = tmin" not in growth
    assert "delqvs[k] = (calc_rslf(pres[k], t0) - qv[k]) * rho[k];" in growth
    # one drop for one graupel, whatever the temperature
    line = next(x for x in drops.splitlines() if "T.pnr_gml[k] = T.prr_gml[k] * ng[k]" in x)
    assert line.split("//")[0].strip() == "T.pnr_gml[k] = T.prr_gml[k] * ng[k] / rg[k];"
    # Verlinde and Cotton: two drops of 2.5 mm break up, 2.5 times as often as two small ones join
    ef = 1.0 - math.exp(2300.0 * (2.5e-3 - 1950.0e-6))
    assert ef < -2.4


@pytest.mark.parametrize("finding", ("TX1", "TX2"))
def test_a_run_that_asks_for_a_storm_experiment_compiles_it(finding, monkeypatch):
    """THE BREAKAGE THIS PREVENTS (first 6 h run of TX1, Iowa, 23 December 2026): the run named the experiment in its receipt, the
    TEMPO slot kept only the ids of the correction list, and every word of the forecast was the plain run's."""
    from woof.hex.mpasphys.rrfs import tempo_phase_v325 as phase, tempo_v303 as t303
    seen = {}

    def launch(p, **words):
        seen["ids"] = p["corrections"]
    monkeypatch.setattr(t325, "launch_mpas", launch)
    monkeypatch.setattr(t303, "_finish_native_workspace", lambda p, commit: None)
    monkeypatch.setattr(t303, "corrected_snow_table", lambda: "a table")
    names = {n: True for n in t303.CONFIG_ARGUMENTS} | {"config_bucket_rainnc": 0.0, "config_tempo_version": "v3.2.5"}
    config = trials.configure(_config(), {next(k for k, r in trials.TRIALS.items() if r[0] == finding): "experimental"})
    t303.run_slot(SimpleNamespace(slot="microphysics", scheme=t303.SCHEME, backend=t303.BACKEND, dt=18.0, options=names,
                                  pools={"tempo_v303": {"do_diag_dbz_flag": False}}, flags=SimpleNamespace(diagnostics=False),
                                  corrections=config.corrections))
    assert finding in seen["ids"]
    taken = t325._corrections_key(seen["ids"])
    plain = tuple(i for i in taken if i != finding)
    # the text of a plain run on the card: the phases of the fast column
    assert phase.fast_column(taken) != phase.fast_column(plain)
