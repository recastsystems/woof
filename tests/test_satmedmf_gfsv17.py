"""RunConfig.satmedmf_options = "gfs_v17": SA-TKE-EDMF as GFS v17 runs it (opt-in; "hr4" stays the default).

Breakage each test names:
* the default build moving (tempo_edmf would stop being byte-identical);
* the GFS v17 header drifting from the pinned production/GFS.v17 sources;
* a run naming the option where nothing reads it;
* the GPU column leaving the GFS v17 Fortran, built as GFS builds it.
"""
import importlib, json, os, re
from pathlib import Path
import numpy as np
import pytest

KDIR = Path(__file__).resolve().parents[1] / "woof" / "core" / "kernels"
ORACLE_DIR = Path(__file__).resolve().parents[1] / "tools" / "satmedmf_ccpp_oracle"


def _call_tail(text):
    calls = re.findall(r"sm_satmedmfvdifq_run\((.*?)\);", text, flags=re.S)
    assert len(calls) == 2
    return calls


def test_default_options_are_the_old_literals():
    """With SM_GFS_V17 undefined the macros expand to the literals every earlier release passed."""
    src = (KDIR / "satmedmf.cu").read_text()
    block = src.split("#else", 1)[1].split("#endif", 1)[0]
    defaults = dict(re.findall(r"#define (SM_OPT_\w+) (\S+)", block))
    assert defaults == {"SM_OPT_DSPHEAT": "false", "SM_OPT_XKZM_M": "1.", "SM_OPT_XKZM_H": "0.01",
                        "SM_OPT_XKZM_S": "0.2", "SM_OPT_DSPFAC": "1.", "SM_OPT_BL_UPFR": "0.13",
                        "SM_OPT_BL_DNFR": "0.13", "SM_OPT_RLMX": "300.", "SM_OPT_ELMX": "300.",
                        "SM_OPT_SFC_RLM": "1", "SM_OPT_TC_PBL": "0"}
    for call in _call_tail(src):
        expanded = call
        for k, v in defaults.items():
            expanded = re.sub(rf"\b{k}\b", v, expanded)
        assert "dt,false,dusfc,dvsfc,dtsfc,dqsfc,hpbl,dkt,dku,kinver,1.,0.01,0.2,1.,0.13,0.13,300.,300.,1,0,1,dtend,dtidx" in expanded


def test_gfs_v17_options():
    src = (KDIR / "satmedmf.cu").read_text()
    block = src.split("#ifdef SM_GFS_V17", 1)[1].split("#else", 1)[0]
    v17 = dict(re.findall(r"#define (SM_OPT_\w+) (\S+)", block))
    assert v17 == {"SM_OPT_DSPHEAT": "true", "SM_OPT_XKZM_M": "1.", "SM_OPT_XKZM_H": "1.",
                   "SM_OPT_XKZM_S": "1.", "SM_OPT_DSPFAC": "1.", "SM_OPT_BL_UPFR": "0.13",
                   "SM_OPT_BL_DNFR": "0.1", "SM_OPT_RLMX": "300.", "SM_OPT_ELMX": "300.",
                   "SM_OPT_SFC_RLM": "0", "SM_OPT_TC_PBL": "0"}


def test_module_sources():
    from woof.core.kernels import module_source
    hr4 = module_source("satmedmf")
    v17 = module_source("satmedmf_gfsv17")
    assert "SM_GFS_V17" not in hr4.replace("#ifdef SM_GFS_V17", "")
    assert "#define SM_GFS_V17 1" in v17
    assert "satmedmf_column_gfsv17" not in hr4
    # The GFS v17 header carries the production mass-flux rescale; the HR4 one does not.
    assert "mfpbltq.f:381" in (KDIR / "satmedmf_column_gfsv17.cuh").read_text()
    assert "sm_div((double)(sm_mul((double)(sigma(i)),(double)(xmf(i,k)))),(double)(a1))" in v17
    assert "sm_div((double)(sm_mul((double)(sigma(i)),(double)(xmf(i,k)))),(double)(a1))" not in hr4


def test_fast_sources():
    from woof.core import satmedmf_fast as sf
    hr4 = sf.kernel_source()
    assert hr4 == sf.kernel_source("hr4")
    assert not hr4.startswith("#define SM_GFS_V17")
    v17 = sf.kernel_source("gfs_v17")
    assert v17.startswith("#define SM_GFS_V17 1\n#define GPUWM_SATMEDMF_FAST_F32 1")
    with pytest.raises(ValueError, match="satmedmf_options"):
        sf.kernel_source("gfs_v16")


def test_header_is_the_pinned_transcription():
    """satmedmf_column_gfsv17.cuh is transcribe.py --default-real-8 of the pinned sources."""
    root = os.environ.get("SATMEDMF_GFSV17_SOURCE")
    if not root:
        pytest.skip("set SATMEDMF_GFSV17_SOURCE to a folder laid out as ccpp-physics with afc1d796's tridi.f, mfpbltq.f, mfscuq.f and HR4's satmedmfvdifq.F")
    import hashlib, tempfile
    from tools.satmedmf_ccpp_oracle.transcribe import transcribe
    pin = json.loads((ORACLE_DIR / "gfsv17_source.json").read_text())
    for rel in ("physics/PBL/tridi.f", "physics/PBL/mfpbltq.f", "physics/PBL/SATMEDMF/mfscuq.f"):
        assert hashlib.sha256((Path(root) / rel).read_bytes()).hexdigest() == pin["source_sha256"][rel]
    text = (KDIR / "satmedmf_column_gfsv17.cuh").read_text()
    banner = text.splitlines()[0]
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "x.cuh"
        transcribe(Path(root), out, default_real_8=True, banner=banner)
        assert out.read_text() == text


def test_transcriber_default_unchanged_and_r8_reading():
    from tools.satmedmf_ccpp_oracle import transcribe as t
    sym = {"x": {"type": "d", "dims": []}}
    assert t.Expr("0.13", sym).all() == "0x1.0a3d700000000p-3f"
    t.DEFAULT_REAL_8 = True
    try:
        assert t.Expr("0.13", sym).all() == "0x1.0a3d70a3d70a4p-3"
        assert t.Expr("float(x)", sym).all() == "((double)(x))"
    finally:
        t.DEFAULT_REAL_8 = False


def test_config_refuses_unread_or_unknown():
    import dataclasses
    from woof.config import RunConfig, validate_run_config
    base = dataclasses.replace(RunConfig(12, 12, 8, 1000., 1000., 10000., 6., 60.), moist=True)
    assert base.satmedmf_options == "hr4"
    with pytest.raises(ValueError, match="satmedmf_options must be one of"):
        validate_run_config(dataclasses.replace(base, satmedmf_options="gfs_v16"))
    with pytest.raises(ValueError, match="never read"):
        validate_run_config(dataclasses.replace(base, satmedmf_options="gfs_v17"))


@pytest.mark.gpu
def test_gpu_column_is_the_gfs_v17_fortran_word_for_word():
    lib = os.environ.get("SATMEDMF_GFSV17_ORACLE_LIBRARY")
    if not lib:
        pytest.skip("set SATMEDMF_GFSV17_ORACLE_LIBRARY (tools/satmedmf_ccpp_oracle/build_gfsv17.py)")
    from tools.satmedmf_ccpp_oracle.check import Oracle, columns, compare, advance
    port = importlib.import_module("woof.core.satmedmf")
    oracle = Oracle(lib)
    x = columns(ncolumns=256, nlevels=55, ntrac=10)
    for _ in range(3):
        expected = oracle(x, 360.0)
        actual = port.run_columns(x, dt=360.0, options="gfs_v17")
        receipt = compare(expected, actual)
        assert all(v["pass"] for v in receipt.values()), receipt
        x = advance(x, expected, 360.0)


def test_gfs_surface_slots_are_run_device_order():
    """The GFS v17 surface seam fills run_device's sfc slots in the order the kernels read them
    (satmedmf.cu sm_run_column: psk, rbsoil, zorl, tsea, heat, evap, stress, spd1, u10m, v10m,
    fm, fh, xmu, garea, zvfun, sigmaf)."""
    from woof.core.satmedmf import GFS_V17_SURFACE_SLOTS
    src = (KDIR / "satmedmf.cu").read_text()
    order = re.findall(r"double\* (\w+)=ws\.alloc<double>\(1\);sm_at\(\1,0\)=input\[\(offset\+(\d+)\)\*nc\+column\];", src)
    assert [n for n, _ in sorted(order, key=lambda t: int(t[1]))] == [n for n, _ in GFS_V17_SURFACE_SLOTS]
