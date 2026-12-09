import numpy as np
import pytest

from woof.hex.mpasphys.rrfs import bl_mynnedmf_v611 as mynn
from woof.hex.mpasphys.rrfs import mynn_hrrrv5_v611 as hrrrv5


def test_specialization_guards_all_baked_options():
    values = dict(hrrrv5._OPTIONS, initflag=1, restart=True, nchem=42)
    assert hrrrv5.matches(values)
    for name, value in hrrrv5._OPTIONS.items():
        assert hrrrv5.matches(dict(values, **{name: None})) == (name == "mix_chem")
        assert not hrrrv5.matches(dict(values, **{name: value + 1}))
    assert hrrrv5.matches(dict(values, bl_mynn_closure=2.6))
    assert not hrrrv5.matches(dict(values, bl_mynn_closure=np.nextafter(np.float32(2.6), np.float32(3))))


def test_specialized_source_keeps_argument_slots_and_column_body():
    base = mynn.MODULE_CUDA
    source = hrrrv5.specialize(base)
    _, _, column = base.partition(hrrrv5._COLUMN)
    signature, _, baseline_body = column.partition(") {\n")
    baseline_body = baseline_body.split(hrrrv5._ENTRY)[0]
    _, _, entry = source.partition(hrrrv5.KERNEL + "(")
    specialized_signature, _, specialized_body = entry.partition(") {\n")
    assert specialized_body.endswith(baseline_body)
    assert source.count('extern "C" __global__') == 1
    assert "constexpr int MYNN_LANES = 1;" in specialized_body
    assert "__syncwarp(lane_mask)" not in source
    assert "__shfl_sync(lane_mask" not in source
    assert "x(kte) = dp1(kte);" not in source
    assert "x(1) = rhs;" in source
    assert "rhs = r6_sub(x(k), r6_mul(cp1(k), rhs));" in source
    assert len(signature.split(",")) == len(specialized_signature.split(","))
    for name in hrrrv5._OPTIONS:
        assert f"/* {name} */" in specialized_signature
        assert f" {name} = " in specialized_body


def test_specialized_source_rejects_reordered_kernel_shape():
    with pytest.raises(ValueError, match="column body changed"):
        hrrrv5.specialize("unrecognized module")


def _column_case(cp, columns, levels, *, initflag):
    values = dict(hrrrv5._OPTIONS, initflag=initflag, restart=0, cycling=0, delt=1)
    values.update(ids=1, ide=columns + 1, jds=1, jde=2, kds=1, kde=levels + 1,
                  ims=1, ime=columns, jms=1, jme=1, kms=1, kme=levels,
                  its=1, ite=columns, jts=1, jte=1, kts=1, kte=levels)
    for name, metadata in mynn.ARGUMENTS.items():
        if name in values or name in ("errflg", "errmsg"):
            continue
        if metadata["dimensions"] and not mynn.assumed_extents(metadata):
            shape = mynn.argument_shape(metadata, values)
            dtype = cp.float32 if metadata["kind"] == "float" else cp.int32
            values[name] = cp.zeros(shape, dtype=dtype, order="F")
        elif not metadata["optional"]:
            values[name] = 0

    surface = {"dx": 180, "xland": 1, "ps": 100000, "ts": 288, "qsfc": 0.008,
               "ust": 0.25, "ch": 0.002, "wspd": 10, "znt": 0.1}
    for name, value in surface.items():
        values[name].fill(value)
    values["hfx"][::2] = 150
    values["hfx"][1::2] = -10
    values["qfx"][::2] = 3e-5
    height = cp.linspace(20, 18000, levels, dtype=cp.float32)[None, :, None]
    pressure = 100000 * cp.exp(-height * cp.float32(1.25e-4))
    exner = (pressure / 100000) ** cp.float32(0.2857)
    vapor = 0.008 * cp.exp(-height * cp.float32(4e-4))
    profiles = {"dz": cp.diff(height, prepend=cp.zeros((1, 1, 1), cp.float32), axis=1),
                "p": pressure, "pint": pressure, "exner": exner, "th": 288 + height * 0.003,
                "u": 8 + height * 0.0003, "v": -4 + height * 0.0002,
                "qv": vapor, "sqv": vapor, "qnc": 1e8, "qke": 0.1}
    profiles["tk"] = profiles["th"] * exner
    profiles["rho"] = pressure / (cp.float32(287.0) * profiles["tk"])
    for name, value in profiles.items():
        values[name][...] = value
    values["qc"][1::4, 2:5] = 1e-5
    return values


def test_four_lane_cuda_columns_keep_every_output_word(monkeypatch):
    cp = pytest.importorskip("cupy")
    try:
        if cp.cuda.runtime.getDeviceCount() < 1 or cp.cuda.runtime.is_hip:
            pytest.skip("The candidate needs a CUDA GPU")
    except cp.cuda.runtime.CUDARuntimeError as exc:
        pytest.skip(str(exc))
    monkeypatch.setenv("WOOF_HEX_MYNNEDMF_LANES", "4")
    monkeypatch.delenv("WOOF_HEX_MYNN_HRRRV5_COLUMNS", raising=False)
    base = mynn.MynnEdmfCuda(batch_columns=256)
    monkeypatch.setenv("WOOF_HEX_MYNN_HRRRV5_COLUMNS", "1")
    candidate = mynn.MynnEdmfCuda(batch_columns=256)
    for initflag, columns in ((1, 257), (0, 257), (0, 263)):
        base_args = _column_case(cp, columns, 59, initflag=initflag)
        candidate_args = _column_case(cp, columns, 59, initflag=initflag)
        if columns == 263:
            base_args.pop("mix_chem")
            candidate_args.pop("mix_chem")
        original = base.run(base_args)
        changed = candidate.run(candidate_args)
        assert candidate._hrrrv5_kernel is not None
        assert base.last_lane_width == 4 and candidate.last_lane_width == 1
        assert original.keys() == changed.keys()
        assert bool(cp.all(original["errflg"] == 0))
        assert bool(cp.all(cp.isfinite(original["pblh"])))
        for name, array in original.items():
            assert bool(cp.array_equal(array.view(cp.uint32), changed[name].view(cp.uint32))), name
