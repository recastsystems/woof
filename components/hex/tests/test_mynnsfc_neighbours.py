"""MYNN-SFC on the card: a column's answer does not depend on the columns beside it.

The pinned v6.0.0 kernel lost the stability correction over snow and sea ice in unstable air when a neighbouring column
was stable (z/L, psi_m and psi_h came back 0): the compiler built its helper calls wrongly. The strict hrrrv5 forecast
then differed from native RRFS-MPAS from the first step wherever snow lay under unstable air.
"""
from __future__ import annotations

import numpy as np
import pytest

from woof.hex.mpasphys.rrfs import sf_mynnsfc_v600 as v600, sf_mynnsfc_v610 as v610


def columns(module, n=4096):
    """Mixed ground and air: bare land, snow, sea ice and water; stable, near neutral and unstable."""
    rng = np.random.default_rng(600)
    fields = np.zeros((len(module.FIELDS), n), np.float32)
    ground = np.arange(n) % 4
    air = 268.0 + 6.0 * rng.random(n)
    pressure = 99000.0
    wind = 1.0 + 12.0 * rng.random(n)
    values = dict(
        u3d=wind, u3d2=1.1 * wind, dz8w=18.0, dz8w2=30.0, t3d=air, th3d=air * (1.0e5 / pressure) ** (2.0 / 7.0),
        qv3d=2.0e-3, p3d=pressure, rho3d=pressure / (287.0 * air), psfcpa=99100.0, dx=3000.0, mavail=1.0,
        znt=np.where(ground == 3, 1.0e-4, 0.2), ust=1.0e-4, tsk=air + 8.0 * (rng.random(n) - 0.5),
        snowh=np.where(ground == 1, 0.3, 0.0), xice=np.where(ground == 2, 0.8, 0.0),
        xland=np.where(ground == 3, 2.0, 1.0))
    for name, value in values.items():
        fields[module.FIELDS.index(name)] = value
    return fields


def test_the_pinned_kernel_is_built_without_helper_calls():
    source = v600.cuda_source()
    assert not v600._HELPER_CALL.search(source)
    # Only the three column schemes stay calls, and not one statement of the pinned text changes.
    for part in ("land", "water", "ice"):
        assert f"__device__ __noinline__ void m_{part}_mynnsfc_{part}(" in source
    assert v600.inline_helpers(v600.SOURCE).replace("__forceinline__", "__noinline__") == v600.SOURCE.replace(
        "__forceinline__", "__noinline__")
    with pytest.raises(ValueError, match="no land, water or ice helper"):
        v600.inline_helpers(source)


@pytest.mark.gpu
@pytest.mark.parametrize("module", [v600, v610], ids=["v6.0.0", "v6.1.0"])
def test_a_column_does_not_follow_its_neighbours(module):
    cp = pytest.importorskip("cupy")
    names = dict.fromkeys(module.OPTIONS, 0)
    names.update(sf_mynn_sfcflux_land=1, isfflx=1, flag_iter=1, flagc_lsm=3)
    options = cp.asarray([names[name] for name in module.OPTIONS], cp.int32)

    def answer(fields):
        packed = cp.asarray(np.ascontiguousarray(fields))
        module.run_packed(packed, options, xice_threshold=np.float32(0.02), itimestep=1, initflag=1)
        return cp.asnumpy(packed)

    fields = columns(module)
    together = answer(fields)
    # 32 copies side by side fill a launch block's lane group, so every neighbour is the column itself.
    alone = answer(np.repeat(fields, 32, axis=1))[:, ::32]
    row = {name: module.FIELDS.index(name) for name in ("br", "zol", "snowh")}
    snow_unstable = (fields[row["snowh"]] > 0.0) & (alone[row["br"]] < 0.0)
    assert snow_unstable.sum() > 100
    assert (alone[row["zol"]][snow_unstable] < 0.0).all()
    differ = (together.view(np.uint32) != alone.view(np.uint32)).any(axis=0)
    assert not differ.any(), f"{int(differ.sum())} of {differ.size} columns follow their neighbours"
