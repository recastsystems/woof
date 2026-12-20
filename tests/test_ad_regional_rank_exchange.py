"""Check corners, overwritten ghosts, staggered planes and shared faces."""
import numpy as np
import pytest

from woof.ad.regional.rank_exchange import exchange_ad, exchange_tl
from tilestream.multigpu import plan_split


@pytest.mark.parametrize("periodic", [False, True])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_corner_transpose(periodic, dtype):
    specs = plan_split(518, 380, 8, gx=2, gy=2, periodic=periodic)
    rng = np.random.default_rng(19)

    def fields():
        return [{k: rng.integers(-4, 5, (sp.cny + int(k == 'v'), sp.cnx + int(k == 'u'))).astype(dtype)
                 for k in ('u', 'v', 'mup')} for sp in specs]

    def dot(a, b):
        return sum(np.sum(ra[k] * rb[k], dtype=np.float64)
                   for ra, rb in zip(a, b) for k in ra)

    x, y = fields(), fields()
    tx = [{k: v.copy() for k, v in r.items()} for r in x]
    exchange_tl(specs, tx, 49)
    assert np.array_equal(tx[0]['mup'][-8:, -8:], x[3]['mup'][8:16, 8:16])
    left = dot(tx, y)
    assert left != dot(x, y)
    exchange_ad(specs, y, 49)
    assert left == dot(x, y)
