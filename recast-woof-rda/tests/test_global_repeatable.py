"""The global driver's gradient is the same bits on every run (WOOF-RDA 1.2.7). Runs without a card.

On the 1.2.7 release card two runs of the 60 km globe from the same build and inputs started from the same cost and
then took different gradients, and ended at different analyses. The driver's reverse added with float atomics
(``cupyx.scatter_add``) in the order the card's threads arrived: the observation operators' interpolation transposes,
the wind and density transposes of the state map, and the control transform's edge and node transposes; the node
gradients were cuSPARSE products, whose summation order cupyx does not fix. Every one of these now sums in one fixed
order (``woof_rda.engines.det_scatter``; the card-side checks are in ``test_global_repeatable_gpu.py``).

These checks read the source (the engine modules need a card stack to import): no float atomic scatter and no
cuSPARSE product is left on the global cost and gradient path, and the log and receipt carry a digest of every
gradient and the exact cost, so two runs compare word for word from their own output.
"""
import ast
import hashlib
from pathlib import Path

import numpy as np

PKG = Path(__file__).resolve().parents[1] / "woof_rda/engines/global_4dvar"
DRIVER = PKG / "native_15km_8gpu_4dvar.py"
OBS_OPS = PKG / "global_obs_ops.py"
# Not on this driver's path: gfs17_window_adapter.py and solver.py are the GFS v17 window route.
GRADIENT_PATH = (DRIVER, OBS_OPS)


def _tree(path):
    return ast.parse(path.read_text(encoding="utf-8"))


def _dotted(node):
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
    return ".".join(reversed(parts))


def _order_dependent_calls(path, src=None):
    """Calls whose summation order on the card is the order threads arrive (or is not promised)."""
    bad = []
    tree = _tree(path) if src is None else ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            name = _dotted(node.func)
            last = name.rsplit(".", 1)[-1]
            if last == "scatter_add":                                   # cupyx.scatter_add: float atomics
                bad.append(f"{path.name}:{node.lineno} {name}")
            elif name.endswith("add.at") and not name.startswith("np."):  # cupy.add.at / xp.add.at
                bad.append(f"{path.name}:{node.lineno} {name}")
            elif last in ("csr_matrix", "csc_matrix", "coo_matrix") and not name.startswith(("sp.", "scipy.")):
                bad.append(f"{path.name}:{node.lineno} {name}")                # a card sparse matrix: cuSPARSE
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            mods = [a.name for a in node.names] + ([node.module] if isinstance(node, ast.ImportFrom) and node.module else [])
            for m in mods:
                if m == "cupyx" or m.startswith("cupyx.scipy.sparse"):
                    bad.append(f"{path.name}:{node.lineno} import {m}")
    return bad


def test_no_order_dependent_sum_on_the_global_gradient_path():
    bad = [b for p in GRADIENT_PATH for b in _order_dependent_calls(p)]
    assert bad == [], "order-dependent sums left on the global 4D-Var path:\n" + "\n".join(bad)


def test_the_scan_sees_what_it_should():
    src = (
        "import cupyx\nimport numpy as np\nimport cupyx.scipy.sparse as cpx_sp\n"
        "cupyx.scatter_add(a, i, v)\nnp.add.at(a, i, v)\nxp.add.at(a, i, v)\ncpx_sp.csr_matrix(m)\n"
    )
    got = sorted(g.split(" ", 1)[1] for g in _order_dependent_calls(Path("probe.py"), src))
    assert got == sorted(
        ["import cupyx", "import cupyx.scipy.sparse", "cupyx.scatter_add", "xp.add.at", "cpx_sp.csr_matrix"]
    )


def _load(path, name, ns):
    fn = next(n for n in _tree(path).body if isinstance(n, ast.FunctionDef) and n.name == name)
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(path), "exec"), ns)
    return ns[name]


def test_the_gradient_digest_is_the_sha256_of_its_float64_words():
    digest = _load(DRIVER, "grad_digest", {"np": np, "hashlib": hashlib})
    g = np.random.default_rng(3).standard_normal(1001)
    d = digest(g)
    assert d == hashlib.sha256(g.astype(np.float64).tobytes()).hexdigest()[:16]
    assert digest(g.copy()) == d and digest(g.astype(np.float32).astype(np.float64)) != d
    h = g.copy()
    h.view(np.uint64)[500] ^= np.uint64(1)                     # one bit of one word
    assert digest(h) != d


def test_every_gradient_and_cost_the_driver_reports_carries_its_digest_and_exact_value():
    main = next(n for n in _tree(DRIVER).body if isinstance(n, ast.FunctionDef) and n.name == "_worker_main")
    entries = [
        n for n in ast.walk(main)
        if isinstance(n, ast.Dict) and any(isinstance(k, ast.Constant) and k.value == "iter" for k in n.keys)
    ]
    assert len(entries) == 3                                    # iter 0, a full iteration, a final forward-only one
    for d in entries:
        keys = {k.value for k in d.keys if isinstance(k, ast.Constant)}
        assert "J_exact" in keys, keys
        gn = next(v for k, v in zip(d.keys, d.values) if isinstance(k, ast.Constant) and k.value == "gnorm")
        if not (isinstance(gn, ast.Constant) and gn.value is None):   # an entry with a gradient
            assert "grad_sha" in keys, keys
    logged = [
        n for n in ast.walk(main)
        if isinstance(n, ast.JoinedStr) and any(isinstance(v, ast.Constant) and "g_sha=" in str(v.value) for v in n.values)
    ]
    assert len(logged) == 2                                     # the iter=0 line and every L-BFGS iteration line
    rec = [n for n in ast.walk(main) if isinstance(n, ast.Dict)
           and any(isinstance(k, ast.Constant) and k.value == "J_final" for k in n.keys)]
    assert rec and any(isinstance(k, ast.Constant) and k.value == "J_final_exact" for k in rec[0].keys)


def test_the_numpy_observation_adjoints_still_add_in_index_order():
    from woof_rda.engines.global_4dvar.global_obs_ops import interp_2d_adj, interp_3d_adj

    rng = np.random.default_rng(9)
    n_obs, n_cells, nz, k = 5000, 7, 4, 3
    hi = rng.integers(0, n_cells, (n_obs, k))
    hw = rng.random((n_obs, k)).astype(np.float32)
    kl = rng.integers(0, nz - 1, n_obs)
    kh = kl + 1
    wl = rng.random(n_obs).astype(np.float32)
    wh = (1 - wl).astype(np.float32)
    y = rng.standard_normal(n_obs).astype(np.float32)

    want2 = np.zeros(n_cells, np.float32)
    np.add.at(want2, hi.reshape(-1), (y[:, None] * hw).reshape(-1))
    assert interp_2d_adj(y, n_cells, hi, hw).tobytes() == want2.tobytes()

    want3 = np.zeros((nz, n_cells), np.float32)
    np.add.at(want3, (np.repeat(kl, k), hi.reshape(-1)), ((y * wl)[:, None] * hw).reshape(-1))
    np.add.at(want3, (np.repeat(kh, k), hi.reshape(-1)), ((y * wh)[:, None] * hw).reshape(-1))
    assert interp_3d_adj(y, (nz, n_cells), hi, hw, kl, kh, wl, wh).tobytes() == want3.tobytes()
