"""The inner-loop reverse holds the transport limiter's bounds along the trajectory by default (WOOF-RDA 1.2.6).

The bounds are each cell's least and greatest value over itself and its neighbours. Their reverse gives the whole
derivative to the one neighbour that holds the bound. On a 15-minute window of a summer storm (129,042 cells, surface
stations only) the first gradient read 181,345 along its own direction against centred differences of 78,600 to
81,500, one rain-shaft column's vapour gradient 7.2e8 against 6.3e5 elsewhere; with the bounds held the two agree
within 3.0e-3 at step 0.3. Holding the limiter's weights as well (freeze_fct_limiter_ad) stays experimental and off.
Runs without a card: the engine and model modules need a card stack to import, so their functions are read from
the source.
"""
import ast
import types
import typing
from pathlib import Path

PKG = Path(__file__).resolve().parents[1] / "woof_rda"
FOURDVAR = PKG / "engines/fourdvar"
ROUTES = ("engines/fourdvar/runner.py", "engines/fourdvar/distributed_4dvar.py",
          "engines/global_4dvar/native_15km_8gpu_4dvar.py")
BOUNDS = "fct_minmax_source_elem_v841"
FIVE = {BOUNDS, "fct_vertical_low_order_v841", "fct_horizontal_low_order_scale_elem_v841",
        "fct_limit_horizontal_elem_v841", "fct_limit_vertical_elem_v841"}


def _module_parts(rel, names):
    tree = ast.parse((FOURDVAR / rel).read_text(encoding="utf-8"))
    body = []
    for n in tree.body:
        if isinstance(n, ast.FunctionDef) and n.name in names:
            body.append(n)
        elif isinstance(n, ast.AnnAssign) and getattr(n.target, "id", None) in names:
            body.append(n)
    found = {getattr(n, "name", None) or n.target.id for n in body}
    assert found == set(names), f"{rel}: missing {set(names) - found}"
    ns = {"FrozenSet": typing.FrozenSet, "os": __import__("os")}
    exec(compile(ast.Module(body=body, type_ignores=[]), rel, "exec"), ns)
    return ns


def _class_method(rel, cls, name):
    tree = ast.parse((FOURDVAR / rel).read_text(encoding="utf-8"))
    c = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls)
    fn = next((n for n in c.body if isinstance(n, ast.FunctionDef) and n.name == name), None)
    assert fn is not None, f"{cls}.{name} is missing"
    return fn


def test_which_kernels_hold_the_limiter():
    ns = _module_parts("tuned_dycore_ad.py", ("FCT_LIMITER_KERNELS", "FCT_BOUNDS_KERNELS", "fct_held_kernels"))
    held = ns["fct_held_kernels"]
    assert held(False, False) == frozenset()
    assert held(False, True) == frozenset({BOUNDS})
    assert held(True, False) == held(True, True) == frozenset(FIVE)


def test_the_engine_asks_per_kernel_at_every_site():
    src = (FOURDVAR / "tuned_dycore_ad.py").read_text(encoding="utf-8")
    eng = next(n for n in ast.parse(src).body if isinstance(n, ast.ClassDef) and n.name == "PrunedSnapshotHbmAdjointEngine")
    reads = [n for n in ast.walk(eng) if isinstance(n, ast.Attribute) and n.attr == "freeze_fct_limiter_ad"
             and isinstance(n.ctx, ast.Load) and getattr(n.value, "id", None) == "self"]
    frz = next((n for n in eng.body if isinstance(n, ast.FunctionDef) and n.name == "_frz"), None)
    assert frz is not None, "PrunedSnapshotHbmAdjointEngine._frz is missing"
    inside = {id(n) for n in ast.walk(frz)}
    assert reads and all(id(n) in inside for n in reads), "the engine reads the weights switch outside _frz"
    # the suite and the hex fallback both get the per-kernel answer
    kw = [k for n in ast.walk(eng) if isinstance(n, ast.Call) for k in n.keywords if k.arg == "freeze_fct_limiter_ad"]
    assert kw and all(ast.unparse(k.value) == "self._frz(kname)" for k in kw)
    fallback = [d for d in ast.walk(eng) if isinstance(d, ast.Dict)
                and any(isinstance(k, ast.Constant) and k.value == "assume_geometry_static" for k in d.keys)]
    assert fallback and all(any(isinstance(k, ast.Constant) and k.value == "freeze_fct_limiter_ad" for k in d.keys)
                            for d in fallback)
    init = _class_method("tuned_dycore_ad.py", "PrunedSnapshotHbmAdjointEngine", "__init__")
    assert "hold_fct_bounds_ad" in [a.arg for a in init.args.kwonlyargs]


def test_the_model_holds_the_bounds_unless_told_not_to(monkeypatch):
    on = _module_parts("tuned_compiled_model.py", ("_hold_fct_bounds_on",))["_hold_fct_bounds_on"]
    monkeypatch.delenv("WOOF_RDA_HOLD_FCT_BOUNDS", raising=False)
    assert on() is True
    for word in ("0", "false", "no", "off"):
        monkeypatch.setenv("WOOF_RDA_HOLD_FCT_BOUNDS", word)
        assert on() is False
    monkeypatch.setenv("WOOF_RDA_HOLD_FCT_BOUNDS", "1")
    assert on() is True
    init = _class_method("tuned_compiled_model.py", "TunedCompiledHrrrv5Model", "__init__")
    names = [a.arg for a in init.args.kwonlyargs]
    default = init.args.kw_defaults[names.index("hold_fct_bounds_ad")]
    assert isinstance(default, ast.Constant) and default.value is None       # None: the switch above decides
    get = _class_method("tuned_compiled_model.py", "TunedCompiledHrrrv5Model", "_get_engine")
    assert any(k.arg == "hold_fct_bounds_ad" for n in ast.walk(get) if isinstance(n, ast.Call) for k in n.keywords)


def test_every_route_passes_the_recipes_word():
    for rel in ROUTES:
        tree = ast.parse((PKG / rel).read_text(encoding="utf-8"))
        calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "InnerLoopModel"]
        assert calls, rel
        for call in calls:
            kw = [k for k in call.keywords if k.arg == "hold_fct_bounds_ad"]
            assert kw, rel
            get = lambda c: eval(compile(ast.Expression(kw[0].value), "<kw>", "eval"), {}, {"m_cfg": c, "cfg": c})
            assert get({}) is None                                   # no word in the recipe: the model's default
            assert get({"hold_fct_bounds_ad": False}) is False


def _record(**attrs):
    fn = _class_method("inner_physics_model.py", "InnerPhysicsCompiledHrrrv5Model", "_record_inner_physics")
    ns = {"List": list}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), "inner_physics_model.py", "exec"), ns)
    model = types.SimpleNamespace(
        use_tempo=True, smooth_switches=True, use_lagged_heating=True, tempo_ad_mode="full", use_zero_tape_tempo=True,
        enable_pbl=True, freeze_pbl_diff_coeff_ad=False, freeze_pbl_mom_diff_coeff_ad=False, enable_lsm=True,
        enable_rad=True, metrics={}, **attrs)
    ns["_record_inner_physics"](model)
    return model.inner_window_differentiated_physics


def test_the_receipt_names_what_is_held():
    assert "transport limiter bounds held" in _record(hold_fct_bounds_ad=True, freeze_fct_limiter_ad=False)[0]
    assert "transport limiter weights held" in _record(hold_fct_bounds_ad=True, freeze_fct_limiter_ad=True)[0]
    assert _record(hold_fct_bounds_ad=False, freeze_fct_limiter_ad=False)[0] == "MPAS-A v8.4.1 nonhydrostatic RK3"
