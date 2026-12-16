"""The global 4dvar driver differentiates the transport limiter's weights unless asked to hold them (WOOF-RDA 1.2.5).

Before 1.2.5 the weights were held by default for windows over 30 minutes. Held, the reverse of the shared inner-loop
model gave a first gradient of 2.6e21 on a 15-minute storm window, with the tuned reverse kernels on and off alike.
Runs without a card: the driver module needs a card stack to import, so its functions are read from the source.
"""
import ast
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "woof_rda/engines/global_4dvar/native_15km_8gpu_4dvar.py"


def _tree():
    return ast.parse(SRC.read_text(encoding="utf-8"))


def _function(name):
    fn = next((n for n in _tree().body if isinstance(n, ast.FunctionDef) and n.name == name), None)
    assert fn is not None, f"{name} is missing"
    ns = {}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(SRC), "exec"), ns)
    return ns[name]


def test_long_windows_no_longer_hold_the_limiter_by_themselves():
    frozen = _function("frozen_limiter_ad")
    for minutes in (15.0, 30.0, 60.0, 180.0):
        assert frozen(minutes, False, False) is False
        assert frozen(minutes, True, False) is True
        assert frozen(minutes, True, True) is False


def test_the_run_settings_use_it():
    main = next(n for n in _tree().body if isinstance(n, ast.FunctionDef) and n.name == "main")
    entries = [(k.value, v) for d in ast.walk(main) if isinstance(d, ast.Dict) for k, v in zip(d.keys, d.values)
               if isinstance(k, ast.Constant)]
    value = dict(entries)["freeze_fct_limiter_ad"]
    assert isinstance(value, ast.Call) and getattr(value.func, "id", None) == "frozen_limiter_ad"
