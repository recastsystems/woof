# SPDX-License-Identifier: Apache-2.0
"""Every option request_options hands the forecast door is a keyword installed() takes (CPU)."""
import ast
import inspect
from pathlib import Path

from woof.hex.drivers import samehost_forecast_v841 as samehost


def _returned_keys(function_name):
    tree = ast.parse(Path(samehost.__file__).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == function_name:
            for sub in ast.walk(node):
                if isinstance(sub, ast.Return) and isinstance(sub.value, ast.Dict):
                    return {k.value for k in sub.value.keys if isinstance(k, ast.Constant)}
    raise AssertionError(f"{function_name} returns no literal dict")


def test_every_request_option_is_an_installed_keyword():
    keys = _returned_keys("request_options")
    assert "tables" in keys and "devices" in keys
    accepted = set(inspect.signature(samehost.installed).parameters)
    assert keys <= accepted, sorted(keys - accepted)
