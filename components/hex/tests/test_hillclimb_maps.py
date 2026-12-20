# SPDX-License-Identifier: Apache-2.0
"""Signed change and change of absolute error are different fields."""

import numpy as np
import pytest

from woof.hex.hillclimb import maps, tools


def test_absolute_error_sign_and_mask():
    x = np.array([[0., 8., 5., 2.]])
    y = np.array([[1., 9., 1., np.nan]])
    t = np.array([[3., 4., 2., 3.]])
    result = maps.fields(x, y, t, np.array([[1, 1, 0, 1]]))
    np.testing.assert_array_equal(result["change"][0, :2], [1, 1])
    np.testing.assert_array_equal(result["error_change"][0, :2], [-1, 1])
    for a in result.values():
        assert np.isnan(a[0, 2:]).all()
    with pytest.raises(ValueError, match="no common"):
        maps.fields(x, y, t, np.zeros_like(x))
    with pytest.raises(ValueError, match="grids differ"):
        maps.fields(x, y.T, t)


def test_map_tool_is_discoverable_and_refuses_unsealed_runs(tmp_path):
    result = tools.call("maps", {"base": str(tmp_path), "trial": str(tmp_path), "case": "c-2025010600",
                                  "out": str(tmp_path / "result")})
    assert result["isError"] and "receipt.json" in result["content"][0]["text"]
    assert not (tmp_path / "result").exists()


def test_map_cli_keeps_native_messages_out_of_json(monkeypatch, capfd):
    import json
    import os
    from types import SimpleNamespace

    def renderer(**kwargs):
        os.write(1, b"RENDERED native example\n")
        return {"maps": ["test"]}

    args = SimpleNamespace(**dict.fromkeys(maps.PROPS))
    monkeypatch.setattr(maps, "maps", renderer)
    assert maps._run(args) == 0
    captured = capfd.readouterr()
    assert json.loads(captured.out) == {"maps": ["test"]}
    assert "RENDERED" in captured.err
