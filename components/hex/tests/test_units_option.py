"""One unit system for every picture of a view, and an option that says which (woof.hex.render_door.set_units)."""

from __future__ import annotations

import argparse
import os

from woof.hex import products_door, render_door


def test_one_word_sets_the_units_of_every_picture(monkeypatch):
    parser = argparse.ArgumentParser()
    products_door.add_products_arguments(parser)
    monkeypatch.setenv(render_door.UNITS_ENV, "us")
    seen = []
    monkeypatch.setattr(products_door, "_run_products", lambda args: seen.append(os.environ.get(render_door.UNITS_ENV)))
    for words in (["run"], ["run", "--units", "metric"], ["run", "--units", "auto"]):
        products_door.run_products(parser.parse_args(words))
    assert seen == ["us", "metric", None]
