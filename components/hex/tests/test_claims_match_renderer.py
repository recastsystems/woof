"""Every optional ensemble product the package can ask for is one the bundled renderer draws.

THE BREAKAGE THIS PREVENTS (woof hex 0.7.8, 16 Dec 2026): ``--ensemble-percentiles`` was announced while the bundled
rw_wrfbatch had no percentile code.  The tests asked the installed woof for its percentile levels, never the renderer the
wheel carries, so they passed and the wheel made no percentile map on any woof.
"""

from __future__ import annotations

import re
import subprocess
from importlib import metadata
from pathlib import Path

import pytest

import woof.hex
from woof.hex import ensemble_products

PACKAGE = Path(woof.hex.__file__).resolve().parent
QUESTION = "--ensemble-products-abi"


def bundled(tool: str) -> Path | None:
    """The helper the installed woof hex wheel carries: tests/conftest.py puts this tree's src first, which bundles none."""

    try:
        binary = Path(metadata.distribution("woof hex").locate_file(f"woof/hex/libexec/{tool}"))
    except metadata.PackageNotFoundError:
        return None
    return binary if binary.is_file() else None


def asked_tokens() -> dict[str, set[str]]:
    """{module: the words it looks for in the renderer's answer}, for every module that asks the question."""

    found = {}
    for path in sorted(PACKAGE.rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        if f'"{QUESTION}"' not in text:
            continue
        tokens = set(re.findall(r'"([a-z0-9-]+)" not in abi', text))
        for group in re.findall(r"for token in \(([^)]*)\) if token not in abi", text):
            tokens |= set(re.findall(r'"([a-z0-9-]+)"', group))
        if path.name == "ensemble_products.py":
            tokens |= set(ensemble_products.OPTIONAL_RENDER_PRODUCTS)
        found[path.relative_to(PACKAGE).as_posix()] = tokens
    return found


def test_every_module_that_asks_the_renderer_names_what_it_needs():
    """A new module that asks the question in other words is caught here, not left out of the comparison below."""

    modules = asked_tokens()
    assert "ensemble_products.py" in modules
    assert all(modules.values()), {name for name, tokens in modules.items() if not tokens}


@pytest.mark.parametrize("tool", ["rw_wrfbatch", "rw_ensbatch"])
def test_the_bundled_renderer_draws_every_optional_product(tool):
    binary = bundled(tool)
    if binary is None:
        pytest.skip(f"no installed woof hex wheel here carries {tool} (a source checkout alone); the release suite runs on the wheel")
    drawn = set(subprocess.run([str(binary), QUESTION], capture_output=True, text=True, check=True, timeout=60).stdout.split())
    missing = {name: sorted(tokens - drawn) for name, tokens in asked_tokens().items() if tokens - drawn}
    assert not missing, f"the bundled {tool} does not draw {missing}"
