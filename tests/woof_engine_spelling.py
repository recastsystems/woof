"""The engine's spelling of an emitter's comment header, for byte controls pinned at engine commits.

Recast WOOF's config emitters (``woof domain``, ``woof import-namelist``) name WOOF in the comment header
they write ("# woof experiment translated from WRF namelists by `woof import-namelist`", "Emitted by
`woof domain`", "woof/experiment.py derives them"), where the historical controls these tests pin were
emitted by the engine and say gpuwm (the command, the module path, the home folder ``~/.gpuwm``).  Only comment
lines move; every setting line is still compared byte for byte.

``woof_spelling`` goes the other way for retained engine *source* a test executes beside the live package
(tests/data/source_adapter_pairing_baseline.py.gz): the retained bytes stay pinned by their SHA-256 and say
``from gpuwm.source_authorities import ...``, which no WOOF install can import, and their user-facing strings
name the engine where the live module, renamed by the assembly, names WOOF.  It applies the assembly's own
name rules for the spellings such a source carries: the module and command word gpuwm -> woof (never a schema
id such as ``gpuwm.run-plan.v1``), the hex distribution gpuwm-hex -> "woof hex", and the brand ArWen ->
WOOF-ArWen (not before a hyphen, a version, "physics" or "Global").

``engine_module_bytes`` reads a renamed module back as the engine's bytes, for a pin the engine took on it.
"""
from __future__ import annotations

import re

_COMMENT = re.compile(r"(?m)^#.*$")
_PRODUCT = re.compile(r"(?<![\w-])woof\b")


def engine_spelling(text: str) -> str:
    return _COMMENT.sub(lambda line: _PRODUCT.sub("gpuwm", line.group(0)), text)


_HEX = re.compile(r"(?<![\w/.-])gpuwm-hex(?![\w-]|\.[a-z])")
_ENGINE = re.compile(r"(?<![\w-])gpuwm\b(?![\w.-]*[./]v\d)")
_BRAND = re.compile(r"(?<![\w-])(?:(an) )?ArWen\b(?![-\d]| \d| physics\b| Global\b)")


def woof_spelling(source: str) -> str:
    source = _HEX.sub("woof hex", source)
    source = _ENGINE.sub("woof", source)
    return _BRAND.sub(lambda m: "a WOOF-ArWen" if m.group(1) else "WOOF-ArWen", source)


def engine_module_bytes(data: bytes) -> bytes:
    """A renamed module read back as the engine's bytes (woof -> gpuwm, WOOF_ settings -> GPUWM_), for pins the
    engine took on a module the rename moves only by those names and, in comments, the product names WOOF-ArWen
    and woof hex (tools/ad/regional/gen_thompson.py does the same)."""
    data = data.replace(b"WOOF-ArWen", b"ArWen").replace(b"woof hex", b"gpuwm-hex")
    data = re.sub(rb"(?<![\w-])woof\b", b"gpuwm", data)
    return re.sub(rb"(?<![A-Za-z0-9_])WOOF_", b"GPUWM_", data)
