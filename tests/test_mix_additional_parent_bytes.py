"""Prepared complete generic bytes against independently captured old source."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tomllib

import pytest

from ishmael_retirement import requested_by_own_number, without_retired_line
from test_audit_parent_generic_bytes import without_import_capability_lines
from test_mix_selection_byte_controls import build_experiment, import_documents
from wrf_clock_lines import without_wrf_clock_lines
from woof_engine_spelling import engine_spelling


PARENT = "1077c6e8abe502aab59de103d7e6d70dbb8588a1"
MATRIX_SHA256 = "47f581f453640588e8cf72a132780570761ca60b8ce8cf627fc730c4c66a2583"
CASES = ("explicit_false", "short_false", "mixed_false_true", "omitted_theta")
FIXTURES = Path(__file__).parent / "fixtures/mix_additional_parent_controls"
_THETA_SUBSTITUTION = (
    b"#   use_theta_m 1 (moist potential temperature (theta_m) prognostic) -> "
    b"use_theta_m 0 (dry potential temperature)\n")
_THETA_LINE = "\nuse_theta_m = 1\n"


@pytest.mark.parametrize("parsed", (False, True))
@pytest.mark.parametrize("case", CASES)
def test_generic_false_and_omitted_theta_bytes_match_original_parent(case, parsed, tmp_path):
    matrix_bytes = (FIXTURES / "matrix.json").read_bytes()
    assert hashlib.sha256(matrix_bytes).hexdigest() == MATRIX_SHA256
    matrix = json.loads(matrix_bytes)
    assert matrix["schema"] == "mix-parent-additional-inputs-v1"
    assert matrix["audit_parent"] == PARENT
    assert set(matrix["cases"]) == set(CASES)
    pins = json.loads((FIXTURES / "historical-pins.json").read_bytes())
    assert pins["mode"] == "baseline" and pins["audit_parent"] == PARENT
    assert pins["matrix_sha256"] == MATRIX_SHA256
    pin = pins["cases"][case]
    relative = Path(pin["file"])
    assert len(relative.parts) == 1 and relative.suffix == ".toml"
    expected = (FIXTURES / relative).read_bytes()
    assert len(expected) == pin["bytes"]
    assert hashlib.sha256(expected).hexdigest() == pin["sha256"]
    row = deepcopy(matrix["cases"][case])
    row["input"] = requested_by_own_number(row["input"])
    # The recorded parent wrote RTE+RRTMGP for radiation 4 on its own; since
    # 539078db02 an import that says nothing keeps WRF's RRTMG, so it is asked.
    emitted, _ = import_documents(tmp_path, row, parsed=parsed, rrtmg_variant="rte-rrtmgp")
    # The pinned parent predates the 2.8.9 D8 fixed-step clock block and the
    # eclipse and HAILCAST lines every import states since d4ce97c6bbc and
    # 97e9a3ca061; the sibling byte controls take out exactly those lines
    # (wrf_clock_lines, test_audit_parent_generic_bytes).
    expected = without_retired_line(expected)
    candidate = engine_spelling(without_wrf_clock_lines(without_import_capability_lines(emitted)))
    if case == "omitted_theta":
        # The pair omits &dynamics use_theta_m.  The parent booked WRF's V4
        # default (moist theta) as a substitution to dry theta; since
        # bfc7f4d09d the engine runs theta_m, so the import keeps WRF's 1.
        # Exactly that header row and that one line, once each.
        assert expected.count(_THETA_SUBSTITUTION) == 1
        expected = expected.replace(_THETA_SUBSTITUTION, b"")
        assert candidate.count(_THETA_LINE) == 1
        candidate = candidate.replace(_THETA_LINE, "\n", 1)
    else:
        assert _THETA_SUBSTITUTION not in expected
    assert candidate.encode("utf-8") == expected
    exp = build_experiment(tomllib.loads(emitted), source="original generic bytes")
    assert [domain.run.mix_full_fields for domain in exp.domains] == [True, True]
