"""The columns of a group stay together after a search loop (woof.loop_exits, and the kernels written with one way out)."""
import itertools
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from woof.loop_exits import ONE_WAY_OUT, _one_test, one_test_exits, one_way_out

KERNELS = Path(__file__).resolve().parents[1] / "woof" / "core" / "kernels"
HOLDERS = sorted(p for p in KERNELS.iterdir() if p.suffix in (".cu", ".cuh")
                 and re.search(r"\bmelti\s*=\s*true", p.read_text(encoding="utf-8")))


def test_every_scheme_with_the_search_is_found():
    assert len(HOLDERS) >= 17


@pytest.mark.parametrize("path", HOLDERS, ids=lambda p: p.name)
def test_no_search_leaves_its_loop_behind_a_short_cut(path):
    text = path.read_text(encoding="utf-8")
    new = one_test_exits(text)
    assert one_test_exits(new) == new
    for found in re.finditer(r"\bmelti\s*=\s*true", new):
        if not re.match(r"[^{}]*?\b(?:break|goto\s+\w+)\s*;", new[found.end():found.end() + 200].lstrip(" ;")):
            continue
        head = new[new.rindex("if", 0, found.start()):found.start()]
        assert "&&" not in head and "||" not in head, head
    # nothing but conditions moved
    assert len(new.splitlines()) >= len(text.splitlines()) - 2 * len(re.findall(r"melti\s*=\s*true", text))


def test_the_answer_is_the_same_for_every_case():
    condition = "t > 273.15f && (lq & 1) && ((lu & 2) || (lu & 4) || lh[k + 1])"
    single = _one_test(condition)
    assert "&&" not in single and "||" not in single
    asked = single.replace("(int)", "int").replace("273.15f", "273.15").replace("lh[k + 1]", "lh")
    for t, lq, lu, lh in itertools.product((270.0, 280.0), range(4), range(8), (0, 1)):
        assert bool(eval(asked)) == bool(t > 273.15 and lq & 1 and (lu & 2 or lu & 4 or lh)), (t, lq, lu, lh)


def test_a_condition_that_does_more_than_read_is_refused():
    with pytest.raises(ValueError, match="does more than read"):
        one_test_exits("for (;;) { if (a[k] && next(k)) { melti = true; break; } }")


def test_a_text_of_another_package_is_never_stopped(monkeypatch, capsys):
    """THE BREAKAGE THIS PREVENTS: woof hex's Thompson text writes its levels with tc_sub() and tc_add(), and every forecast
    with it ended at the first reflectivity.  Those two are read; a search that cannot be read is compiled as written."""
    from woof import fp32
    monkeypatch.setattr(fp32, "_plain", lambda: False)
    search = "for (;;) { if ((temp[0+tc_sub(k,(kts))*(1)]>273.15f) && %s) { melti = true; break; } }"
    read = fp32.source_for(search % "l_qr[tc_add(k,1)]")
    assert "&&" not in read and "tc_sub(k,(kts))" in read and capsys.readouterr().err == ""
    left = search % "next(k)"
    assert fp32.source_for(left) == left
    assert "stays as it is written" in capsys.readouterr().err


def test_strict_numerics_compiles_the_same_searches(monkeypatch):
    from woof import fp32
    text = (KERNELS / "refl.cu").read_text(encoding="utf-8")
    monkeypatch.setattr(fp32, "_plain", lambda: False)
    new = fp32.source_for(text)
    assert new != text and new == one_test_exits(text)


def test_a_wrf_exact_process_compiles_the_same_searches():
    """THE BREAKAGE THIS PREVENTS: ``GPUWM_WRF_EXACT=1`` installs its own compile boundary, which passed the text on as written,
    so its columns could part on a card before compute capability 10.0.  Both compile routes, in a process of its own."""
    code = """
import types
from woof import fp32, wrf_exact
seen = []
class Program:
    def __init__(self, src): self.src = src
    def compile(self, options=(), log_stream=None): pass
compiler = types.SimpleNamespace(_NVRTCProgram=Program,
    _compile_with_cache_cuda=lambda source, options, *a, **k: seen.append((source, options)),
    compile_using_nvrtc=lambda source, options=(), *a, **k: seen.append((source, options)))
wrf_exact.install(compiler)
text = open(KERNEL, encoding='utf-8').read()
compiler._compile_with_cache_cuda(text, ('--ftz=true',)); compiler.compile_using_nvrtc(text)
assert [s for s, _ in seen] == [fp32.one_test(text)] * 2 and seen[0][0] != text
assert '--ftz=false' in seen[0][1] and '--ftz=true' not in seen[0][1]
""".replace("KERNEL", repr(str(KERNELS / "refl.cu")))
    subprocess.run([sys.executable, "-c", code], check=True, cwd=KERNELS.parents[2],
                   env={**os.environ, "GPUWM_WRF_EXACT": "1", "GPUWM_NUMERICS": "strict"})


@pytest.mark.parametrize("unit", ONE_WAY_OUT)
def test_a_unit_an_adjoint_is_built_from_is_ended_by_a_flag_in_every_run(monkeypatch, unit):
    """Their files keep their bytes; the text a run compiles has no ``break`` where the machine code would leave a loop
    from inside a skip."""
    from woof import fp32
    held = ONE_WAY_OUT[unit]
    text = (KERNELS / (unit.partition("#")[0] + (".cuh" if "/" in unit else ".cu"))).read_text(encoding="utf-8")
    assert [text.count(written) for written, _ in held] == {"thompson": [3], "thompson#decade": [2, 2], "noahmp_gfs/noahmp_gfs_gen": [2, 1, 1, 1, 1, 1]}.get(unit, [1] * len(held))
    monkeypatch.setattr(fp32, "_plain", lambda: False)
    new = fp32.source_for(text)
    assert not any(written in new for written, _ in held) and one_way_out(new) == new
    ended = sum(text.count(written) * (written.count("break;") - single.count("break;"))
                for key in ONE_WAY_OUT if key.partition("#")[0] == unit.partition("#")[0] for written, single in ONE_WAY_OUT[key])
    assert ended and new.count("break;") == text.count("break;") - ended


#: Searches written with one way out in the file itself: (file, how often `break;` or an early return may still leave there)
WRITTEN_SO = {"myjpbl.cu": 0, "myjurb.cu": 0, "shinhong.cu": 0, "g3.cu": 3, "gsfcgce4ice_aux.cu": 0, "chem_plumerise.cu": 0, "noahmp_snow.cu": 0, "goddard.cu": 1}


@pytest.mark.parametrize("name", WRITTEN_SO)
def test_a_search_written_with_one_way_out_stays_so(name):
    """THE BREAKAGE THIS PREVENTS: a ``break`` written back into one of these loops parts the columns of a group again on a
    30- or 40-series card; the forecast then stops with an illegal address or carries on with another column's level."""
    text = (KERNELS / name).read_text(encoding="utf-8")
    assert len(re.findall(r"\bbreak;", re.sub(r"//[^\n]*|/\*.*?\*/", "", text, flags=re.S))) == WRITTEN_SO[name]


@pytest.mark.parametrize("name,columns,condition", [
    ("uwshcu.cu", 2, r"if \((?:col < ncols|lc < n)\) \{"), ("fast_sbm.cu", 1, r"if \(mode != 1 \|\| gid < nc\) \{")])
def test_a_column_with_many_exits_stands_under_one_condition(name, columns, condition):
    """THE BREAKAGE THIS PREVENTS: with ``if (column >= columns) return;`` the machine code for the 30 and 40 series keeps
    addresses once for a group of 32 columns, and the exits of these two schemes can leave such a group in two parts.  Under
    one condition, with ``__syncwarp()`` behind it, it keeps none (tools/kernel_lane_exits.py on sm_80, 86, 89 and 90)."""
    text = re.sub(r"//[^\n]*", "", (KERNELS / name).read_text(encoding="utf-8"))
    assert len(re.findall(condition, text)) == columns == text.count("__syncwarp();")
    assert not re.search(r"if \((?:col >= ncols|lc >= n|mode == 1 && gid >= nc)\) return;", text)


def test_p3_searches_leave_their_loops_one_way():
    """THE BREAKAGE THIS PREVENTS: P3's twelve searches for the highest and lowest level with water left by ``break``, and on
    compute capability 7.5 the columns of a group could part there and then share an address (tools/kernel_lane_exits.py)."""
    text = (KERNELS / "p3.cu").read_text(encoding="utf-8")
    heads = re.findall(r"for \(int k = [^\n]*\)[^\n]*\{[^\n]*\n(?:[^\n]*\n)?[^\n]*(?:k_qxtop|k_qxbot) = k;", text)
    assert len(heads) == 12
    assert all("&& !log_qxpresent;" in h or "&& !low;" in h for h in heads)
    assert not re.search(r"(?:k_qxtop|k_qxbot) = k;[^\n]*\bbreak;", text)


def test_a_random_draw_leaves_its_loop_one_way():
    """THE BREAKAGE THIS PREVENTS: the draw of the ensemble's noise returned from inside its loop, and on compute capability
    8.0 a part of a group that came late could read a word of the random counter that was already set to something else."""
    text = (KERNELS / "ensemble_stochastic.cu").read_text(encoding="utf-8")
    draw = text[text.index("float stoch_gaussian("):text.index("void stoch_spectrum_weights(")]
    loop = draw[draw.index("for (unsigned int attempt"):]
    assert "!taken; ++attempt" in loop and loop.count("return") == 1 and "break;" not in loop and "continue;" not in loop
    assert loop.index("return z;") > loop.index("    }\n    }\n")


def test_the_layer_loop_of_gbm_ends_by_its_own_conditions():
    """THE BREAKAGE THIS PREVENTS: the loop that merges GBM's mixed layers was left by two ``break``s and two jumps, and on
    compute capability 7.5 and 9.0 the lanes of a group could part there and then share an address."""
    text = (KERNELS / "gbmpbl.cu").read_text(encoding="utf-8")
    loop = text[text.index("__device__ int gb_pblhgt("):text.index("// my (:1133-1210)")]
    assert "goto " not in loop and "break;" not in loop and "continue;" not in loop and loop.count("return") == 1
    assert "while (ilay <= iconv) {" in loop and "ilay = merged ? ibeg : ilay + 1;" in loop


def test_a_scheme_with_an_exit_in_every_loop_runs_one_column_to_a_block_on_older_cards():
    """THE BREAKAGE THIS PREVENTS: BEP+BEM ends every loop by an error return; before compute capability 10.0 the columns of a
    group could part there and share an address.  The launch must take its shape from the card."""
    from woof.core import urban_bem
    assert [urban_bem.columns_per_block(c) for c in ("75", "80", "86", "89", "90", "100", "120")] == [1, 1, 1, 1, 1, 32, 32]
    source = Path(urban_bem.__file__).read_text(encoding="utf-8")
    assert "kernel(((count + block - 1) // block,), (block,), args)" in source
    assert "block = columns_per_block(cp.cuda.Device().compute_capability)" in source
