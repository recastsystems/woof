"""Lower WRF 4.7.1 RCON statements, retaining its REAL kinds and table axes.

The common Thompson parser is used unchanged. RCON has a density axis even
when hail is off, and removes the unused tmg_gacr table. Coefficients and
tables are captured after native initialization, rather than borrowed from
another Thompson generation.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "rcon_thompson_translation", ROOT / "tools/thompson_generation_oracle/translate.py")
t = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = t
spec.loader.exec_module(t)
t.ROUTINES = tuple("mp_rcon" if n == "mp_thompson" else n for n in t.ROUTINES) + (
    "theta_e", "t_lcl", "t_dew", "theta_wetb", "compt_fr_the")
t.TABLE_SHAPES.pop("tmg_gacr")
for name in ("tcg_racg", "tmr_racg", "tcr_gacr", "tnr_racg", "tnr_gacr"):
    t.TABLE_SHAPES[name] = [37, 37, 1, 37, 37]
t.TABLE_SHAPES["tnr_rev"] = [100, 37, 37]
t.LAST_LINES = (3999, 4030)
_statements = t.statements
def statements(path):
    for n, line in _statements(path):
        yield n, "end function" if line == "end" else line
t.statements = statements
_declaration = t.declaration
def declaration(line):
    return _declaration(re.sub(r"^real\*8\s+", "double precision ", line))
t.declaration = declaration
_parse_source = t.parse_source
def parse_source(path):
    module, routines = _parse_source(path)
    for routine in routines.values():
        body = []
        for n, line in routine["body"]:
            data = re.fullmatch(r"data\s+(\w+)\s*/(.*)/", line)
            if data:
                routine["vars"][data[1]].initial = "(/" + data[2] + "/)"
            else:
                body.append((n, line))
        routine["body"] = body
    return module, routines
t.parse_source = parse_source


def coefficient_names(module, routines):
    return sorted(t.referenced(module, routines) - set(t.TABLE_SHAPES)
                  - set(t.RADAR_STRINGS) - {"re_qc_bg", "re_qi_bg", "re_qs_bg"})


def instrument(source, directory):
    module, routines = t.parse_source(source)
    names = coefficient_names(module, routines)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "coefficient-schema.json").write_text(
        json.dumps({n: vars(module[n]) for n in names}, indent=2) + "\n")
    (directory / "table-schema.json").write_text(json.dumps({
        n: dict(typ=module[n].typ, shape=shape)
        for n, shape in sorted(t.TABLE_SHAPES.items())}, indent=2) + "\n")
    # Export one initialized native module and real forecast column calls.
    # Selecting global ii,jj prevents eight copies of the large tables.
    s = source.read_text()
    marker = "      subroutine mp_rcon ("
    begin = s.index(marker)
    declare = s.index("      debug_flag = .false.", begin)
    arrays = [n for n in routines["mp_rcon"]["args"]
              if routines["mp_rcon"]["vars"][n].dims]
    outputs = [n for n in arrays
               if routines["mp_rcon"]["vars"][n].intent == "inout"]
    precip = ("pptrain", "pptcloud", "pptsnow", "pptgraul", "pptice")
    def stream_write(names):
        return "".join(f"      WRITE(rcon_unit) {n}\n" for n in names)
    def open_capture(suffix):
        return f"""      WRITE(rcon_file,'(A,A,I6.6,A,I6.6,A,I4.4,A)') &
        TRIM(rcon_dir),'/rcon-i',ii,'-j',jj,'-s',rcon_step,'{suffix}'
      OPEN(NEWUNIT=rcon_unit,FILE=TRIM(rcon_file),ACCESS='STREAM', &
        FORM='UNFORMATTED',STATUS='REPLACE',CONVERT='LITTLE_ENDIAN')
"""
    s = s[:declare] + """      INTEGER :: rcon_unit
      INTEGER, SAVE :: rcon_calls(128,128)=0
      INTEGER :: rcon_step
      LOGICAL :: rcon_capture,rcon_selected
      LOGICAL, SAVE :: rcon_dumped=.FALSE.
      CHARACTER(LEN=512) :: rcon_dir,rcon_file
      CALL GET_ENVIRONMENT_VARIABLE('MISC_RCON_CAPTURE_DIR',rcon_dir)
      IF (LEN_TRIM(rcon_dir)>0 .AND. .NOT.rcon_dumped &
          .AND. ii==2 .AND. jj==2) THEN
      WRITE(rcon_file,'(A,A,I6.6,A,I6.6,A)') &
        TRIM(rcon_dir),'/rcon-i',ii,'-j',jj,'-coefficients.bin'
      OPEN(NEWUNIT=rcon_unit,FILE=TRIM(rcon_file),ACCESS='STREAM', &
        FORM='UNFORMATTED',STATUS='REPLACE',CONVERT='LITTLE_ENDIAN')
""" + "".join(f"      WRITE(rcon_unit) {n}\n" for n in names) + """      CLOSE(rcon_unit)
      WRITE(rcon_file,'(A,A,I6.6,A,I6.6,A)') &
        TRIM(rcon_dir),'/rcon-i',ii,'-j',jj,'-tables.bin'
      OPEN(NEWUNIT=rcon_unit,FILE=TRIM(rcon_file),ACCESS='STREAM', &
        FORM='UNFORMATTED',STATUS='REPLACE',CONVERT='LITTLE_ENDIAN')
""" + "".join(f"      WRITE(rcon_unit) {n}\n" for n in sorted(t.TABLE_SHAPES)) + """      CLOSE(rcon_unit)
      rcon_dumped=.TRUE.
      END IF
      rcon_selected=(ii==2.OR.ii==25.OR.ii==49.OR.ii==73.OR.ii==95) &
        .AND. (jj==2.OR.jj==20.OR.jj==40.OR.jj==60.OR.jj==79)
      rcon_step=0
      IF (rcon_selected) THEN
        rcon_calls(ii,jj)=rcon_calls(ii,jj)+1
        rcon_step=rcon_calls(ii,jj)
      END IF
      rcon_capture=LEN_TRIM(rcon_dir)>0 .AND. rcon_selected &
         .AND. (rcon_step==1 .OR. rcon_step==2 .OR. &
                rcon_step==30 .OR. rcon_step==100)
      IF (rcon_capture) THEN
""" + open_capture(".input") + """      WRITE(rcon_unit) kts,kte,ii,jj,rcon_step,aer_init_opt,wif_input_opt
      WRITE(rcon_unit) dt
""" + stream_write(arrays + list(precip)) + """      CLOSE(rcon_unit)
      END IF
""" + s[declare:]
    post = "      IF (rcon_capture) THEN\n" + open_capture(".output")
    post += stream_write(outputs + list(precip))
    post += "      CLOSE(rcon_unit)\n      END IF\n"
    end = "      end subroutine mp_rcon"
    assert s.count(end) == 1
    # The dry-column exit is a normal native path; retain its output too.
    early = "      if (no_micro) return"
    assert s.count(early) == 1
    s = s.replace(early, "      if (no_micro) then\n" + post +
                  "      return\n      end if")
    s = s.replace(end, post + end)
    (directory / "column-schema.json").write_text(json.dumps({
        "header_i4": ["kts", "kte", "ii", "jj", "call", "aer_init_opt", "wif_input_opt"],
        "header_f4": ["dt"], "input_arrays_f4": arrays,
        "output_arrays_f4": outputs, "precip_f4": precip}, indent=2) + "\n")
    (directory / "module_mp_rcon.F").write_text(s)


def fuse_process_loops(s):
    """Keep level-local process rates in registers, at native REAL kinds.

    Native 2201-3231 computes warm rates, frozen rates, depletion limits,
    and tendencies in four separate level loops. Each array access in this
    region is to the current level. Loop induction and temporary scalars
    are private; no reduction or vertical transport runs here. Preserve
    statement order within each level, and retain every array used after
    this region (including later condensation/evaporation rates).

    The source-line guards deliberately bind this transform to the pinned
    WRF 4.7.1 source. The complete-driver strict replay gates the emitted
    program, including radar and effective-radius outputs.
    """
    start = s.index("__device__ __forceinline__ void mp_rcon(")
    stop = s.index("\n__device__", start + 1)
    prefix, routine, suffix = s[:start], s[start:stop], s[stop:]
    begin = routine.index("// source:2201\n")
    end = routine.index("// source:3236\n", begin)
    region = routine[begin:end]
    replacements = (
        ("// source:2201\nfor(k=kts; k<=kte; k+=1) {\n", ""),
        ("// source:2273\n}\n", ""),
        ("// source:2281\nfor(k=kts; k<=kte; k+=1) {\n", ""),
        ("// source:2889\n}\n", ""),
        ("// source:2895\nfor(k=kts; k<=kte; k+=1) {\n", ""),
        ("// source:2991\n}\n", ""),
        ("// source:2997\nfor(k=kts; k<=kte; k+=1) {\n", ""),
        ("// source:3231\n}\n", ""),
    )
    for before, after in replacements:
        assert region.count(before) == 1, before
        region = region.replace(before, after)
    # Check every process-rate reference, not just names selected by a
    # manual list. An array needed outside this region stays an array.
    index = "[0+(k-(kts))*(1)]"
    names = re.findall(r"double (p[rnb][a-z]_\w+)\[RCON_COLUMN_KMAX\];", routine)
    locals_ = []
    before, after = routine[:begin], routine[end:]
    for name in names:
        declaration = f"double {name}[RCON_COLUMN_KMAX];\n"
        zero = f"{name}{index} = 0.f;\n"
        outside = before.replace(declaration, "").replace(zero, "") + after
        if re.search(r"\b" + name + r"\b", outside):
            continue
        if not re.search(r"\b" + name + r"\b", region):
            continue
        assert before.count(zero) == 1, name
        references = re.findall(r"\b" + name + r"(\[[^\]]+\])", region)
        assert references and all(ref == index for ref in references), name
        region = region.replace(name + index, name)
        before = before.replace(declaration, "").replace(zero, "")
        locals_.append(name)
    assert len(locals_) >= 60, locals_
    fused = ("// Native 2201-3231: level-local rates, native statement order.\n"
             "for(k=kts; k<=kte; k+=1) {\n" +
             "".join(f"double {name} = 0.0;\n" for name in locals_) +
             region + "}\n")
    return prefix + before + fused + after + suffix


#: RCON's limiter as WRF wrote it bounds each rate on its own and then scales only the members it lists for each
#: species, so a collection puts more graupel into a level than rain, ice and snow lost there.
#: THE BREAKAGE THIS PREVENTS: 5.4 % more rain than the water that was there, on storm columns.  The closed form gives
#: each process one factor (Thompson's, woof/core/thompson_closed.py), so what leaves one species is what the others
#: get.  woof.core.kernels defines RCON_CLOSED_WATER outside strict numerics.
CLOSED = "RCON_CLOSED_WATER"
#: The bounds WRF puts on single rates, by source line: the closed limiter bounds all of them together.
SINGLE_BOUNDS = {
    2228: "prr_wau", 2243: "prr_rcw", 2448: "prs_scw", 2540: "prr_rcs", 2541: "prs_rcs", 2542: "prg_rcs",
    2547: "pnr_rcs", 2556: "prs_rcs", 2568: "prg_rcg", 2572: "pnr_rcg", 2577: "prr_rcg", 2581: "png_rcg",
    2639: "pnr_rfz", 2648: "pri_wfz", 2695: "pri_ide", 2697: "pni_ide", 2714: "prs_iau", 2716: "pni_iau",
    2729: "prs_sde", 2741: "prg_gde", 2767: "pnr_rci", 2771: "prr_rci", 2837: "prs_sde", 2870: "prg_gde"}
#: Melting is held positive in both forms; only its upper bound is the closed limiter's.
MELTING = {2829: "prr_sml", 2855: "prr_gml"}
_K = t._K
_statement = t._statement


def close_water(s):
    """Offer the closed limiter beside WRF's; an anchor that moved fails the generation."""
    def guard(line, rate, closed=""):
        nonlocal s
        start, stop = _statement(s, line)
        text = s[start:stop]
        if not text.startswith(rate):
            raise ValueError(f"RCON source line {line} no longer bounds {rate}")
        other = f"#else\n{closed}" if closed else ""
        s = s[:start] + f"#ifndef {CLOSED}\n{text}{other}#endif\n" + s[stop:]
    for line, rate in SINGLE_BOUNDS.items():
        guard(line, rate)
    for line, rate in MELTING.items():
        guard(line, rate, f"{rate}{_K} = tc_max(0.e0,{rate}{_K});\n")
    first, last = s.index("// source:2901\n"), s.index("// source:2998\n")
    s = s[:first] + f"#ifdef {CLOSED}\n{t.closed_limiter()}#else\n{s[first:last]}#endif\n" + s[last:]
    start, _ = _statement(s, 3224)
    s = (s[:start] + f"#ifdef {CLOSED}\n"
         "// repair, not WRF's: cloud water taken up by snow and graupel at or above 0 C joins the ice, and its melting\n"
         "// is charged in full, so it gives its heat of fusion\n"
         f"tten{_K} = (tten{_K}+((((lfus*ocp{_K})*((prs_scw+prg_gcw)))*orho)*((1-ifdry))));\n#endif\n" + s[start:])
    at = s.index("struct RconColumn")
    return s[:at] + t.closed_words(CLOSED, "rcon", "tools/rcon_wrf471_oracle/translate.py") + s[at:]


#: THE BREAKAGE THIS PREVENTS: WRF works the density out again each time the scheme has warmed or cooled a level, and lets
#: rain fall through that air, but the level still holds the air it held: what the column loses is then not what reaches
#: the ground (5 % of a severe column's rain in a 60 s step).  The density of the call's start is kept instead.
DRY_AIR = "RCON_FALL_BY_DRY_AIR"
DENSITY_AGAIN = (3241, 3538, 3620)
#: THE BREAKAGE THIS PREVENTS: Berry and Reinhardt's autoconversion is the product of two factors, each of which must be
#: positive for the cloud to rain at all (Thompson takes the positive part of each).  RCON tests their product alone, so a
#: cloud whose drops are too small for both (mean volume diameter under 13 um) rains as readily as one of 20 um drops.
SMALL_DROPS = "RCON_SMALL_DROPS_WAIT"

#: THE BREAKAGE THIS PREVENTS: each process may take every droplet of a level, and two together take more than there are.
#: WRF clears that debt where no cloud is left, but a rounding remainder of the cloud (1e-10 kg/kg) is cloud to it: the
#: cloud that condenses there next begins with the debt, and below -38 C the negative number is frozen, which takes the
#: crystals that are there (20 per gram left of 800).  Whether a remainder is left is the last bit of one subtraction.
COUNTED = "RCON_COUNTS_ITS_DROPS"
#: Thompson's melting unit and one-pass cloud fall (melt_and_cloud_fall of its generator says what each prevents).
MELT, HELD = "RCON_MELTS_BY_VAPOUR_DENSITY", "RCON_CLOUD_FALL_HELD"


def melt_and_cloud_fall(s):
    """Thompson's two repairs, and the ground gets the cloud water of a lowest layer that empties: WRF books what falls out
    of it only where cloud is left in it."""
    s = t.melt_and_cloud_fall(s, 2021, {3709: "vtck", 3711: "vtnck"}, (MELT, HELD))
    start, stop = _statement(s, 3887)
    if not s[start:stop].startswith("if((rc[0+(kts-(kts))*(1)]>(r1*1000.f))) {"):
        raise ValueError("RCON source line 3887 no longer tests the lowest layer's cloud")
    return s[:start] + f"#ifdef {HELD}\n{{\n#else\n{s[start:stop]}#endif\n" + s[stop:]


def count_the_drops(s):
    """Offer, beside WRF's statements, a level that loses no more droplets than it has."""
    for line, begins, words in (
            (3032, f"ncten{_K} = (ncten{_K}+", "// repair, not WRF's: a level loses no more droplets than it has\n"
             f"ncten{_K} = tc_max(ncten{_K},((-nc1d{_K})*odts));\n"),
            (4013, f"xnc = (nc1d{_K}+", "// repair, not WRF's: what freezes is the droplets of the water that is there, none under 1 micron\n"
             "xnc = tc_max(0.f,tc_min(xnc,tc_div(xrc,(((am_r*d0c)*d0c)*d0c))));\n")):
        start, stop = _statement(s, line)
        if not s[start:stop].startswith(begins):
            raise ValueError(f"RCON source line {line} no longer sets the droplet number")
        s = s[:stop] + f"#ifdef {COUNTED}\n{words}#endif\n" + s[stop:]
    return s


def keep_air_and_small_drops(s):
    """Offer the kept density and the two-sided autoconversion test beside WRF's statements."""
    for line in DENSITY_AGAIN:
        start, stop = _statement(s, line)
        if not s[start:stop].startswith("rho" + _K):
            raise ValueError(f"RCON source line {line} no longer sets the density")
        s = s[:start] + f"#ifndef {DRY_AIR}\n{s[start:stop]}#endif\n" + s[stop:]
    gas = "static constexpr float r = 0x1.1f0a3e0000000p+8f;\n"      # 287.04, read by the density alone
    if s.count(gas) != 1:
        raise ValueError("RCON's gas constant moved")
    s = s.replace(gas, f"#ifdef {DRY_AIR}\nstatic constexpr float r = 287.0f;  // the model's own\n#else\n{gas}#endif\n")
    start, stop = _statement(s, 2227)
    if not s[start:stop].startswith("prr_wau = tc_max(0.e0,"):
        raise ValueError("RCON source line 2227 is no longer the autoconversion rate")
    return (s[:start] + f"#ifdef {SMALL_DROPS}\n// repair, not WRF's: both factors have to be positive for the cloud to rain\n"
            "prr_wau = (ln_tmp1>0.f&&ln_tmp2>0.f) ? (((double)(ln_tmp1))*((double)(ln_tmp2))) : 0.e0;\n"
            f"#else\n{s[start:stop]}#endif\n" + s[stop:])


def generate(source, directory, output):
    t.generate(source, directory, output, corrected=False)
    s = output.read_text().replace("ThompsonColumn", "RconColumn")
    s = s.replace("THOMPSON_COLUMN_KMAX", "RCON_COLUMN_KMAX")
    s = s.replace("Generated Thompson numerical generation", "Generated WRF 4.7.1 RCON numerical generation")
    # RCON uses the plain EXP/LOG spellings. The common expression parser
    # gives these a lake_ prefix before Thompson's intrinsic mapping runs.
    s = re.sub(r"\blake_(exp|log|log10)\b", r"tc_\1", s)
    s = re.sub(r"\btc_(exp|log|log10|pow)\b", r"rcon_\1", s)
    # Unlike the common Thompson generation, RCON updates these module
    # work scalars inside the column. They are private mutable members.
    for name in ("rho_s", "t1_qg_qc", "t2_qg_sd", "t2_qg_me"):
        s = re.sub(r"static constexpr (float|double) " + name + r"\b",
                   r"\1 " + name, s)
    s = "#ifndef RCON_COLUMN_KMAX\n#define RCON_COLUMN_KMAX 64\n#endif\n" + s
    s = melt_and_cloud_fall(count_the_drops(keep_air_and_small_drops(close_water(fuse_process_loops(s)))))
    output.write_text(s)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("instrument", "generate", "check"))
    p.add_argument("source", type=Path)
    p.add_argument("directory", type=Path)
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    if a.action == "instrument":
        instrument(a.source, a.directory)
    elif a.action == "generate":
        generate(a.source, a.directory, a.output)
    else:
        m, rs = t.parse_source(a.source)
        for r in rs.values():
            for n, line in r["body"]:
                t.body_line(n, line, m | r["vars"], r["name"] if r["ret"] != "void" else None)
        print(f"Checked {len(rs)} RCON statement programs")
