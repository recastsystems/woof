"""Release ABI and recording requirements for the adapted column driver."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import subprocess

WALLED_NOAHMP = "5da0b241e48ecfd9a2a1bd667ed554765856d589"  # WRF v4.8.0 phys/noahmp: UCAR-licensed v5, walled
REFUSAL = ("the WRF v4.8.0 phys/noahmp gitlink (NCAR/noahmp 5da0b241) is UCAR-licensed Noah-MP v5 "
           "and is not fetched; see licences.md")


def load_builder():
    path=Path(__file__).resolve().parents[1]/"tools/urban_wrf480_oracle/build.py"
    spec=importlib.util.spec_from_file_location("urban480_build",path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_adapted_driver_records_added_words_and_preserves_legacy_columns():
    builder=load_builder()
    original=(builder.LEGACY/"ucm_column_oracle.F90").read_text()
    adapted=builder.driver480(original)
    assert "tvg, tt, xxxvg, tvgl, smg, cmcg, flxhumvg, flxhumt, &" in adapted
    assert "transfer(values,[0],16)" in adapted
    # Existing columns remain available for separate generation baselines.
    for section in ("subroutine write_header()", "subroutine write_inputs()", "subroutine write_outputs()"):
        start=original.index(section)
        stop=original.index("end " + section.split("(")[0],start)
        assert original[start:stop] in adapted


def test_release_and_dependency_pins_are_exact():
    builder=load_builder()
    assert builder.PINS["v4.8.0"]=="06d4240ae989cc3e50af412bb472df3d9048783c"
    # WRF v4.8.0's phys/noahmp gitlink is UCAR-licensed Noah-MP v5: not a dependency, refused by name.
    assert "noahmp" not in builder.SUBMODULES
    assert len(builder.SUBMODULES)==6


def test_fetch_refuses_the_walled_noahmp_gitlink_by_name(tmp_path, monkeypatch):
    builder=load_builder()
    gitlinks={"v4.6.1":"848f54ad3d28c4303151fe5ad83724e232694422",
              "v4.7.0":"e5c0859874407859936739e8be8741f9aed369ee",
              "v4.7.1":"e5c0859874407859936739e8be8741f9aed369ee",
              "v4.8.0":WALLED_NOAHMP}
    subs={f"phys/{name}":pin for name,(url,pin) in builder.SUBMODULES.items()}
    calls=[]
    state={"last":""}

    def answer(cmd):
        cmd=[str(c) for c in cmd]
        calls.append(cmd)
        sub=cmd[3:] if cmd[1]=="-C" else cmd[1:]
        op=sub[0]
        if op in ("init","show"):
            return "! stub\n"
        if op=="fetch":
            state["last"]=sub[-1]
            return ""
        if op=="rev-parse":
            ref=sub[1]
            if ref.endswith("^{commit}") and ref.startswith("v4"):
                return builder.PINS[ref.split("^")[0]]+"\n"
            return state["last"]+"\n"
        if op=="ls-tree" and sub[1]=="-r":
            if "mmm47" in cmd[2]:
                return "physics_mmm/module_stub.F\n"
            return "drivers/wrf/module_sf_noahmpdrv.F\ndrivers/wrf/NoahmpUrbanDriverMainMod.F90\n"
        if op=="ls-tree" and sub[2]=="phys/noahmp":
            return f"160000 commit {gitlinks[sub[1]]}\tphys/noahmp\n"
        if op=="ls-tree" and sub[2] in subs:
            return f"160000 commit {subs[sub[2]]}\t{sub[2]}\n"
        raise AssertionError(f"unexpected git call {cmd}")

    monkeypatch.setattr(builder,"run",lambda args,**k:subprocess.CompletedProcess(args,0,answer(args),""))
    monkeypatch.setattr(builder.subprocess,"check_output",lambda args,**k:answer(args).encode())
    provenance=builder.fetch(tmp_path)
    asked=[c for c in calls if WALLED_NOAHMP in c]
    assert not asked, asked
    assert provenance["noahmp_wrappers"]["v4.8.0"]=={"commit":WALLED_NOAHMP,"refused":REFUSAL}
    assert not (tmp_path/"v4.8.0"/"phys/noahmp").exists()
    for tag in ("v4.6.1","v4.7.0","v4.7.1"):
        assert provenance["noahmp_wrappers"][tag]["commit"]==gitlinks[tag]
    assert "noahmp" not in provenance["submodules"]
