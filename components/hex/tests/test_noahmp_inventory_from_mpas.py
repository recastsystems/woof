"""The NoahmpIO_type inventory comes from MPAS's own Registry and driver use sites, never from Noah-MP v5.

THE BREAKAGE THIS PREVENTS (hex 0.7.7 licence review, 12 Dec 2026; the 0.7.8 item): the referee inventory
(tools/native_physics_reference/oracle/derived.py noahmp_components) read NoahmpIOVarType.F90 and
NoahmpIOVarInitMod.F90 inside physics_noahmp (Noah-MP v5, UCAR terms; licences.md), so 0.7.7 made it refuse and
every referee that passes the NoahmpIO_type object had no argument list.  It is now derived from MPAS-Model BSD
files only: the use sites in the three Noah-MP driver files type each component by its MPAS-side partner (or a
module variable imported from mpas_atmphys_vars.F / mpas_atmphys_manager.F), and the cell axis of each array is
the subscript carrying the cell loop index, checked against the Registry dimensions of every pool field it is
copied to or from.  These checks hold that:

1. on a small MPAS-like tree the derivation gives the expected names, types, ranks and cell axes, refuses a
   Registry that disagrees and use sites that disagree, and opens nothing inside physics_noahmp;
2. on the pinned MPAS-A v8.4.2 and RRFS fork trees (WOOF_HEX_MPAS_V842, WOOF_HEX_MPAS_RRFS) it opens only the
   Registry XMLs and the five named MPAS files, and its components equal the clean-room stubs' NoahmpIO_type
   component for component (name, type, rank).

CPU only: no compiler, no network.
"""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
ORACLE = ROOT / "tools/native_physics_reference/oracle"
BACKEND = ROOT / "tools/native_physics_reference/backend"
STUBS = {"v842": BACKEND / "licence_stub_noahmp.F90", "rrfs": BACKEND / "rrfs/licence_stub_noahmp.F90"}
PHYSICS = "src/core_atmosphere/physics"
NAMED = {f"{PHYSICS}/{name}" for name in ("mpas_atmphys_driver_lsm_noahmp.F", "mpas_atmphys_lsm_noahmpinit.F",
                                           "mpas_atmphys_lsm_noahmpfinalize.F", "mpas_atmphys_vars.F",
                                           "mpas_atmphys_manager.F")}
REGISTRY = {"src/core_atmosphere/Registry.xml", f"{PHYSICS}/Registry_noahmp.xml"}


def _load(name, path):
    sys.path.insert(0, str(path.parent))
    try:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.remove(str(path.parent))


derived = _load("derived_inventory_under_test", ORACLE / "derived.py")
fortran = _load("fortran_source_inventory_under_test", ORACLE / "fortran_source.py")

_OPENED: list[str] = []
_RECORDING = [False]


def _hook(event, args, recording=_RECORDING, opened=_OPENED, kinds=(str, os.PathLike), fspath=os.fspath):
    # its names are bound here: at interpreter exit the module's own are None, and the hook wrote a TypeError after the suite's summary
    if recording[0] and event == "open" and args and isinstance(args[0], kinds):
        opened.append(fspath(args[0]))


sys.addaudithook(_hook)   # audit hooks stay for the process; this one records only while a test asks it to


def _opened_while(call):
    _OPENED.clear()
    _RECORDING[0] = True
    try:
        return call()
    finally:
        _RECORDING[0] = False


# ---------------------------------------------------------------- 1. a small MPAS-like tree
_FILES = {
    "src/core_atmosphere/Registry.xml": """<registry>
<var_struct name="diag_physics" time_levs="1">
    <var name="acsnom" type="real" dimensions="nCells Time"/>
    <var name="smois" type="real" dimensions="nSoilLevels nCells Time"/>
</var_struct>
#include "physics/Registry_noahmp.xml"
<streams><stream name="restart"><var name="acsnom"/></stream></streams>
</registry>
""",
    f"{PHYSICS}/Registry_noahmp.xml": """<var_struct name="diag_physics_noahmp" time_levs="1">
    <var name="snowxy" type="real" dimensions="nCells Time"/>
</var_struct>
""",
    f"{PHYSICS}/mpas_atmphys_vars.F": """ module mpas_atmphys_vars
 use NoahmpIOVarType
 real(kind=RKIND):: xice_threshold
 type(NoahmpIO_type):: mpas_noahmp
 end module mpas_atmphys_vars
""",
    f"{PHYSICS}/mpas_atmphys_manager.F": """ module mpas_atmphys_manager
 integer,public:: year
 real(kind=RKIND),public:: curr_julday
 end module mpas_atmphys_manager
""",
    f"{PHYSICS}/mpas_atmphys_driver_lsm_noahmp.F": """ module mpas_atmphys_driver_lsm_noahmp
 use mpas_atmphys_manager,only: year,curr_julday
 use mpas_atmphys_vars,only: mpas_noahmp,xice_threshold
 contains
 subroutine lsm_noahmp_fromMPAS(diag_physics,its,ite,nsoil)
 type(mpas_pool_type),intent(in):: diag_physics
 integer,intent(in):: its,ite,nsoil
 integer:: i,ns
 real(kind=RKIND),dimension(:),pointer:: acsnom,snowxy
 real(kind=RKIND),dimension(:,:),pointer:: smois
 call mpas_pool_get_array(diag_physics,'acsnom',acsnom)
 call mpas_pool_get_array(diag_physics,'smois' ,smois )
 call mpas_pool_get_array(diag_physics,'snowxy',snowxy)
 mpas_noahmp%yr     = year
 mpas_noahmp%julian = curr_julday
 mpas_noahmp%xice_threshold = xice_threshold
 do i = its,ite
    mpas_noahmp%acsnom(i) = acsnom(i)
    mpas_noahmp%snowxy(i) = snowxy(i)
    mpas_noahmp%rainbl(i) = 0.
    if(mpas_noahmp%rainbl(i) .ge. xice_threshold) mpas_noahmp%seaice(i) = 1.
 enddo
 do ns = 1,nsoil
    do i = its,ite
       mpas_noahmp%smois(i,ns) = smois(ns,i)
    enddo
 enddo
 end subroutine lsm_noahmp_fromMPAS
 end module mpas_atmphys_driver_lsm_noahmp
""",
    f"{PHYSICS}/mpas_atmphys_lsm_noahmpinit.F": """ module mpas_atmphys_lsm_noahmpinit
 use mpas_atmphys_vars,only: mpas_noahmp
 contains
 subroutine noahmp_init(its,ite,nsoil,do_restart,isltyp,dzs)
 integer,intent(in):: its,ite,nsoil
 logical,intent(in):: do_restart
 integer,intent(in),dimension(:):: isltyp
 real(kind=RKIND),intent(in),dimension(:,:):: dzs
 integer:: i,ns
 real(kind=RKIND):: bexp
 mpas_noahmp%restart_flag = do_restart
 if(mpas_noahmp%iopt_soil > 1) then
    do ns = 1,nsoil
       mpas_noahmp%dzs(ns) = dzs(ns,its)
    enddo
 endif
 do i = its,ite
    bexp = mpas_noahmp%bexp_table(isltyp(i))
 enddo
 end subroutine noahmp_init
 end module mpas_atmphys_lsm_noahmpinit
""",
    f"{PHYSICS}/mpas_atmphys_lsm_noahmpfinalize.F": """ module mpas_atmphys_lsm_noahmpfinalize
 use mpas_atmphys_vars,only: mpas_noahmp
 contains
 subroutine noahmp_finalize
 call NoahmpIOVarFinalizeDefault(mpas_noahmp)
 end subroutine noahmp_finalize
 end module mpas_atmphys_lsm_noahmpfinalize
""",
    # Sentinels where Noah-MP v5's own files would be: any open of them is recorded and fails the test.
    f"{PHYSICS}/physics_noahmp/drivers/mpas/NoahmpIOVarType.F90": "module sentinel\nend module sentinel\n",
    f"{PHYSICS}/physics_noahmp/drivers/mpas/NoahmpIOVarInitMod.F90": "module sentinel\nend module sentinel\n",
}

EXPECTED = {  # name: (type, rank, cell axis, Registry-checked)
    "yr": ("integer", 0, 0, False), "julian": ("real(kind=RKIND)", 0, 0, False),
    "xice_threshold": ("real(kind=RKIND)", 0, 0, False), "restart_flag": ("logical", 0, 0, False),
    "iopt_soil": ("integer", 0, 0, False),
    "acsnom": ("real(kind=RKIND)", 1, 1, True), "snowxy": ("real(kind=RKIND)", 1, 1, True),
    "rainbl": ("real(kind=RKIND)", 1, 1, False), "seaice": ("real(kind=RKIND)", 1, 1, False),
    "smois": ("real(kind=RKIND)", 2, 1, True),
    "dzs": ("real(kind=RKIND)", 1, 0, False), "bexp_table": ("real(kind=RKIND)", 1, 0, False),
}


def _tree(tmp_path, **changes):
    for relative, text in {**_FILES, **changes}.items():
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return tmp_path


def _relative(root, paths):
    """The opened paths inside the MPAS tree (the interpreter's own files are not the derivation's reads)."""
    assert not [p for p in paths if "physics_noahmp" in p]
    inside = [Path(p).resolve() for p in paths if Path(p).resolve().is_relative_to(root.resolve())]
    return {p.relative_to(root.resolve()).as_posix() for p in inside}


def test_a_small_tree_gives_the_inventory_from_its_use_sites_and_registry(tmp_path):
    root = _tree(tmp_path)
    inventory = _opened_while(lambda: derived.noahmp_inventory(root))
    opened = _relative(root, _OPENED)
    assert not [p for p in opened if "physics_noahmp" in p]
    assert opened == NAMED | REGISTRY
    got = {name: (row["type"], row["rank"], row["cell_axis"], bool(row["registry_checks"]))
           for name, row in inventory.items()}
    assert got == EXPECTED
    assert inventory["smois"]["registry_checks"][0]["dimensions"] == ["nSoilLevels", "nCells"]


def test_the_components_keep_the_referee_argument_shape(tmp_path):
    fields = derived.noahmp_components(_tree(tmp_path), "io", "mpas_noahmp", "inout")
    by_name = {f["replay_expr"]: f for f in fields}
    smois = by_name["io%smois"]
    assert (smois["name"], smois["actual"], smois["dims"], smois["optional"], smois["cell_axis"],
            smois["level_axis"]) == ("io.smois", "mpas_noahmp%smois", [":", ":"], True, 1, 0)
    assert smois["presence_guard"] == "allocated(mpas_noahmp%smois)" and "allocatable" in smois["attrs"]
    year = by_name["io%yr"]
    assert (year["type"], year["dims"], year["optional"], year["presence_guard"]) == ("integer", [], False, "")
    assert smois["source_path"] == f"{PHYSICS}/mpas_atmphys_driver_lsm_noahmp.F" and smois["source_line"] > 0


def test_a_registry_that_puts_cells_elsewhere_is_refused(tmp_path):
    registry = _FILES["src/core_atmosphere/Registry.xml"].replace('"nSoilLevels nCells Time"', '"nCells nSoilLevels Time"')
    with pytest.raises(ValueError, match="is not nCells in Registry smois"):
        derived.noahmp_inventory(_tree(tmp_path, **{"src/core_atmosphere/Registry.xml": registry}))


def test_use_sites_that_disagree_on_the_cell_axis_are_refused(tmp_path):
    name = f"{PHYSICS}/mpas_atmphys_driver_lsm_noahmp.F"
    driver = _FILES[name].replace(" mpas_noahmp%yr     = year\n", " mpas_noahmp%yr     = year\n mpas_noahmp%acsnom(its) = 0.\n")
    with pytest.raises(ValueError, match="disagree on the cell axis"):
        derived.noahmp_inventory(_tree(tmp_path, **{name: driver}))


def test_a_path_inside_physics_noahmp_is_refused_before_it_is_opened(tmp_path):
    root = _tree(tmp_path)
    sentinel = root / PHYSICS / "physics_noahmp/drivers/mpas/NoahmpIOVarType.F90"
    with pytest.raises(ValueError, match="no tool reads"):
        _opened_while(lambda: derived._read(sentinel))
    assert _OPENED == []


# ---------------------------------------------------------------- 2. the pinned MPAS trees
def _stub_components(stub: Path):
    text = stub.read_text()
    body = text[text.index("type:: NoahmpIO_type"):text.index("end type NoahmpIO_type")]
    return {v.name: (v.type, len(v.dims)) for st in fortran.statements(body) for v in fortran.declarations(st.text)}


@pytest.mark.parametrize("tree,variable", [("v842", "WOOF_HEX_MPAS_V842"), ("rrfs", "WOOF_HEX_MPAS_RRFS")])
def test_the_pinned_tree_inventory_reads_only_mpas_files_and_equals_the_clean_stub(tree, variable):
    if not os.environ.get(variable):
        pytest.skip(f"{variable} names no MPAS source tree")
    root = Path(os.environ[variable])
    inventory = _opened_while(lambda: derived.noahmp_inventory(root))
    opened = _relative(root, _OPENED)
    assert not [p for p in opened if "physics_noahmp" in p]
    assert NAMED | REGISTRY <= opened
    assert all(p in NAMED or (p.startswith("src/core_atmosphere/") and p.endswith(".xml")) for p in opened), opened
    fields = derived.noahmp_components(root, "io", "mpas_noahmp", "inout")
    derived_types = {f["actual"].split("%")[1]: (f["type"], len(f["dims"])) for f in fields}
    assert derived_types == _stub_components(STUBS[tree])
    # Cell axes: every array copied to or from a pool field has its cell index where the Registry puts nCells,
    # and the only arrays without one are indexed by soil level or by a land category.
    checked = {name for name, row in inventory.items() if row["registry_checks"]}
    assert checked and all(inventory[name]["cell_axis"] == 1 for name in checked)
    assert all("nCells" in check["dimensions"] for row in inventory.values() for check in row["registry_checks"])
    assert {name for name, row in inventory.items() if row["rank"] and not row["cell_axis"]} == {
        "bexp_table", "dzs", "psisat_table", "smcmax_table"}
    assert all(row["cell_axis"] == 1 for row in inventory.values() if row["rank"] == 2)
