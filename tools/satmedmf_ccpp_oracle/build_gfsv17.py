"""Build the GFS v17 SA-TKE-EDMF reference on a CPU node.

Two pins, both public ccpp-physics (Apache-2.0):
  production  production/GFS.v17 afc1d796 (global-workflow dev/gfs.v17 -> ufs-weather-model
              da35799d -> ufsatm ccf535e7), gfsv17_source.json;
  develop     8b1a0085, the pin of the TEMPO suite FV3_GFS_v17_p8_ugwpv1_tempo (ufsatm 88bf5f91),
              gfsv17dev_source.json (--develop).
The unmodified upstream files, byte-verified against the pin, compiled at -O0 without
contraction and with -fdefault-real-8 -fdefault-double-8, the default-real width ufsatm
builds CCPP physics with (or its CCPP_32BIT build with --single).  The library has the C
interface of the HR4 oracle (check.Oracle drives it).
"""
from __future__ import annotations
import argparse,hashlib,json,subprocess
from pathlib import Path

HERE=Path(__file__).resolve().parent
PINS={
 "production":("gfsv17_source.json","gfsv17_column_oracle.F90","libsatmedmf_gfsv17_oracle",
   ("physics/hooks/machine.F","physics/hooks/physcons.F90","physics/tools/funcphys.f90",
    "physics/tools/canopy_utils_mod.f","physics/PBL/tridi.f","physics/PBL/mfpbltq.f",
    "physics/PBL/SATMEDMF/mfscuq.f","physics/PBL/SATMEDMF/satmedmfvdifq.F")),
 "develop":("gfsv17dev_source.json","gfsv17dev_column_oracle.F90","libsatmedmf_gfsv17dev_oracle",
   ("@ccpp_kinds.F90","physics/hooks/physcons.F90","physics/tools/funcphys.f90",
    "physics/tools/canopy_utils_mod.f","physics/PBL/tridi.f","physics/PBL/mfpbltq.f",
    "physics/PBL/SATMEDMF/mfscuq.f","physics/PBL/SATMEDMF/mfscuq_mlm.f","physics/PBL/SATMEDMF/satmedmfvdifq.F")),
}

def build(source:Path,out:Path,*,single:bool=False,pin_name:str="production")->Path:
    pin_file,wrapper,libname,units=PINS[pin_name]
    pin=json.loads((HERE/pin_file).read_text())
    actual=subprocess.check_output(["git","-C",str(source),"rev-parse","HEAD"],text=True).strip()
    if actual!=pin["commit"]:
        raise ValueError(f"ccpp-physics commit mismatch: {actual}, expected {pin['commit']}")
    for relative,digest in pin["source_sha256"].items():
        if hashlib.sha256((source/relative).read_bytes()).hexdigest()!=digest:
            raise ValueError(f"ccpp-physics source changed: {relative}")
    out.mkdir(parents=True,exist_ok=True)
    flags=["-O0","-ffp-contract=off","-fno-tree-vectorize","-fno-fast-math","-fPIC","-fno-range-check"]
    # ufsatm ccpp/CMakeLists.txt: CCPP_32BIT off -> -fdefault-real-8 -fdefault-double-8;
    # CCPP_32BIT on -> -DSINGLE_PREC -fno-default-real-8 -fdefault-double-8 (kind_phys = 4).
    flags+=(["-DSINGLE_PREC","-fno-default-real-8","-fdefault-double-8"] if single
            else ["-fdefault-real-8","-fdefault-double-8"])
    objects=[]
    for relative in units:
        path=HERE/relative[1:] if relative.startswith("@") else source/relative
        fmt=["-cpp","-ffixed-form"] if path.suffix in (".F",".f") else ["-cpp","-ffree-form","-ffree-line-length-none"]
        obj=out/(path.stem+".o")
        subprocess.run(["gfortran",*flags,*fmt,"-c",str(path),"-o",str(obj)],cwd=out,check=True)
        objects.append(obj)
    obj=out/(Path(wrapper).stem+".o")
    subprocess.run(["gfortran",*flags,"-cpp","-ffree-form","-ffree-line-length-none","-c",str(HERE/wrapper),"-o",str(obj)],cwd=out,check=True)
    target=out/(libname+("_r4" if single else "")+".so")
    subprocess.run(["gfortran","-shared","-o",str(target),*[str(o) for o in objects],str(obj)],cwd=out,check=True)
    receipt={"source":pin,"compiler":subprocess.check_output(["gfortran","--version"],text=True).splitlines()[0],
             "flags":flags,"library_sha256":hashlib.sha256(target.read_bytes()).hexdigest()}
    (out/"build-receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
    return target

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("source",type=Path,help="a ccpp-physics checkout at the pinned commit")
    p.add_argument("out",type=Path)
    p.add_argument("--single",action="store_true",help="ufsatm's CCPP_32BIT build (kind_phys = 4)")
    p.add_argument("--develop",action="store_true",help="the develop pin (8b1a0085) instead of production/GFS.v17")
    a=p.parse_args()
    print(build(a.source.resolve(),a.out.resolve(),single=a.single,pin_name="develop" if a.develop else "production"))
