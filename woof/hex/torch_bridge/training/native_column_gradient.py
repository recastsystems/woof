"""Read the theta/qv source cotangent of an actual recorded ordinary MPAS window."""
import argparse
import ctypes as C
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np


class Alloc(C.Structure):
    _fields_=[("id",C.c_uint64),("bytes",C.c_uint64),("primal",C.c_uint64),("shadow",C.c_uint64),
              ("flags",C.c_uint32),("scale_exp",C.c_int32)]


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def maps(plan, receipt, steps, nz, cells, *, with_destinations=False):
    catalog=json.loads((plan/"catalog-a.json").read_text())["allocations"]
    encoded=json.loads((plan/"plan.json").read_text())
    def find(ptr,nbytes,terminal):
        hits=[a for a in catalog if a.get("recorded_base") is not None and a.get("memory")=="device"
              and a["recorded_base"]<=ptr and ptr+nbytes<=a["recorded_base"]+a["bytes"]
              and (not terminal or steps+1 in a["boundary_live_steps"])]
        return {(a["id"],ptr-a["recorded_base"]) for a in hits}
    roster=[];destinations=[]
    for k,frame in enumerate(encoded["cadence"][:steps]):
        ops=[op for block in frame for op in encoded["blocks"][block] if op.get("function")=="external_tendency_f32"]
        if len(ops)!=2:
            raise ValueError(f"step {k+1} has {len(ops)} tendency adds; the two-field model requires two")
        row=[];targets=[]
        for op in ops:
            n,source,target=op["arguments"]
            if int.from_bytes(bytes.fromhex(n["bytes_hex"]),"little")!=nz*cells:
                raise ValueError("tendency element count differs from the recorded mesh")
            row.append((source["target"]["allocation"],source["target"].get("offset",0)))
            if with_destinations:
                targets.append((target["target"]["allocation"],target["target"].get("offset",0)))
        roster.append(row);destinations.append(targets)
    if len(roster)!=steps or len({tuple(span) for row in roster for span in row})!=steps*2:
        raise ValueError("native recording must use independent three-dimensional rate table slices")
    candidates=[]
    for line in receipt.read_text().splitlines():
        r=json.loads(line)
        if r.get("fields")!=["theta","qv"] or r.get("shape")!=[nz,cells] or r.get("nsteps") not in (steps,steps+1):
            continue
        if not all(tuple(roster[k][i]) in find(r["tables"][v]["ptr"]+k*nz*cells*4,nz*cells*4,False)
                   for k in range(steps) for i,v in enumerate(("theta","qv"))):
            continue
        if "diagnostic_device_addresses" not in r:
            raise SystemExit("native_column_gradient: the external-tendency receipt names no station diagnostic addresses: "
                             "record the window with WOOF_HEX_EXTERNAL_STATION_BINDING=1 beside "
                             "WOOF_HEX_EXTERNAL_TENDENCY_RECEIPT. Nothing ran")
        diag={k:find(r["diagnostic_device_addresses"][k],cells*4,True) for k in ("t2m","q2","surface_pressure")}
        if all(len(v)==1 for v in diag.values()):
            candidates.append({key:next(iter(value)) for key,value in diag.items()})
    if not candidates or any(d!=candidates[0] for d in candidates):
        raise ValueError("could not identify unambiguous table and station spans in recording A")
    return (candidates[0],roster,destinations) if with_destinations else (candidates[0],roster)


#: said by --help and when --seed is missing. THE BREAKAGE THIS PREVENTS (0.7.8): the guide asked for a station seed
#: file as if a command made it; the reader ended in "the following arguments are required" or a FileNotFoundError.
SEED_HINT=("--seed is the station seed file (the station loss gradient of t2m, q2 and surface_pressure, and those three "
           "fields of the forecast). Run python -m woof.hex.torch_bridge.training.station_seed --help")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("plan","addresses","lib","kernels","bundle","manifest","out","work"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--seed",type=Path,required=True,help=SEED_HINT.split(" is ",1)[1])
    p.add_argument("--boundary-ram-gib",type=float,default=32)
    p.add_argument("--require-ram-boundaries",action="store_true")
    p.add_argument("--check-rate-tap",action="store_true",
                   help="Compare all source slabs with the independent downstream rate-shadow tap used in the complete-window check.")
    argv=sys.argv[1:]
    if argv and not {"-h","--help"}&set(argv) and not any(a=="--seed" or a.startswith("--seed=") for a in argv):
        raise SystemExit(f"native_column_gradient: {SEED_HINT}. Nothing ran")
    args=p.parse_args()
    if not args.seed.is_file():
        raise SystemExit(f"native_column_gradient: no file at --seed {args.seed}: {SEED_HINT}. Nothing ran")
    import cupy as cp
    from woof.hex.ad.torch_reverse import Reverse, _f32_view, _lib
    args.out.mkdir(parents=True,exist_ok=True)
    args.work.mkdir(parents=True,exist_ok=True)
    started=time.monotonic()
    with np.load(args.seed,allow_pickle=False) as z:
        seed={k:z[k] for k in z.files}
    fields=("t2m","q2","surface_pressure")
    n=int(seed["t2m"].size)
    receipt=json.loads((args.plan/"record-receipt.json").read_text())
    steps=int(receipt["steps"]);nz=int(seed["nz"])
    if steps!=20 or nz<10:
        raise ValueError("expected the complete one-hour 30 km training window")
    day=receipt["limited_area_case"]["start_time"][:13].replace("_","T")
    if str(seed["date"])!=day or str(seed["init_sha256"])!=receipt["init_sha256"]:
        raise ValueError("ordinary station seed and recorded case differ")
    if "lead_seconds" in seed and (int(seed["lead_seconds"]) != 3600 or
                                    str(seed["start_time"]) != receipt["limited_area_case"]["start_time"][:19].replace("T","_")):
        raise ValueError("this reverse needs a one-hour station seed at the recorded start time")
    mapping=maps(args.plan,args.addresses,steps,nz,n,with_destinations=args.check_rate_tap)
    diag,spans=mapping[:2]
    os.environ["AD_SLOT_ALLOCS"]=",".join(str(x) for x in sorted({v[0] for row in spans for v in row}))
    lib=_lib(args.lib)
    lib.hexad_open.argtypes=[C.c_char_p]*5;lib.hexad_open.restype=C.c_void_p
    lib.hexad_close.argtypes=[C.c_void_p]
    lib.hexad_forward_check.argtypes=[C.c_void_p,C.POINTER(C.c_uint64),C.POINTER(C.c_uint64)]
    lib.hexad_alloc_table.argtypes=[C.c_void_p,C.POINTER(Alloc),C.c_size_t,C.POINTER(C.c_size_t)]
    lib.hexad_print.argtypes=[C.c_void_p,C.c_void_p,C.c_size_t,C.POINTER(C.c_size_t)]
    for d in ("bstore","empty-am"):
        (args.work/d).mkdir(exist_ok=True)
    opts=dict(steps=steps,device=0,context="primary",bstore=str(args.work/"bstore"),
              alloc_map_dir=str(args.work/"empty-am"),boundary_ram_gib=args.boundary_ram_gib,
              device_anchors=False,local_topology=True,mesh_constants=True)
    sess=lib.hexad_open(*(os.fsencode(v) for v in (args.plan,args.kernels,args.bundle,args.manifest)),json.dumps(opts).encode())
    if not sess: raise RuntimeError(lib.hexad_last_error())
    try:
        rev=Reverse(sess,lib=lib);equal,diff=C.c_uint64(),C.c_uint64()
        if lib.hexad_forward_check(sess,C.byref(equal),C.byref(diff)) or equal.value!=steps or diff.value:
            raise RuntimeError(f"ordinary recording replayed {equal.value}/{steps}, {diff.value} differences")
        count=C.c_size_t()
        if lib.hexad_alloc_table(sess,None,0,C.byref(count)):raise RuntimeError(lib.hexad_last_error())
        table=(Alloc*count.value)()
        if lib.hexad_alloc_table(sess,table,count.value,C.byref(count)):raise RuntimeError(lib.hexad_last_error())
        allocations={a.id:a for a in table}
        for k in fields:
            ident,off=diag[k];a=allocations[ident]
            if not a.primal or off+n*4>a.bytes:raise ValueError("invalid terminal station field span")
            physical=cp.asnumpy(_f32_view(cp,a.primal+off,n*4,rev))
            if physical.tobytes()!=seed["base_"+k].tobytes():
                raise ValueError(f"native {k} does not reproduce this checkpoint's fresh ordinary forecast")
        forward_seconds=time.monotonic()-started
        checks=[];pending={};seen={}
        if args.check_rate_tap:
            def capture_rate(step,function,argument,view):
                # The window retains the last callback in reverse order, nearest the tendency addition.
                seen[step]=seen.get(step,0)+1
                pending[step]=[cp.asnumpy(rev.shadow(ident,offset,nz*n*4)).copy()
                               for ident,offset in mapping[2][step-1]]
            rev.set_tap(capture_rate,"project_edges_v841_f32:out_ru")
        rev.init(None)
        for key in fields:
            ident,off=diag[key];rev.shadow(ident,off,n*4)[:]+=cp.asarray(seed[key])
        cp.cuda.runtime.deviceSynchronize();backward=time.monotonic()
        gradient={f:np.zeros((10,n),np.float64) for f in ("theta","qv")}
        for k in reversed(range(steps)):
            dest=args.work/f"slots-{k:02}"
            dest.mkdir(exist_ok=True);os.environ["AD_SLOT_DIR"]=str(dest)
            rev.step()
            rate=pending.pop(k+1) if args.check_rate_tap else None
            for j,(field,(a,off)) in enumerate(zip(gradient,spans[k],strict=True)):
                words=np.fromfile(dest/f"slot-{a}-{off}.f32",dtype="<f4")
                if words.size!=nz*n or not np.isfinite(words).all():raise ValueError(f"invalid {field} cotangent at step {k+1}")
                if rate is not None:
                    direct=np.asarray(rate[j],dtype="<f4").reshape(-1)
                    difference=words.astype(np.float64)-direct
                    relative=float(np.linalg.norm(difference)/max(np.linalg.norm(direct.astype(np.float64)),1e-30))
                    checks.append(dict(step=k+1,field=field,words=words.size,bitwise_equal=int(np.count_nonzero(
                        words.view("u4")==direct.view("u4"))),relative_l2=relative))
                gradient[field]+=words.reshape(nz,n)[:10]
        if args.check_rate_tap:
            rev.set_tap(None)
            verified=len(checks)==2*steps and not pending and all(item["relative_l2"]<=1e-5 for item in checks)
            (args.out/"downstream-rate-check.json").write_text(json.dumps(dict(verified=verified,
                downstream="project_edges_v841_f32:out_ru",callback_counts=seen,slabs=checks),indent=2))
            if not verified:raise ValueError("the external-source bars did not reproduce the downstream rate shadow")
        backward_seconds=time.monotonic()-backward
        length=C.c_size_t()
        if lib.hexad_print(sess,None,0,C.byref(length)):raise RuntimeError(lib.hexad_last_error())
        buffer=C.create_string_buffer(length.value)
        if lib.hexad_print(sess,buffer,length.value,C.byref(length)):raise RuntimeError(lib.hexad_last_error())
        counters=json.loads(buffer.value)["counters"]
        checkpoint_bytes=sum(f.stat().st_size for f in (args.work/"bstore").rglob("*.bin"))
        if args.require_ram_boundaries and (counters["boundaries_disk"] or checkpoint_bytes):
            raise RuntimeError(f"RAM-only replay wrote {checkpoint_bytes} checkpoint bytes")
    finally:
        lib.hexad_close(sess)
    np.savez_compressed(args.out/"rate-gradient.npz",**gradient)
    result=dict(date=day,steps=steps,replay_equal=equal.value,replay_diff=diff.value,n_cells=n,n_levels=nz,
                ordinary_loss=float(seed["loss"]),checkpoint_sha256=str(seed["checkpoint_sha256"]),
                init_sha256=str(seed["init_sha256"]),seed_sha256=sha(args.seed),
                recorded_plan_sha256=sha(args.plan/"plan.json"),gradient_sha256=sha(args.out/"rate-gradient.npz"),
                lib_sha256=sha(args.lib),operator_manifest_sha256=sha(args.manifest),address_receipt_sha256=sha(args.addresses),
                boundary_ram_gib=args.boundary_ram_gib,checkpoint_bytes=checkpoint_bytes,native_counters=counters,
                forward_seconds=forward_seconds,backward_seconds=backward_seconds,slabs_checked=2*steps,
                downstream_rate_check_sha256=sha(args.out/"downstream-rate-check.json") if args.check_rate_tap else None)
    pending=args.out/"result.partial";pending.write_text(json.dumps(result,indent=2));pending.replace(args.out/"result.json")


if __name__=="__main__":main()
