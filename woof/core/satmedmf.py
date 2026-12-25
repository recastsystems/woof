"""CUDA launcher for the pinned CCPP TKE-EDMF column.
This module supplies the column core. Forecast admission requires the carried
TKE tracer, surface seam and registry metadata as well.
"""
from __future__ import annotations
import hashlib,json,math,os
from pathlib import Path
import numpy as np
from woof.core.device_cache import cuda_cache
from woof.core.kernels import get_kernel

_INPUTS=("u","v","t","q","swh","hlw","prsi","prsl","prslk","phii","phil","sfc")
#: Columns per workspace tile: column c's slot j is at
#: ``scratch[((c // 32) * capacity + j) * 32 + c % 32]``, so a warp's loads
#: coalesce (kernels/satmedmf_common.cuh sm_at, SMView).
WORKSPACE_TILE=32

def workspace_capacity(k,nt):
    """Workspace slots a column may use: (160+10*nt)*k+2048.

    Every allocation in satmedmf_column.cuh and the entry is sized by k and
    nt alone; their sum over all frames (an upper bound, whatever the state)
    is below this at every k <= 144 and nt <= 16 (12,810 of 19,648 at k=55,
    nt=16).  The kernels still report the high-water mark and the launchers
    refuse an overflow.  A tighter (84+8*nt)*k+512
    (its stated exact peak, (78+8*nt)*k-2*nt+68, after the dtend/dtidx
    elision) is not taken: an overflow writes into the next column before the
    launcher can refuse it, and that peak has not been measured here."""
    return (160+10*int(nt))*int(k)+2048

#: One launch of satmedmf_column holds workspace_capacity(k, nt) float64
#: slots of workspace per column (115 KiB at 64 levels and 7 tracers) plus
#: the packed inputs and outputs. The launch width follows the card: the columns that fit
#: WORKSPACE_FREE_FRACTION of the memory free at the call, never fewer than
#: WORKSPACE_FLOOR_BYTES hold (the fixed budget of every release before 3.0.7,
#: and what preflight prices) and never more than WORKSPACE_CEILING_BYTES hold.
#: Breakage the fixed budget caused: 2,436 columns a launch, 421 launches and
#: 421 host reads of the overflow check per call at 1,024,002 columns, with
#: most multiprocessors idle in each launch. Columns are independent, so the
#: width changes speed and memory only, never a word of the output.
WORKSPACE_FLOOR_BYTES=512*1024*1024
WORKSPACE_CEILING_BYTES=4*1024**3
#: The share of free memory one launch may take: a quarter on every route of 3.0.7 (satmedmf_options "hr4").
WORKSPACE_FREE_FRACTION=0.25
#: GFS v17's column (satmedmf_options "gfs_v17" and the physics group's "gfs_v17_tempo", both new in 3.0.8) takes
#: 0.15, for its 127-level grid: the 60 km globe on that grid (tempo_edmf, binary32 state, CuPy pool capped at 29 GiB
#: as a 32 GB card's room, 1 Dec 2026) ran out of memory at its first radiation step with the workspace at a quarter
#: of the free memory and ran 2 h with 0.15 (card peak 32,011 MiB). Another route on that grid on a small card sets
#: WOOF_SATMEDMF_WORK_BYTES (2 GiB ran the same case). Where the ceiling binds (more than about 27 GiB free for
#: 0.15, 16 GiB for a quarter) the share does not matter.
GFS_V17_WORKSPACE_FREE_FRACTION=0.15
_GFS_V17_OPTIONS=frozenset({"gfs_v17","gfs_v17_tempo"})

def workspace_free_fraction(options="hr4"):
    """The share of free card memory one launch's workspace may take for a satmedmf_options value."""
    option_module(options)
    return GFS_V17_WORKSPACE_FREE_FRACTION if options in _GFS_V17_OPTIONS else WORKSPACE_FREE_FRACTION

def _table_manifest():
    from woof import data_assets
    path=data_assets.data_path("satmedmf/manifest.json")
    from woof.tables import table_path
    return json.loads(table_path("satmedmf", path).read_text(encoding="utf-8"))

def build_table():
    """Generate with WOOF math and require the manifest's exact bytes."""
    import cupy as cp
    manifest=_table_manifest()
    table=cp.empty(manifest["elements"],dtype=cp.float64)
    from woof.fp32 import table_builder
    table_builder("satmedmf").get_function("satmedmf_fpvs_table")((30,),(256,),(table,))
    digest=hashlib.sha256(table.get().tobytes()).hexdigest()
    if digest!=manifest["sha256"]:
        raise ValueError(f"SATMEDMF fpvs table hash mismatch: {digest}, expected {manifest['sha256']}; wrong saturation pressures would change cloud buoyancy and tendencies")
    return table

@cuda_cache(maxsize=None,ready=True)
def _table():
    import cupy as cp
    import os,tempfile
    from woof.table_assets import generated_table_root
    from woof.core.thompson_contract import TableAsset,read_validated_table_asset
    manifest=_table_manifest()
    root=generated_table_root("satmedmf")
    asset=TableAsset("fpvs-f64.bin",manifest["bytes"],manifest["sha256"])
    path=root/asset.filename
    if not path.exists():
        import sys
        print(f"woof: SATMEDMF first use: generating {path} (size + SHA-256 verified)", file=sys.stderr, flush=True)
        raw=build_table().get().tobytes()
        root.mkdir(parents=True,exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=root,prefix="fpvs-",suffix=".tmp",delete=False) as f:
            temporary=Path(f.name);f.write(raw)
        os.replace(temporary,path)
    from woof.tables import CorruptTableAssets
    try:
        raw=read_validated_table_asset(root,asset)
    except (OSError,ValueError) as error:
        raise CorruptTableAssets(f"SATMEDMF needs {path}: expected {asset.bytes} bytes, SHA-256 {asset.sha256}; run woof fetch-tables --schemes satmedmf --from DIR --replace-damaged") from error
    return cp.asarray(np.frombuffer(raw,dtype="<f8"))


def _validated(inputs,dt):
    if set(inputs)!=set(_INPUTS):
        raise ValueError("SATMEDMF column input fields differ from the pinned interface")
    if not math.isfinite(dt) or dt<=0:
        raise ValueError("SATMEDMF dt must be positive and finite")
    n,k=inputs["u"].shape
    nt=inputs["q"].shape[2]
    if not 5<=nt<=64:
        raise ValueError("SATMEDMF requires 5 to 64 tracers; the column layout includes four water slots and terminal TKE")
    if n<1 or k<8:
        raise ValueError("SATMEDMF needs at least one column and eight levels; shallower columns cannot supply the mass-flux searches")
    shapes={name:(n,k) for name in ("u","v","t","swh","hlw","prsl","prslk","phil")}
    shapes.update(q=(n,k,nt),prsi=(n,k+1),phii=(n,k+1),sfc=(n,16))
    for name in _INPUTS:
        if inputs[name].shape!=shapes[name] or inputs[name].dtype!=np.float64:
            raise ValueError(f"SATMEDMF {name}: expected float64 {shapes[name]}")
    return n,k,nt

_WORKSPACE_CACHE: dict[int, object] = {}
#: Device tables of field addresses, by (card, stream, the addresses themselves): never rewritten, so a launch
#: still queued always reads the addresses it was given.  THE BREAKAGE THIS PREVENTS (MEASURED 21 Dec 2026): the
#: output table was one pinned slot rewritten by every call and copied by the card when it got there, so a call
#: queued behind other work wrote its moisture tendencies to the next call's arrays.
_PTR_TABLES: dict[tuple, object] = {}


def _pointer_table(arrays):
    import cupy as cp
    key = (int(cp.cuda.Device().id), int(cp.cuda.get_current_stream().ptr),
           tuple(0 if a is None else int(a.data.ptr) for a in arrays))
    table = _PTR_TABLES.get(key)
    if table is None:
        if len(_PTR_TABLES) >= 64:
            _PTR_TABLES.clear()
        table = _PTR_TABLES[key] = cp.asarray(np.array(key[2], dtype=np.uint64))
    return table


def _cached_workspace_bytes() -> int:
    """The shared column-scheme arena (woof.core.column_scratch): memory this launch reuses in place."""
    from woof.core import column_scratch
    return column_scratch.held_bytes()


def _get_workspace(ws_padded: int, capacity: int, dtype):
    """The launch workspace, borrowed from the card's shared column-scheme arena (woof.core.column_scratch):
    scratch the kernel writes before it reads, shared with GFS SAS and NSCV, which run after it on the same
    stream."""
    from woof.core import column_scratch
    need_bytes = int(ws_padded) * int(capacity) * int(np.dtype(dtype).itemsize)
    return column_scratch.borrow(need_bytes).view(dtype).reshape((ws_padded, capacity))


def release_workspace() -> int:
    """Drop the shared column-scheme arena on all devices (SATMEDMF's workspace lives there)."""
    from woof.core import column_scratch
    return column_scratch.release()


def _describe_satmedmf_status(flags: int) -> None:
    if flags & 1:
        raise ValueError("SATMEDMF workspace overflow would corrupt adjacent columns")
    if flags & 2:
        raise FloatingPointError("CCPP TKE-EDMF returned non-finite output")
    if flags & 4:
        raise FloatingPointError("CCPP humidity increment reached unit specific humidity; dry-air mixing ratios would divide by zero")


def _free_device_bytes():
    """Bytes this process can allocate now, or None when no card answers."""
    try:
        import cupy as cp
        free=int(cp.cuda.runtime.memGetInfo()[0])
        pool=cp.get_default_memory_pool()
        free+=int(pool.free_bytes())
        # A CUPY_GPU_MEMORY_LIMIT caps what this process may take, whatever
        # the card has free; live blocks count against it.
        limit=int(pool.get_limit())
        if limit:
            free=min(free,max(0,limit-int(pool.used_bytes())))
        # Our own cached workspace is reused in place (or released before resize).
        free+=_cached_workspace_bytes()
    except Exception:
        return None
    return free

def _workspace_budget_bytes(free_bytes=None, *, options="hr4"):
    """Bytes one launch's workspace and packed columns may take now (workspace_free_fraction(options))."""
    raw = os.environ.get("WOOF_SATMEDMF_WORK_BYTES", "").strip()
    free = _free_device_bytes() if free_bytes is None else int(free_bytes)
    if raw:
        req = max(WORKSPACE_FLOOR_BYTES, int(raw))
        if free is None:
            return req
        return min(req, max(WORKSPACE_FLOOR_BYTES, int(free * 0.85)))
    if free is None:
        return WORKSPACE_FLOOR_BYTES
    budget=int(free*workspace_free_fraction(options))
    return min(WORKSPACE_CEILING_BYTES,max(WORKSPACE_FLOOR_BYTES,budget))

def _allocate_workspace(n,chunk,capacity,dtype=None):
    """The launch workspace, narrower when the card cannot give it in one block.

    The budget counts the memory pool's free bytes as free, and they are, but
    in pieces: a pool holding 2.7 GiB free in its cached blocks with 0.9 GiB
    left on the card cannot hand out one 1.07 GiB workspace.  Breakage it
    ends: the ArWen Global tempo_edmf suite at T255 L40 stopped out of memory
    at step 10 to 18 on a 16 GB RTX 5070 Ti, the allocator refusing 1,068 MiB
    with 898 MiB free while the pool held 14.15 GiB, 11.43 GiB of it live
    (MEASURED 26 Nov 2026).  So a refused workspace gives the pool's unused
    blocks back to the card and asks again, halving the width each time down
    to one warp of columns.  Columns are independent, so the width never
    changes a word (test_satmedmf_workspace_budget.py); where the first
    request fits, nothing here runs.  The buffer is the per-card cached one
    (_get_workspace); a refused request drops that cache first, so its block
    is among those given back.  Both launch paths (the packed run_device and
    the forecast's run_physics_fused) take it."""
    import cupy as cp
    dtype=cp.float64 if dtype is None else dtype
    while True:
        ws_cols=min(n,chunk); ws_padded=((ws_cols+31)//32)*32
        try:
            return _get_workspace(ws_padded,capacity,dtype),chunk
        except cp.cuda.memory.OutOfMemoryError:
            if chunk<=32:
                raise
            from woof.core import column_scratch
            column_scratch.release(int(cp.cuda.Device().id))
            cp.get_default_memory_pool().free_all_blocks()
            chunk=max(32,(chunk//2)//32*32)

#: RunConfig.satmedmf_options -> the kernel module that builds that column.
OPTION_MODULES={"hr4":"satmedmf","gfs_v17":"satmedmf_gfsv17"}
#: Modules no RunConfig word selects: the GFS v17 physics group's call with GFS v17 TEMPO's tracer
#: layout (TKE at ntrac - 1, woof.core.gfs_v17_bind).
GROUP_MODULES={"gfs_v17_tempo":"satmedmf_gfsv17_tempo"}

def option_module(options="hr4"):
    """The kernel module of one satmedmf_options value; an unknown name is refused."""
    try:
        return OPTION_MODULES[options] if options in OPTION_MODULES else GROUP_MODULES[options]
    except KeyError:
        raise ValueError(f"satmedmf_options must be one of {sorted(OPTION_MODULES)}, got {options!r}") from None

def run_device(inputs,*,dt=60.0,strict=None,options="hr4"):
    """Launch independent columns, keeping forecast arrays on their device."""
    import cupy as cp
    n,k,nt=_validated(inputs,dt)
    table=_table()
    shapes={"du":(n,k),"dv":(n,k),"tdt":(n,k),"rtg":(n,k,nt),"hpbl":(n,),
            "dkt":(n,k),"dku":(n,k),"sflux":(n,4)}
    out={key:cp.empty(shape,dtype=cp.float64,order="F") for key,shape in shapes.items()}
    out["kpbl"]=cp.empty(n,dtype=cp.int32)
    capacity=workspace_capacity(k,nt)
    chunk=max(32,(_workspace_budget_bytes(options=options)//(capacity*8+((20+2*nt)*k+23)*8))//32*32)
    kernel=get_kernel(option_module(options),"satmedmf_column")
    max_hw=cp.zeros(1,dtype=cp.int32)
    workspace,chunk=_allocate_workspace(n,chunk,capacity)
    # Default and strict arms use the same rounding-pinned column arithmetic.
    for first in range(0,n,chunk):
        last=min(n,first+chunk);nc=last-first
        packed=cp.asfortranarray(cp.concatenate([inputs[key][first:last].reshape(nc,-1,order="F") for key in _INPUTS],axis=1))
        packed_out=cp.empty((nc,(5+nt)*k+5),dtype=cp.float64,order="F")
        kpbl=cp.empty(nc,dtype=cp.int32)
        kernel(((nc+127)//128,),(128,),
               (np.int32(nc),np.int32(k),np.int32(nt),np.float64(dt),packed,packed_out,kpbl,workspace,table,max_hw,np.int32(capacity)))
        offset=0
        for key,shape in shapes.items():
            size=int(np.prod(shape[1:])) if len(shape)>1 else 1
            out[key][first:last]=packed_out[:,offset:offset+size].reshape((nc,*shape[1:]),order="F")
            offset+=size
        out["kpbl"][first:last]=kpbl
    if int(max_hw.get()[0])>capacity:
        raise ValueError("SATMEDMF workspace overflow would corrupt adjacent columns")
    return out

def run_physics_fused(atmosphere,fields,state,cfg,*,shortwave,longwave,dt,scalar_names=()):
    """The column on the (nz, ny, nx) FP32 fields in one launch a chunk: the same words as
    bind_physics_columns + run_device + recover_physics_rates (binary64 column), or the binary32
    column for satmedmf_precision = "single" (woof.core.satmedmf_fast)."""
    import cupy as cp
    nz,ny,nx=state.p.shape; n=ny*nx
    shape=(nz,ny,nx)
    from woof.core.moist import extra_moist_species
    from woof.core.passive_tracer_contract import TRACER_NAMES
    base=("qv","qc","qr","qi")
    names=base+tuple(name for name in extra_moist_species(state) if name not in base + TRACER_NAMES and name!="tke_edmf")
    nt=len(names)+1
    def _f32c(a):
        return cp.ascontiguousarray(a,dtype=cp.float32)
    u_in=_f32c(atmosphere["u"]); v_in=_f32c(atmosphere["v"])
    t_in=_f32c(atmosphere["temperature"]); swh_in=_f32c(shortwave); hlw_in=_f32c(longwave)
    prsl_in=_f32c(atmosphere["pressure"]); prsi_in=_f32c(atmosphere["p_interface"])
    zif_in=_f32c(atmosphere["z_interface"]); rho0_in=_f32c(atmosphere["rho"][0])
    znt_in=_f32c(fields["znt"]); vegfra_in=_f32c(fields["vegfra"]); xland_in=_f32c(fields["xland"])
    br_in=_f32c(fields["br"]); tsk_in=_f32c(fields["tsk"]); hfx_in=_f32c(fields["hfx"])
    qfx_in=_f32c(fields["qfx"]); ust_in=_f32c(fields["ust"]); wspd_in=_f32c(fields["wspd"])
    u10_in=_f32c(fields["u10"]); v10_in=_f32c(fields["v10"]); fm_in=_f32c(fields["fm"])
    fh_in=_f32c(fields["fh"]); msft_in=_f32c(state.msft)
    q_srcs=[]
    for name in names:
        src=atmosphere["qv"] if name=="qv" else getattr(state,name,None)
        q_srcs.append(None if src is None else _f32c(src))
    q_srcs.append(_f32c(state.tke_edmf))
    q_in_ptrs=_pointer_table(q_srcs)
    du_out=cp.empty(shape,dtype=cp.float32)
    dv_out=cp.empty(shape,dtype=cp.float32)
    dtheta_out=cp.empty(shape,dtype=cp.float32)
    dtke_out=cp.empty(shape,dtype=cp.float32)
    dq_outs=[cp.empty(shape,dtype=cp.float32) for _ in range(nt-1)]
    dq_out_ptrs=_pointer_table(dq_outs)
    pblh_out=fields["pblh"] if fields["pblh"].dtype==cp.float32 and fields["pblh"].flags.c_contiguous else cp.empty((ny,nx),dtype=cp.float32)
    kpbl_out=fields["kpbl"] if fields["kpbl"].dtype==cp.int32 and fields["kpbl"].flags.c_contiguous else cp.empty((ny,nx),dtype=cp.int32)
    exch_h_out=fields["exch_h"] if fields["exch_h"].dtype==cp.float32 and fields["exch_h"].flags.c_contiguous else cp.empty(shape,dtype=cp.float32)
    exch_m_out=fields["exch_m"] if fields["exch_m"].dtype==cp.float32 and fields["exch_m"].flags.c_contiguous else cp.empty(shape,dtype=cp.float32)
    from woof.core.satmedmf_fast import use_fast_float, get_fast_physics_kernel, _table_f32
    fast_f32 = use_fast_float(getattr(cfg, "satmedmf_precision", "double"))
    options = getattr(cfg, "satmedmf_options", "hr4")
    if fast_f32:
        table=_table_f32()
        kernel=get_fast_physics_kernel(options)
        ws_dtype=cp.float32; elem_bytes=4
        dt_arg=np.float32(dt); dxdy_arg=np.float32(float(cfg.dx)*float(cfg.dy))
    else:
        table=_table()
        kernel=get_kernel(option_module(options),"satmedmf_column_physics_f32")
        ws_dtype=cp.float64; elem_bytes=8
        dt_arg=np.float64(dt); dxdy_arg=np.float64(float(cfg.dx)*float(cfg.dy))
    capacity=workspace_capacity(nz,nt)
    chunk=max(32,(_workspace_budget_bytes(options=options)//(capacity*elem_bytes))//32*32)
    workspace,chunk=_allocate_workspace(n,chunk,capacity,ws_dtype)
    status=cp.zeros(4,dtype=cp.int32)
    _tpb = int(os.environ.get("WOOF_SATMEDMF_TPB", "128") or "128")
    for first in range(0,n,chunk):
        nc=min(chunk,n-first)
        kernel(((nc+_tpb-1)//_tpb,),(_tpb,),(
            np.int32(first),np.int32(nc),np.int64(n),np.int32(nz),np.int32(nt),dt_arg,dxdy_arg,
            u_in,v_in,t_in,swh_in,hlw_in,prsl_in,prsi_in,zif_in,rho0_in,znt_in,vegfra_in,xland_in,
            br_in,tsk_in,hfx_in,qfx_in,ust_in,wspd_in,u10_in,v10_in,fm_in,fh_in,msft_in,
            q_in_ptrs,du_out,dv_out,dtheta_out,dtke_out,dq_out_ptrs,
            pblh_out,kpbl_out,exch_h_out,exch_m_out,
            workspace,np.int32(capacity),table,status))
    from woof.core import health_ledger
    if health_ledger.active() is not None:
        flags=health_ledger.read_status(
            status[3:4],site="satmedmf",describe=_describe_satmedmf_status)
        _describe_satmedmf_status(flags)
    else:
        st=status.get()
        if int(st[0])>capacity:
            raise ValueError("SATMEDMF workspace overflow would corrupt adjacent columns")
        if int(st[1]):
            raise FloatingPointError("CCPP TKE-EDMF returned non-finite output")
        if int(st[2]):
            raise FloatingPointError("CCPP humidity increment reached unit specific humidity; dry-air mixing ratios would divide by zero")
    if pblh_out is not fields["pblh"]: fields["pblh"][...]=pblh_out.astype(fields["pblh"].dtype)
    if kpbl_out is not fields["kpbl"]: fields["kpbl"][...]=kpbl_out
    if exch_h_out is not fields["exch_h"]: fields["exch_h"][...]=exch_h_out.astype(fields["exch_h"].dtype)
    if exch_m_out is not fields["exch_m"]: fields["exch_m"][...]=exch_m_out.astype(fields["exch_m"].dtype)
    result={"du":du_out,"dv":dv_out,"dtheta":dtheta_out,"dtke_edmf":dtke_out}
    for j,key in enumerate(("dqv","dqc","dqr","dqi")): result[key]=dq_outs[j]
    for j,name in enumerate(scalar_names,4): result["d_"+name]=dq_outs[j]
    return result

def run_physics_packed(atmosphere,fields,state,cfg,*,shortwave,longwave,dt,scalar_names=()):
    """The packed route: bind_physics_columns, run_device, recover_physics_rates.

    The same words as run_physics_fused's binary64 column, in three steps with
    the packed column launch (satmedmf_exner, satmedmf_column) that a launch
    observer reads: PhysicsDriver takes this route while one is attached
    (woof.ad.observer; the derivative tools capture that launch's arguments
    from a real run)."""
    import cupy as cp
    if getattr(cfg,"satmedmf_precision","double")!="double":
        raise ValueError("satmedmf_precision = 'single' runs no packed binary64 column for a launch "
                         "observer to capture; capture the run with the default precision")
    from woof.core.state import DTYPE
    shape=state.p.shape
    inputs=bind_physics_columns(atmosphere,fields,state,cfg,shortwave=shortwave,longwave=longwave)
    out=run_device(inputs,dt=dt,options=getattr(cfg,"satmedmf_options","hr4"))
    for name,value in out.items():
        if not bool(cp.isfinite(value).all()):
            raise FloatingPointError(f"CCPP TKE-EDMF returned non-finite {name}")
    rates=recover_physics_rates(inputs,out,shape,dt,scalar_names=scalar_names)
    fields["pblh"][...]=out["hpbl"].reshape(shape[1:]).astype(DTYPE)
    fields["kpbl"][...]=out["kpbl"].reshape(shape[1:])
    fields["exch_h"][...]=out["dkt"].T.reshape(shape).astype(DTYPE)
    fields["exch_m"][...]=out["dku"].T.reshape(shape).astype(DTYPE)
    return rates

def run_columns(inputs,*,dt=60.0,strict=True,options="hr4"):
    """Qualification entry: transfer independent fixtures and return host results."""
    import cupy as cp
    _validated(inputs,dt)
    device={key:cp.asarray(inputs[key],order="F") for key in _INPUTS}
    return {key:value.get() for key,value in run_device(device,dt=dt,strict=strict,options=options).items()}

def bind_physics_columns(atmosphere,fields,state,cfg,*,shortwave,longwave):
    """Bind WOOF mass arrays to the pinned GFS bottom-to-top column interface."""
    import cupy as cp
    nz,ny,nx=state.p.shape; n=ny*nx
    col=lambda a: cp.asfortranarray(a.astype(cp.float64).reshape(a.shape[0],n).T)
    surf=lambda a: cp.asarray(a,dtype=cp.float64).reshape(n)
    rv=col(atmosphere["qv"])
    denom=1.0+rv
    from woof.core.moist import extra_moist_species
    from woof.core.passive_tracer_contract import TRACER_NAMES
    base=("qv","qc","qr","qi")
    names=base+tuple(name for name in extra_moist_species(state) if name not in base + TRACER_NAMES and name!="tke_edmf")
    q=cp.empty((n,nz,len(names)+1),dtype=cp.float64,order="F")
    for j,name in enumerate(names):
        source=getattr(state,name,None)
        q[:,:,j]=0.0 if source is None else col(source)/denom
    q[:,:,-1]=col(state.tke_edmf)
    p=col(atmosphere["pressure"])
    pi=col(atmosphere["p_interface"])
    exner=cp.empty_like(p)
    psk=cp.empty(n,dtype=cp.float64)
    kernel=get_kernel("satmedmf","satmedmf_exner")
    kernel(((p.size+255)//256,),(256,),(p,pi,exner,psk,np.int32(n),np.int32(nz)))
    zi=col(atmosphere["z_interface"]); zi=zi-zi[:,0,None]
    zm=0.5*(zi[:,:-1]+zi[:,1:])
    rho=surf(atmosphere["rho"][0])
    rough=surf(fields["znt"]); green=surf(fields["vegfra"])*0.01
    zlo=float(np.float32(0.1)); zup=1.0
    rough_fraction=cp.clip((rough-zlo)/(zup-zlo),0.0,1.0)
    zvfun=cp.sqrt(rough_fraction*cp.maximum(green,0.1))
    zvfun=cp.where(surf(fields["xland"])<1.5,zvfun,0.0)
    sfc=cp.empty((n,16),dtype=cp.float64,order="F")
    sfc[:,0]=psk;sfc[:,1]=surf(fields["br"]);sfc[:,2]=100.0*rough
    sfc[:,3]=surf(fields["tsk"]);sfc[:,4]=surf(fields["hfx"])/(rho*1004.6)
    sfc[:,5]=surf(fields["qfx"])/rho;sfc[:,6]=surf(fields["ust"])**2
    sfc[:,7]=surf(fields["wspd"]);sfc[:,8]=surf(fields["u10"]);sfc[:,9]=surf(fields["v10"])
    sfc[:,10]=surf(fields["fm"]);sfc[:,11]=surf(fields["fh"]);sfc[:,12]=1.0
    sfc[:,13]=float(cfg.dx)*float(cfg.dy)/(surf(state.msft)**2)
    sfc[:,14]=zvfun;sfc[:,15]=green
    return {"u":col(atmosphere["u"]),"v":col(atmosphere["v"]),"t":col(atmosphere["temperature"]),
       "q":q,"swh":col(shortwave)*exner,
       "hlw":col(longwave)*exner,
       "prsi":pi,"prsl":p,"prslk":exner,"phii":zi*9.80665,"phil":zm*9.80665,"sfc":sfc}

def recover_physics_rates(inputs,out,shape,dt,*,scalar_names=()):
    """Convert a finite GFS humidity increment back to WOOF dry-air ratios."""
    import cupy as cp
    unpack=lambda a: cp.ascontiguousarray(a.T.reshape(shape),dtype=cp.float32)
    old=inputs["q"][:,:,:-1];new=old+float(dt)*out["rtg"][:,:,:-1]
    den_old=1.0-old[:,:,0];den_new=1.0-new[:,:,0]
    if bool(cp.any(den_new<=0)):
        raise FloatingPointError("CCPP humidity increment reached unit specific humidity; dry-air mixing ratios would divide by zero")
    rate=(new/den_new[:,:,None]-old/den_old[:,:,None])/float(dt)
    result={"du":unpack(out["du"]),"dv":unpack(out["dv"]),
            "dtheta":unpack(out["tdt"]/inputs["prslk"]),
            "dtke_edmf":unpack(out["rtg"][:,:,-1])}
    for j,key in enumerate(("dqv","dqc","dqr","dqi")):result[key]=unpack(rate[:,:,j])
    for j,name in enumerate(scalar_names,4):result["d_"+name]=unpack(rate[:,:,j])
    return result


#: GFS v17's surface seam of SA-TKE-EDMF: each slot of the packed ``sfc`` (run_device's
#: column order) and the GFS variable GFS v17 hands it (satmedmfvdifq.meta standard name;
#: the producer in the GFS v17 suite).  With the GFS surface group (RunConfig gfs_surface),
#: the scheme reads these, not the MM5 binding of bind_physics_columns.
GFS_V17_SURFACE_SLOTS = (
    ("psk", "prsik(:,1): surface_dimensionless_exner_function (host)"),
    ("rbsoil", "rb: bulk_richardson_number_at_lowest_model_level (GFS_surface_composites_post)"),
    ("zorl", "zorl, cm: surface_roughness_length (GFS_surface_composites_post)"),
    ("tsea", "tsfc: surface_skin_temperature (GFS_surface_composites_post)"),
    ("heat", "hflxq: kinematic_surface_upward_sensible_heat_flux_reduced_by_surface_roughness_and_vegetation "
             "(GFS_surface_composites_post; = hflx with lheatstrg off, GFS v17)"),
    ("evap", "evap: surface_upward_specific_humidity_flux (GFS_surface_composites_post)"),
    ("stress", "stress: surface_wind_stress (GFS_surface_composites_post)"),
    ("spd1", "wind: wind_speed_at_lowest_model_layer (GFS_surface_generic_pre)"),
    ("u10m", "u10m: x_wind_at_10m (sfc_diag)"),
    ("v10m", "v10m: y_wind_at_10m (sfc_diag)"),
    ("fm", "ffmm: Monin_Obukhov_similarity_function_for_momentum (GFS_surface_composites_post)"),
    ("fh", "ffhh: Monin_Obukhov_similarity_function_for_heat (GFS_surface_composites_post)"),
    ("xmu", "xmu: zenith_angle_temporal_adjustment_factor_for_shortwave_fluxes (dcyc2t3)"),
    ("garea", "area, m2: cell_area (host)"),
    ("zvfun", "zvfun: function_of_surface_roughness_length_and_green_vegetation_fraction (sfc_diff)"),
    ("sigmaf", "sigmaf: bounded_vegetation_area_fraction (GFS_surface_generic_pre)"),
)


def gfs_surface_packed(**fields):
    """The (n, 16) binary64 ``sfc`` block of run_device from the GFS v17 surface group's own fields,
    named by GFS_V17_SURFACE_SLOTS (psk, rbsoil, zorl, tsea, heat, evap, stress, spd1, u10m, v10m,
    fm, fh, xmu, garea, zvfun, sigmaf); every slot is required and none is converted, so the
    scheme receives exactly what GFS hands it."""
    import cupy as cp
    names = tuple(n for n, _ in GFS_V17_SURFACE_SLOTS)
    missing = [n for n in names if n not in fields]
    extra = [n for n in fields if n not in names]
    if missing or extra:
        raise ValueError(f"gfs_surface_packed needs exactly {list(names)}; missing {missing}, unknown {extra}")
    cols = [cp.asarray(fields[n], dtype=cp.float64).reshape(-1) for n in names]
    n = cols[0].size
    if any(c.size != n for c in cols):
        raise ValueError("gfs_surface_packed: every field must have one value per column")
    return cp.asfortranarray(cp.stack(cols, axis=1))
