"""Ordered CUDA Newton/Schur algebra for the moving-column balance.

Pressure powers use the shared NumPy-compatible glibc algorithm on the card;
column-budget dot products run on the card in a plain run (device-resident,
without intermediate D2H transfers): ``WOOF_HEX_MOVING_BUDGET_GPU`` follows the
fast default the forecast door sets (turbo_controls.apply_fast_default).  Strict
numerics, or ``WOOF_HEX_MOVING_BUDGET_GPU=0``, keeps them in installed NumPy
(an exact uint64 bitwise match with the CPU reference).
All force/Jacobian, tridiagonal elimination, Schur reductions and state
corrections run on the card with explicit rounded double operations, including
under the forecast's fast-numerics compiler wrapper.
"""
from functools import lru_cache
import os
import threading

import numpy as np
from .moving_cuda_work import BINARY64_OPTIONS, independent_stream

NEWTON_OPTIONS = BINARY64_OPTIONS
_TILE_COLS = 4096
_SCRATCH_TLS = threading.local()


def _get_scratch(cp, levels, tile_cols):
    # Thread-local ownership prevents collisions when multiple host threads use
    # CuPy's per-thread default stream (PTDS, handle == 2) concurrently.  Within
    # one thread the calls are sequential and each ends with a synchronizing
    # download, so one buffer per (card, levels, tile) is reused whatever stream
    # is current.  THE COST THIS AVOIDS: keyed by stream as well, every
    # @independent_stream call (a new stream each time) added a 20 MB buffer at
    # 55 levels, and a long-lived thread kept up to 17 of them on the card.
    cache = getattr(_SCRATCH_TLS, 'cache', None)
    if cache is None:
        cache = {}
        _SCRATCH_TLS.cache = cache
    dev = int(cp.cuda.Device().id)
    key = (dev, int(levels), int(tile_cols))
    buf = cache.get(key)
    if buf is None:
        if len(cache) >= 4:
            cache.clear()
        # 11 L2-resident tiled scratch planes (down from 17 full-width planes):
        # rl, ru, hl, hu, br, bh, d, off, x, ur, uh.
        buf = cp.empty((11, int(levels), int(tile_cols)), dtype=cp.float64, order='C')
        cache[key] = buf
    return buf


@lru_cache(maxsize=8)
def _kernel(levels, options=None):
    import cupy as cp
    opts = NEWTON_OPTIONS if options is None else tuple(options)
    code = r'''
    #define L LEVELS
    #define M (L-1)
    __device__ __forceinline__ double A(double x,double y){return __dadd_rn(x,y);}
    __device__ __forceinline__ double S(double x,double y){return __dsub_rn(x,y);}
    __device__ __forceinline__ double P(double x,double y){return __dmul_rn(x,y);}
    __device__ __forceinline__ double D(double x,double y){return __ddiv_rn(x,y);}
    struct Vec {
        double *p;int stride;
        __device__ __forceinline__ double &operator[](int k){return p[(long long)k*stride];}
        __device__ __forceinline__ double operator[](int k) const {return p[(long long)k*stride];}
        __device__ __forceinline__ Vec operator+(int k) const {return {p+(long long)k*stride,stride};}
    };
    struct ProdVec {
        Vec a, b;
        int off;
        __device__ __forceinline__ double operator[](int k) const {return P(a[k+off],b[k+off]);}
        __device__ __forceinline__ ProdVec operator+(int k) const {return {a,b,off+k};}
    };
    struct DiagBudgetVec {
        const double *field, *dz;
        double inv_target;
        int c, nc, off;
        __device__ __forceinline__ double operator[](int k) const {
            int kk = k + off;
            double f = field[(long long)kk*nc+c];
            double v = P(f,f);
            double cr = D(dz[kk],inv_target);
            return P(P(v,cr),cr);
        }
        __device__ __forceinline__ DiagBudgetVec operator+(int k) const {
            return {field,dz,inv_target,c,nc,off+k};
        }
    };
    template<class T> __device__ double sum_block(T v,int n) {
        if(n<8) {
            double s=-0.;
            for(int k=0;k<n;++k)s=A(s,v[k]);
            return s;
        }
        double q[8];for(int j=0;j<8;++j)q[j]=v[j];
        int k=8;
        for(;k+7<n;k+=8)for(int j=0;j<8;++j)q[j]=A(q[j],v[k+j]);
        double s=A(A(A(q[0],q[1]),A(q[2],q[3])),A(A(q[4],q[5]),A(q[6],q[7])));
        for(;k<n;++k)s=A(s,v[k]);return s;
    }
    #if L <= 128
    template<class T> __device__ double sum_contiguous(T v,int n) {
        return sum_block(v,n);
    }
    #else
    template<class T> __device__ __noinline__ double sum_contiguous(T v,int n) {
        if(n<=128)return sum_block(v,n);
        // Explicit traversal of NumPy's binary split avoids CUDA recursion
        // and its per-thread stack limit for long vertical columns.
        int starts[32],sizes[32],depth=0,start=0,count=n;
        double left[32],result=0.;
        while(true) {
            if(count>128) {
                int half=count/2;half-=half%8;
                starts[depth]=start;sizes[depth]=count;++depth;
                count=half;continue;
            }
            result=sum_block(v+start,count);
            while(depth>0) {
                int index=depth-1;
                if(sizes[index]>0) {
                    int size=sizes[index],half=size/2;half-=half%8;
                    left[index]=result;sizes[index]=-size;
                    start=starts[index]+half;count=size-half;break;
                }
                result=A(left[index],result);--depth;
            }
            if(depth==0)return result;
        }
    }
    #endif
    template<class T> __device__ double sum_np(T v,int n,int nc) {
        // Preserve both the non-fast-axis level-plane accumulation and the
        // contiguous reduction tree, including long one-column tail blocks.
        if(nc==1)return sum_contiguous(v,n);
        double s=0.;for(int k=0;k<n;++k)s=A(s,v[k]);return s;
    }
    extern "C" __global__ void newton_step(
        const double *rho,const double *heat,const double *water,const double *acc,
        const double *zz,const double *rb,const double *pb,const double *a,
        const double *wm,const double *wp,const double *dz,const double *tr,const double *th,
        const double *pressure,const double *budget_r,const double *budget_h,
        double *r,double *h,double *error,double *scratch,int *bad_flag,
        const int nc,const int col_off,const int tile_cols) {
        int lc=blockIdx.x*blockDim.x+threadIdx.x;
        if(lc>=tile_cols)return;
        int c=col_off+lc;
        if(c>=nc)return;
        // L2-resident coalesced tiled workspace (11 planes instead of 17).
        #define V(name,index) Vec name={scratch+(long long)(index)*L*tile_cols+lc,tile_cols};
        V(rl,0) V(ru,1) V(hl,2) V(hu,3)
        V(br,4) V(bh,5) V(d,6) V(off,7) V(x,8) V(ur,9) V(uh,10)
        #undef V
        const double tr_c=tr[c], th_c=th[c];
        double biggest=0.;
        double vr_k=P(rho[c],rho[c]), vh_k=P(heat[c],heat[c]);
        double cr_k=D(dz[0],tr_c), ch_k=D(dz[0],th_c);
        for(int k=0;k<M;++k) {
            long long lo=(long long)k*nc+c,hi=lo+nc;
            double vr_hi=P(rho[hi],rho[hi]), vh_hi=P(heat[hi],heat[hi]);
            double cr_hi=D(dz[k+1],tr_c), ch_hi=D(dz[k+1],th_c);
            double al=acc[(long long)(k+1)*nc+c],fm=D(wm[k],9.80616),fp=D(wp[k],9.80616);
            double metric=A(P(fm,zz[hi]),P(fp,zz[lo]));
            double ri=A(P(fm,r[hi]),P(fp,r[lo]));
            double loading=A(1.,P(.5,A(D(water[hi],r[hi]),D(water[lo],r[lo]))));
            double f=A(A(P(a[k],S(S(pressure[hi],pb[hi]),S(pressure[lo],pb[lo]))),
                         P(wm[k],S(A(r[hi],water[hi]),rb[hi]))),
                         P(wp[k],S(A(r[lo],water[lo]),rb[lo])));
            f=S(f,P(al,P(P(ri,metric),loading)));
            biggest=fmax(biggest,fabs(f));
            double rlk=S(wp[k],P(P(al,metric),S(P(fp,loading),D(P(P(.5,ri),water[lo]),P(r[lo],r[lo])))));
            double ruk=S(wm[k],P(P(al,metric),S(P(fm,loading),D(P(P(.5,ri),water[hi]),P(r[hi],r[hi])))));
            double hlk=P(-a[k],D(P(1.4,pressure[lo]),h[lo]));
            double huk=P(a[k],D(P(1.4,pressure[hi]),h[hi]));
            rl[k]=rlk; ru[k]=ruk; hl[k]=hlk; hu[k]=huk;
            d[k]=A(A(A(P(P(rlk,rlk),vr_k),P(P(ruk,ruk),vr_hi)),
                        P(P(hlk,hlk),vh_k)),P(P(huk,huk),vh_hi));
            double brk=A(P(P(rlk,vr_k),cr_k),P(P(ruk,vr_hi),cr_hi));
            double bhk=A(P(P(hlk,vh_k),ch_k),P(P(huk,vh_hi),ch_hi));
            br[k]=brk; bh[k]=bhk;
            x[k]=f; ur[k]=brk; uh[k]=bhk;
            vr_k=vr_hi; vh_k=vh_hi; cr_k=cr_hi; ch_k=ch_hi;
        }
        for(int k=0;k<M-1;++k) {
            long long hi=(long long)(k+1)*nc+c;
            double vr_hi=P(rho[hi],rho[hi]), vh_hi=P(heat[hi],heat[hi]);
            off[k]=A(P(P(ru[k],rl[k+1]),vr_hi),P(P(hu[k],hl[k+1]),vh_hi));
        }
        for(int k=1;k<M;++k) {
            double mult=D(off[k-1],d[k-1]);d[k]=S(d[k],P(mult,off[k-1]));
            x[k]=S(x[k],P(mult,x[k-1]));ur[k]=S(ur[k],P(mult,ur[k-1]));uh[k]=S(uh[k],P(mult,uh[k-1]));
        }
        x[M-1]=D(x[M-1],d[M-1]);ur[M-1]=D(ur[M-1],d[M-1]);uh[M-1]=D(uh[M-1],d[M-1]);
        for(int k=M-2;k>=0;--k) {
            x[k]=D(S(x[k],P(off[k],x[k+1])),d[k]);
            ur[k]=D(S(ur[k],P(off[k],ur[k+1])),d[k]);
            uh[k]=D(S(uh[k],P(off[k],uh[k+1])),d[k]);
        }
        double srr=sum_np(DiagBudgetVec{rho,dz,tr_c,c,nc,0},L,nc);
        srr=S(srr,sum_np(ProdVec{br,ur,0},M,nc));
        double shh=sum_np(DiagBudgetVec{heat,dz,th_c,c,nc,0},L,nc);
        shh=S(shh,sum_np(ProdVec{bh,uh,0},M,nc));
        double srh=-sum_np(ProdVec{br,uh,0},M,nc);
        double er=S(D(S(budget_r[c],tr_c),tr_c),sum_np(ProdVec{br,x,0},M,nc));
        double eh=S(D(S(budget_h[c],th_c),th_c),sum_np(ProdVec{bh,x,0},M,nc));
        double det=S(P(srr,shh),P(srh,srh));
        double lr=D(S(P(er,shh),P(eh,srh)),det),lh=D(S(P(eh,srr),P(er,srh)),det);
        double lf_prev=0.;
        int local_bad=0;
        for(int k=0;k<L;++k) {
            long long i=(long long)k*nc+c;
            double vr_c=P(rho[i],rho[i]), vh_c=P(heat[i],heat[i]);
            double dr=P(P(vr_c,D(dz[k],tr_c)),lr),dh=P(P(vh_c,D(dz[k],th_c)),lh);
            double lf_curr=0.;
            if(k<M) {
                lf_curr=S(S(x[k],P(ur[k],lr)),P(uh[k],lh));
                dr=A(dr,P(P(vr_c,rl[k]),lf_curr));
                dh=A(dh,P(P(vh_c,hl[k]),lf_curr));
            }
            if(k>0) {
                dr=A(dr,P(P(vr_c,ru[k-1]),lf_prev));
                dh=A(dh,P(P(vh_c,hu[k-1]),lf_prev));
            }
            double rn=S(r[i],dr), hn=S(h[i],dh);
            r[i]=rn; h[i]=hn;
            if(!isfinite(rn) || !isfinite(hn) || rn<=0. || hn<=0.) local_bad=1;
            lf_prev=lf_curr;
        }
        if(local_bad) atomicExch(bad_flag,1);
        error[c]=biggest;
    }
    '''.replace('LEVELS',str(int(levels)))
    return cp.RawKernel(code, 'newton_step', options=opts)


@lru_cache(maxsize=4)
def _budget_dot_kernel(options=None):
    import cupy as cp
    opts = NEWTON_OPTIONS if options is None else tuple(options)
    return cp.RawKernel(r'''
    extern "C" __global__ void budget_dot(
        const double *dz, const double *r, const double *h,
        double *br, double *bh, const int L, const int nc) {
        int c = blockIdx.x * blockDim.x + threadIdx.x;
        if (c >= nc) return;
        double sr = 0., sh = 0.;
        for (int k = 0; k < L; ++k) {
            double d = dz[k];
            long long i = (long long)k * nc + c;
            sr = __dadd_rn(sr, __dmul_rn(d, r[i]));
            sh = __dadd_rn(sh, __dmul_rn(d, h[i]));
        }
        br[c] = sr;
        bh[c] = sh;
    }
    ''', 'budget_dot', options=opts)


@lru_cache(maxsize=4)
def _pb_kernel(options=None):
    import cupy as cp
    opts = NEWTON_OPTIONS if options is None else tuple(options)
    return cp.RawKernel(r'''
    extern "C" __global__ void compute_pb(
        const double *zz, const double *rtb, const double *exb, double *pb, const long long n) {
        long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n) return;
        pb[i] = __dmul_rn(__dmul_rn(__dmul_rn(zz[i], 287.0), rtb[i]), exb[i]);
    }
    ''', 'compute_pb', options=opts)


@independent_stream
def project_columns(rho, heat, tracer, acceleration, v, ref):
    import cupy as cp
    rho_in = np.asarray(rho, dtype=np.float64)
    heat_in = np.asarray(heat, dtype=np.float64)
    tracer_in = np.asarray(tracer, dtype=np.float64)
    acc_in = np.asarray(acceleration, dtype=np.float64)
    if rho_in.ndim != 2:
        raise ValueError(f'moving balance expects 2D rho (levels, cols), got shape {rho_in.shape}')
    nl, nc = rho_in.shape
    if nl < 2:
        raise ValueError(f'moving balance requires at least 2 vertical levels, got {nl}')
    if heat_in.shape != (nl, nc) or tracer_in.shape != (nl, nc) or acc_in.shape != (nl + 1, nc):
        raise ValueError('moving balance prognostic input shapes do not match (levels, cols)')

    dz = np.asarray(v.dzw, dtype=np.float64)
    rdzu = np.asarray(v.rdzu, dtype=np.float64)
    fzm = np.asarray(v.fzm, dtype=np.float64)
    fzp = np.asarray(v.fzp, dtype=np.float64)
    if dz.shape != (nl,) or rdzu.shape != (nl,) or fzm.shape != (nl,) or fzp.shape != (nl,):
        raise ValueError('moving balance vertical metric vector lengths must match levels')

    def _bcast_col(arr, name):
        a = np.asarray(arr, dtype=np.float64)
        try:
            return np.ascontiguousarray(np.broadcast_to(a, (nl, nc)), dtype=np.float64)
        except ValueError as exc:
            raise ValueError(f'moving balance {name} shape {a.shape} is incompatible with {(nl, nc)}') from exc

    zz = _bcast_col(v.zz, 'zz')
    rb = _bcast_col(ref.rho_base, 'rho_base')
    rtb = _bcast_col(ref.rho_theta_base, 'rho_theta_base')
    exb = _bcast_col(ref.exner_base, 'exner_base')

    if nc == 0:
        empty = np.empty((nl, 0), dtype=np.float64, order='C')
        return empty, empty.copy(), dict(
            iterations=0, residual=0.0, mass=0.0, heat=0.0, rho_change=0.0, heat_change=0.0,
        )

    from .turbo_controls import fwd_speed_enabled as _fwd_bal, moving_budget_gpu_enabled as _budget_gpu
    gpu_budget = _budget_gpu()
    _fast_bal = _fwd_bal()   # the balance diagnostics are read on the card in fast mode
    use_pow_gpu = os.environ.get('WOOF_HEX_MOVING_POW_GPU', '1') != '0'
    opts = tuple(NEWTON_OPTIONS)

    rho_c = np.ascontiguousarray(rho_in, dtype=np.float64)
    heat_c = np.ascontiguousarray(heat_in, dtype=np.float64)
    # Upload fixed arrays and compute pb on GPU in exact left-to-right IEEE-754 order
    d_rho = cp.asarray(rho_c)
    d_heat = cp.asarray(heat_c)
    d_water = cp.asarray(np.ascontiguousarray(tracer_in, dtype=np.float64))
    d_acc = cp.asarray(np.ascontiguousarray(acc_in, dtype=np.float64))
    d_zz = cp.asarray(zz)
    d_rb = cp.asarray(rb)
    d_rtb = cp.asarray(rtb)
    d_exb = cp.asarray(exb)
    d_pb = cp.empty((nl, nc), dtype=cp.float64, order='C')
    _pb_kernel(opts)(((d_pb.size + 255) // 256,), (256,), (d_zz, d_rtb, d_exb, d_pb, np.int64(d_pb.size)))
    del d_rtb, d_exb

    d_a = cp.asarray(np.ascontiguousarray(rdzu[1:], dtype=np.float64))
    d_wm = cp.asarray(np.ascontiguousarray(fzm[1:] * 9.80616, dtype=np.float64))
    d_wp = cp.asarray(np.ascontiguousarray(fzp[1:] * 9.80616, dtype=np.float64))
    d_dz = cp.asarray(np.ascontiguousarray(dz, dtype=np.float64))

    same_layout_it0 = bool(rho_in.flags.c_contiguous and heat_in.flags.c_contiguous)
    if gpu_budget:
        d_tr = cp.empty(nc, dtype=cp.float64, order='C')
        d_th = cp.empty(nc, dtype=cp.float64, order='C')
        _budget_dot_kernel(opts)(((nc + 127) // 128,), (128,), (d_dz, d_rho, d_heat, d_tr, d_th, np.int32(nl), np.int32(nc)))
        target_r = target_h = None
    else:
        target_r, target_h = dz @ rho_in, dz @ heat_in
        d_tr = cp.asarray(np.ascontiguousarray(target_r, dtype=np.float64))
        d_th = cp.asarray(np.ascontiguousarray(target_h, dtype=np.float64))

    fixed = (d_rho, d_heat, d_water, d_acc, d_zz, d_rb, d_pb, d_a, d_wm, d_wp, d_dz, d_tr, d_th)
    dr, dh = d_rho.copy(), d_heat.copy()
    pressure = cp.empty((nl, nc), dtype=cp.float64, order='C')
    br, bh = cp.empty(nc, dtype=cp.float64, order='C'), cp.empty(nc, dtype=cp.float64, order='C')
    error = cp.empty(nc, dtype=cp.float64, order='C')
    bad_flag = cp.zeros(1, dtype=cp.int32)

    tile = min(nc, _TILE_COLS)
    scratch = _get_scratch(cp, nl, tile)
    step = _kernel(nl, opts)
    if use_pow_gpu:
        from .moving_math_cuda import balance_pressure
    host_r = host_h = None

    for it in range(8):
        if use_pow_gpu:
            balance_pressure(d_zz, dh, pressure)
        else:
            cur_h = heat_c if it == 0 else host_h
            pressure.set(np.ascontiguousarray(1e5 * np.float_power(287 * zz * cur_h / 1e5, 1.4)))

        if it == 0 and (gpu_budget or same_layout_it0):
            # Reuse target budgets only when the reference working layout matches
            # (both C-order) or when running GPU budget dots.
            cur_br, cur_bh = d_tr, d_th
        elif gpu_budget:
            _budget_dot_kernel(opts)(((nc + 127) // 128,), (128,), (d_dz, dr, dh, br, bh, np.int32(nl), np.int32(nc)))
            cur_br, cur_bh = br, bh
        else:
            cur_r_h = rho_c if it == 0 else host_r
            cur_h_h = heat_c if it == 0 else host_h
            br.set(np.ascontiguousarray(dz @ cur_r_h, dtype=np.float64))
            bh.set(np.ascontiguousarray(dz @ cur_h_h, dtype=np.float64))
            cur_br, cur_bh = br, bh

        for off in range(0, nc, tile):
            cur = min(tile, nc - off)
            step(
                ((cur + 63) // 64,), (64,),
                (*fixed, pressure, cur_br, cur_bh, dr, dh, error, scratch, bad_flag,
                 np.int32(nc), np.int32(off), np.int32(cur)),
            )

        # Single lightweight 16-byte scalar status check on GPU before deciding D2H
        status = cp.stack((cp.max(error), bad_flag[0].astype(cp.float64))).get()
        residual = float(status[0])
        if int(status[1]) != 0:
            raise ValueError('moving balance produced non-positive thermodynamics')
        if residual < 1e-10:
            break
        if (not gpu_budget or not use_pow_gpu) and it < 7:
            if host_r is None:
                host_r = np.empty((nl, nc), dtype=np.float64, order='C')
                host_h = np.empty((nl, nc), dtype=np.float64, order='C')
            dr.get(out=host_r)
            dh.get(out=host_h)

    if not np.isfinite(residual) or residual > 1e-8:
        raise ValueError('moving column balance did not converge')

    if host_r is None:
        r, h = cp.asnumpy(dr), cp.asnumpy(dh)
    else:
        dr.get(out=host_r)
        dh.get(out=host_h)
        r, h = host_r, host_h

    if gpu_budget and _fast_bal:
        _budget_dot_kernel(opts)(((nc + 127) // 128,), (128,), (d_dz, dr, dh, br, bh, np.int32(nl), np.int32(nc)))
        diag = cp.stack((
            cp.max(cp.abs(br - d_tr) / d_tr),
            cp.max(cp.abs(bh - d_th) / d_th),
            cp.max(cp.abs(dr / d_rho - 1.0)),
            cp.max(cp.abs(dh / d_heat - 1.0)),
        )).get()
        return r, h, dict(
            iterations=it + 1, residual=residual,
            mass=float(diag[0]), heat=float(diag[1]),
            rho_change=float(diag[2]), heat_change=float(diag[3]),
        )
    if target_r is None:
        target_r, target_h = dz @ rho_in, dz @ heat_in
    return r, h, dict(iterations=it + 1, residual=residual,
        mass=float(np.max(abs(dz @ r - target_r) / target_r)),
        heat=float(np.max(abs(dz @ h - target_h) / target_h)),
        rho_change=float(abs(r / rho_in - 1).max()),
        heat_change=float(abs(h / heat_in - 1).max()))
