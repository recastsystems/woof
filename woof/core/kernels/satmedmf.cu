// Apache-2.0. Column entry point and WOOF table construction.
__device__ void sm_run_column(int column,int nc,int km,int ntrac,double dt,const double* input,double* output,int* output_kpbl,double* scratch,int capacity,const double* table,int* highwater){
SMWorkspace ws(scratch,AD_RAW_CONST_PTR(table),capacity);int offset=0;
double* u1=ws.alloc<double>(km);for(int j=0;j<km;++j)sm_at(u1,j)=input[(offset+j)*nc+column];offset+=km;
double* v1=ws.alloc<double>(km);for(int j=0;j<km;++j)sm_at(v1,j)=input[(offset+j)*nc+column];offset+=km;
double* t1=ws.alloc<double>(km);for(int j=0;j<km;++j)sm_at(t1,j)=input[(offset+j)*nc+column];offset+=km;
double* q1=ws.alloc<double>(ntrac*km);for(int j=0;j<ntrac*km;++j)sm_at(q1,j)=input[(offset+j)*nc+column];offset+=ntrac*km;
double* swh=ws.alloc<double>(km);for(int j=0;j<km;++j)sm_at(swh,j)=input[(offset+j)*nc+column];offset+=km;
double* hlw=ws.alloc<double>(km);for(int j=0;j<km;++j)sm_at(hlw,j)=input[(offset+j)*nc+column];offset+=km;
double* prsi=ws.alloc<double>(km+1);for(int j=0;j<km+1;++j)sm_at(prsi,j)=input[(offset+j)*nc+column];offset+=km+1;
double* prsl=ws.alloc<double>(km);for(int j=0;j<km;++j)sm_at(prsl,j)=input[(offset+j)*nc+column];offset+=km;
double* prslk=ws.alloc<double>(km);for(int j=0;j<km;++j)sm_at(prslk,j)=input[(offset+j)*nc+column];offset+=km;
double* phii=ws.alloc<double>(km+1);for(int j=0;j<km+1;++j)sm_at(phii,j)=input[(offset+j)*nc+column];offset+=km+1;
double* phil=ws.alloc<double>(km);for(int j=0;j<km;++j)sm_at(phil,j)=input[(offset+j)*nc+column];offset+=km;
double* psk=ws.alloc<double>(1);sm_at(psk,0)=input[(offset+0)*nc+column];
double* rbsoil=ws.alloc<double>(1);sm_at(rbsoil,0)=input[(offset+1)*nc+column];
double* zorl=ws.alloc<double>(1);sm_at(zorl,0)=input[(offset+2)*nc+column];
double* tsea=ws.alloc<double>(1);sm_at(tsea,0)=input[(offset+3)*nc+column];
double* heat=ws.alloc<double>(1);sm_at(heat,0)=input[(offset+4)*nc+column];
double* evap=ws.alloc<double>(1);sm_at(evap,0)=input[(offset+5)*nc+column];
double* stress=ws.alloc<double>(1);sm_at(stress,0)=input[(offset+6)*nc+column];
double* spd1=ws.alloc<double>(1);sm_at(spd1,0)=input[(offset+7)*nc+column];
double* u10m=ws.alloc<double>(1);sm_at(u10m,0)=input[(offset+8)*nc+column];
double* v10m=ws.alloc<double>(1);sm_at(v10m,0)=input[(offset+9)*nc+column];
double* fm=ws.alloc<double>(1);sm_at(fm,0)=input[(offset+10)*nc+column];
double* fh=ws.alloc<double>(1);sm_at(fh,0)=input[(offset+11)*nc+column];
double* xmu=ws.alloc<double>(1);sm_at(xmu,0)=input[(offset+12)*nc+column];
double* garea=ws.alloc<double>(1);sm_at(garea,0)=input[(offset+13)*nc+column];
double* zvfun=ws.alloc<double>(1);sm_at(zvfun,0)=input[(offset+14)*nc+column];
double* sigmaf=ws.alloc<double>(1);sm_at(sigmaf,0)=input[(offset+15)*nc+column];
offset+=16;
double* du=ws.alloc<double>(km);for(int j=0;j<km;++j)sm_at(du,j)=0.;
double* dv=ws.alloc<double>(km);for(int j=0;j<km;++j)sm_at(dv,j)=0.;
double* tdt=ws.alloc<double>(km);for(int j=0;j<km;++j)sm_at(tdt,j)=0.;
double* rtg=ws.alloc<double>(ntrac*km);for(int j=0;j<ntrac*km;++j)sm_at(rtg,j)=0.;
double* hpbl=ws.alloc<double>(1);sm_at(hpbl,0)=0.;
double* dkt=ws.alloc<double>(km);for(int j=0;j<km;++j)sm_at(dkt,j)=0.;
double* dku=ws.alloc<double>(km);for(int j=0;j<km;++j)sm_at(dku,j)=0.;
double* del=ws.alloc<double>(km);for(int j=0;j<km;++j)sm_at(del,j)=0.;
double* usfco=ws.alloc<double>(1);sm_at(usfco,0)=0.;
double* vsfco=ws.alloc<double>(1);sm_at(vsfco,0)=0.;
double* dusfc=ws.alloc<double>(1);sm_at(dusfc,0)=0.;
double* dvsfc=ws.alloc<double>(1);sm_at(dvsfc,0)=0.;
double* dtsfc=ws.alloc<double>(1);sm_at(dtsfc,0)=0.;
double* dqsfc=ws.alloc<double>(1);sm_at(dqsfc,0)=0.;
int* kpbl=ws.alloc<int>(1);sm_at(kpbl,0)=0;
int* kinver=ws.alloc<int>(1);sm_at(kinver,0)=0;
// ldiag3d is hardcoded false below, so dtidx/dtend are never dereferenced.
int* dtidx=(int*)nullptr;
double* dtend=(double*)nullptr;
sm_at(kinver,0)=km;for(int j=0;j<km;++j)sm_at(del,j)=sm_sub(sm_at(prsi,j),sm_at(prsi,j+1));
#ifndef SM_OPT_DSPHEAT
#ifdef SM_GFS_V17
// GFS v17 (ufsatm production/GFS.v17 GFS_typedefs defaults, which the GFS v17
// namelist leaves in force, and its dspheat = .true.): GFS compiles these
// initialisers with -fdefault-real-8, so 0.13 and 0.1 are binary64 values.
#define SM_OPT_DSPHEAT true
#define SM_OPT_XKZM_M 1.
#define SM_OPT_XKZM_H 1.
#define SM_OPT_XKZM_S 1.
#define SM_OPT_DSPFAC 1.
#define SM_OPT_BL_UPFR 0.13
#define SM_OPT_BL_DNFR 0.1
#define SM_OPT_RLMX 300.
#define SM_OPT_ELMX 300.
#define SM_OPT_SFC_RLM 0
#define SM_OPT_TC_PBL 0
#else
#define SM_OPT_DSPHEAT false
#define SM_OPT_XKZM_M 1.
#define SM_OPT_XKZM_H 0.01
#define SM_OPT_XKZM_S 0.2
#define SM_OPT_DSPFAC 1.
#define SM_OPT_BL_UPFR 0.13
#define SM_OPT_BL_DNFR 0.13
#define SM_OPT_RLMX 300.
#define SM_OPT_ELMX 300.
#define SM_OPT_SFC_RLM 1
#define SM_OPT_TC_PBL 0
#endif
#endif
char errmsg[1];int errflg=0;
sm_satmedmfvdifq_run(1,km,ntrac,2,3,4,ntrac,sm_g,sm_rd,sm_cp,sm_rv,sm_hvap,sm_hfus,sm_fvirt,sm_eps,sm_epsm1,dv,du,tdt,rtg,u1,v1,t1,q1,usfco,vsfco,0,swh,hlw,xmu,garea,zvfun,sigmaf,psk,rbsoil,zorl,u10m,v10m,fm,fh,tsea,heat,evap,stress,spd1,kpbl,prsi,del,prsl,prslk,phii,phil,dt,SM_OPT_DSPHEAT,dusfc,dvsfc,dtsfc,dqsfc,hpbl,dkt,dku,kinver,SM_OPT_XKZM_M,SM_OPT_XKZM_H,SM_OPT_XKZM_S,SM_OPT_DSPFAC,SM_OPT_BL_UPFR,SM_OPT_BL_DNFR,SM_OPT_RLMX,SM_OPT_ELMX,SM_OPT_SFC_RLM,SM_OPT_TC_PBL,1,dtend,dtidx,1,2,3,1,false,false,errmsg,errflg,ws);
offset=0;
for(int j=0;j<km;++j)output[(offset+j)*nc+column]=sm_at(du,j);offset+=km;
for(int j=0;j<km;++j)output[(offset+j)*nc+column]=sm_at(dv,j);offset+=km;
for(int j=0;j<km;++j)output[(offset+j)*nc+column]=sm_at(tdt,j);offset+=km;
for(int j=0;j<ntrac*km;++j)output[(offset+j)*nc+column]=sm_at(rtg,j);offset+=ntrac*km;
output[offset*nc+column]=sm_at(hpbl,0);offset+=1;
for(int j=0;j<km;++j)output[(offset+j)*nc+column]=sm_at(dkt,j);offset+=km;
for(int j=0;j<km;++j)output[(offset+j)*nc+column]=sm_at(dku,j);offset+=km;
output[offset*nc+column]=sm_at(dusfc,0);++offset;
output[offset*nc+column]=sm_at(dvsfc,0);++offset;
output[offset*nc+column]=sm_at(dtsfc,0);++offset;
output[offset*nc+column]=sm_at(dqsfc,0);++offset;
output_kpbl[column]=sm_at(kpbl,0);
#ifdef GPUWM_SATMEDMF_HOST
highwater[column]=ws.highwater;
#else
atomicMax(highwater, ws.highwater);
#endif
}
#ifdef GPUWM_SATMEDMF_HOST
extern "C" void satmedmf_host(int nc,int km,int ntrac,double dt,const double* input,double* output,int* kpbl,const double* table,int* highwater){
int cap=(220+16*ntrac)*km+4096;
std::vector<double> scratch(cap,0.);for(int c=0;c<nc;++c)sm_run_column(c,nc,km,ntrac,dt,input,output,kpbl,scratch.data(),cap,table,highwater);}
#else
// capacity comes last so the first ten arguments keep their places (table is argument 8).
extern "C" __global__ void satmedmf_column(int nc,int km,int ntrac,double dt,const double* input,double* output,int* kpbl,double* scratch,const double* table,int* max_highwater,int capacity){
int c=blockIdx.x*blockDim.x+threadIdx.x;if(c>=nc)return;
double* tile_base=scratch + (long long)(c>>5)*(long long)capacity*SM_TILE + (c&31);
sm_run_column(c,nc,km,ntrac,dt,input,output,kpbl,tile_base,capacity,table,max_highwater);}

// Fused zero-copy physics driver entry: reads (nz, ncol_total) FP32 arrays directly into
// warp-coalesced FP64 workspace, runs exact sm_satmedmfvdifq_run, checks finiteness & denom
// in device status[3], and writes (nz, ncol_total) FP32 tendencies directly (0 B diff!).
extern "C" __global__ void satmedmf_column_physics_f32(
    int col0, int nc, long long ncol_total, int km, int ntrac, double dt, double dx_dy,
    const float* __restrict__ u_in, const float* __restrict__ v_in,
    const float* __restrict__ t_in, const float* __restrict__ swh_in,
    const float* __restrict__ hlw_in, const float* __restrict__ prsl_in,
    const float* __restrict__ prsi_in, const float* __restrict__ zif_in,
    const float* __restrict__ rho0_in, const float* __restrict__ znt_in,
    const float* __restrict__ vegfra_in, const float* __restrict__ xland_in,
    const float* __restrict__ br_in, const float* __restrict__ tsk_in,
    const float* __restrict__ hfx_in, const float* __restrict__ qfx_in,
    const float* __restrict__ ust_in, const float* __restrict__ wspd_in,
    const float* __restrict__ u10_in, const float* __restrict__ v10_in,
    const float* __restrict__ fm_in, const float* __restrict__ fh_in,
    const float* __restrict__ msft_in,
    const float* const* __restrict__ q_in_ptrs,
    float* __restrict__ du_out, float* __restrict__ dv_out,
    float* __restrict__ dtheta_out, float* __restrict__ dtke_out,
    float* const* __restrict__ dq_out_ptrs,
    float* __restrict__ pblh_out, int* __restrict__ kpbl_out,
    float* __restrict__ exch_h_out, float* __restrict__ exch_m_out,
    double* scratch, int capacity, const double* table, int* status)
{
 int c = blockIdx.x * blockDim.x + threadIdx.x;
 if (c >= nc) return;
 long long g = (long long)col0 + c;
 double* tile_base = scratch + (long long)(c >> 5) * (long long)capacity * SM_TILE + (c & 31);
 SMWorkspace ws(tile_base, table, capacity);
 const double rcp = sm_div(sm_rd, sm_cp);

 double* u1 = ws.alloc<double>(km);
 double* v1 = ws.alloc<double>(km);
 double* t1 = ws.alloc<double>(km);
 double* q1 = ws.alloc<double>(ntrac * km);
 double* swh = ws.alloc<double>(km);
 double* hlw = ws.alloc<double>(km);
 double* prsi = ws.alloc<double>(km + 1);
 double* prsl = ws.alloc<double>(km);
 double* prslk = ws.alloc<double>(km);
 double* phii = ws.alloc<double>(km + 1);
 double* phil = ws.alloc<double>(km);

 const float* qv_ptr = q_in_ptrs[0];
 const double z0 = (double)zif_in[g];
 double zi_prev = 0.0;
 sm_at(phii, 0) = 0.0;
 sm_at(prsi, 0) = (double)prsi_in[g];
 for (int j = 0; j < km; ++j) {
  long long idx = (long long)j * ncol_total + g;
  long long idx1 = (long long)(j + 1) * ncol_total + g;
  sm_at(u1, j) = (double)u_in[idx];
  sm_at(v1, j) = (double)v_in[idx];
  sm_at(t1, j) = (double)t_in[idx];
  double p_val = (double)prsl_in[idx];
  sm_at(prsl, j) = p_val;
  sm_at(prsi, j + 1) = (double)prsi_in[idx1];
  double ex = sm_pow(sm_div(p_val, 100000.), rcp);
  sm_at(prslk, j) = ex;
  sm_at(swh, j) = (double)swh_in[idx] * ex;
  sm_at(hlw, j) = (double)hlw_in[idx] * ex;
  double zi_next = (double)zif_in[idx1] - z0;
  sm_at(phii, j + 1) = zi_next * 9.80665;
  sm_at(phil, j) = (0.5 * (zi_prev + zi_next)) * 9.80665;
  zi_prev = zi_next;
  double rv = (double)qv_ptr[idx];
  double denom = 1.0 + rv;
  for (int m = 0; m < ntrac - 1; ++m) {
   const float* sp = q_in_ptrs[m];
   sm_at(q1, m * km + j) = (sp == nullptr) ? 0.0 : ((double)sp[idx] / denom);
  }
  sm_at(q1, (ntrac - 1) * km + j) = (double)q_in_ptrs[ntrac - 1][idx];
 }

 double psk_v = sm_pow(sm_div(sm_at(prsi, 0), 100000.), rcp);
 double rho_v = (double)rho0_in[g];
 double rough_v = (double)znt_in[g];
 double green_v = (double)vegfra_in[g] * 0.01;
 double zlo = (double)(0.1f);
 double rf = (rough_v - zlo) / (1.0 - zlo);
 if (rf < 0.0) rf = 0.0; else if (rf > 1.0) rf = 1.0;
 double gmax = green_v > 0.1 ? green_v : 0.1;
 double zvfun_v = ((double)xland_in[g] < 1.5) ? sqrt(rf * gmax) : 0.0;
 double msft_v = (double)msft_in[g];

 double* psk=ws.alloc<double>(1); sm_at(psk,0)=psk_v;
 double* rbsoil=ws.alloc<double>(1); sm_at(rbsoil,0)=(double)br_in[g];
 double* zorl=ws.alloc<double>(1); sm_at(zorl,0)=100.0*rough_v;
 double* tsea=ws.alloc<double>(1); sm_at(tsea,0)=(double)tsk_in[g];
 double* heat=ws.alloc<double>(1); sm_at(heat,0)=(double)hfx_in[g]/(rho_v*1004.6);
 double* evap=ws.alloc<double>(1); sm_at(evap,0)=(double)qfx_in[g]/rho_v;
 double* stress=ws.alloc<double>(1); double ust_v=(double)ust_in[g]; sm_at(stress,0)=ust_v*ust_v;
 double* spd1=ws.alloc<double>(1); sm_at(spd1,0)=(double)wspd_in[g];
 double* u10m=ws.alloc<double>(1); sm_at(u10m,0)=(double)u10_in[g];
 double* v10m=ws.alloc<double>(1); sm_at(v10m,0)=(double)v10_in[g];
 double* fm=ws.alloc<double>(1); sm_at(fm,0)=(double)fm_in[g];
 double* fh=ws.alloc<double>(1); sm_at(fh,0)=(double)fh_in[g];
 double* xmu=ws.alloc<double>(1); sm_at(xmu,0)=1.0;
 double* garea=ws.alloc<double>(1); sm_at(garea,0)=dx_dy/(msft_v*msft_v);
 double* zvfun=ws.alloc<double>(1); sm_at(zvfun,0)=zvfun_v;
 double* sigmaf=ws.alloc<double>(1); sm_at(sigmaf,0)=green_v;

 double* du=ws.alloc<double>(km); for(int j=0;j<km;++j) sm_at(du,j)=0.;
 double* dv=ws.alloc<double>(km); for(int j=0;j<km;++j) sm_at(dv,j)=0.;
 double* tdt=ws.alloc<double>(km); for(int j=0;j<km;++j) sm_at(tdt,j)=0.;
 double* rtg=ws.alloc<double>(ntrac*km); for(int j=0;j<ntrac*km;++j) sm_at(rtg,j)=0.;
 double* hpbl=ws.alloc<double>(1); sm_at(hpbl,0)=0.;
 double* dkt=ws.alloc<double>(km); for(int j=0;j<km;++j) sm_at(dkt,j)=0.;
 double* dku=ws.alloc<double>(km); for(int j=0;j<km;++j) sm_at(dku,j)=0.;
 double* del=ws.alloc<double>(km); for(int j=0;j<km;++j) sm_at(del,j)=sm_sub(sm_at(prsi,j),sm_at(prsi,j+1));
 double* usfco=ws.alloc<double>(1); sm_at(usfco,0)=0.;
 double* vsfco=ws.alloc<double>(1); sm_at(vsfco,0)=0.;
 double* dusfc=ws.alloc<double>(1); sm_at(dusfc,0)=0.;
 double* dvsfc=ws.alloc<double>(1); sm_at(dvsfc,0)=0.;
 double* dtsfc=ws.alloc<double>(1); sm_at(dtsfc,0)=0.;
 double* dqsfc=ws.alloc<double>(1); sm_at(dqsfc,0)=0.;
 int* kpbl=ws.alloc<int>(1); sm_at(kpbl,0)=0;
 int* kinver=ws.alloc<int>(1); sm_at(kinver,0)=km;
 // ldiag3d is hardcoded false below, so dtidx/dtend are never dereferenced.
 int* dtidx=(int*)nullptr;
 double* dtend=(double*)nullptr;
#ifndef SM_OPT_DSPHEAT
#ifdef SM_GFS_V17
// GFS v17 (ufsatm production/GFS.v17 GFS_typedefs defaults, which the GFS v17
// namelist leaves in force, and its dspheat = .true.): GFS compiles these
// initialisers with -fdefault-real-8, so 0.13 and 0.1 are binary64 values.
#define SM_OPT_DSPHEAT true
#define SM_OPT_XKZM_M 1.
#define SM_OPT_XKZM_H 1.
#define SM_OPT_XKZM_S 1.
#define SM_OPT_DSPFAC 1.
#define SM_OPT_BL_UPFR 0.13
#define SM_OPT_BL_DNFR 0.1
#define SM_OPT_RLMX 300.
#define SM_OPT_ELMX 300.
#define SM_OPT_SFC_RLM 0
#define SM_OPT_TC_PBL 0
#else
#define SM_OPT_DSPHEAT false
#define SM_OPT_XKZM_M 1.
#define SM_OPT_XKZM_H 0.01
#define SM_OPT_XKZM_S 0.2
#define SM_OPT_DSPFAC 1.
#define SM_OPT_BL_UPFR 0.13
#define SM_OPT_BL_DNFR 0.13
#define SM_OPT_RLMX 300.
#define SM_OPT_ELMX 300.
#define SM_OPT_SFC_RLM 1
#define SM_OPT_TC_PBL 0
#endif
#endif
 char errmsg[1]; int errflg=0;

 sm_satmedmfvdifq_run(1,km,ntrac,2,3,4,ntrac,sm_g,sm_rd,sm_cp,sm_rv,sm_hvap,sm_hfus,sm_fvirt,sm_eps,sm_epsm1,dv,du,tdt,rtg,u1,v1,t1,q1,usfco,vsfco,0,swh,hlw,xmu,garea,zvfun,sigmaf,psk,rbsoil,zorl,u10m,v10m,fm,fh,tsea,heat,evap,stress,spd1,kpbl,prsi,del,prsl,prslk,phii,phil,dt,SM_OPT_DSPHEAT,dusfc,dvsfc,dtsfc,dqsfc,hpbl,dkt,dku,kinver,SM_OPT_XKZM_M,SM_OPT_XKZM_H,SM_OPT_XKZM_S,SM_OPT_DSPFAC,SM_OPT_BL_UPFR,SM_OPT_BL_DNFR,SM_OPT_RLMX,SM_OPT_ELMX,SM_OPT_SFC_RLM,SM_OPT_TC_PBL,1,dtend,dtidx,1,2,3,1,false,false,errmsg,errflg,ws);

 int bad_fin = 0;
 int bad_den = 0;
 double hpbl_v = sm_at(hpbl, 0);
 if (!isfinite(hpbl_v) || !isfinite(sm_at(dusfc,0)) || !isfinite(sm_at(dvsfc,0)) || !isfinite(sm_at(dtsfc,0)) || !isfinite(sm_at(dqsfc,0))) bad_fin = 1;
 pblh_out[g] = (float)hpbl_v;
 kpbl_out[g] = sm_at(kpbl, 0);

 for (int j = 0; j < km; ++j) {
  long long idx = (long long)j * ncol_total + g;
  double du_v = sm_at(du, j), dv_v = sm_at(dv, j), tdt_v = sm_at(tdt, j);
  double dkt_v = sm_at(dkt, j), dku_v = sm_at(dku, j);
  double rtg_tke = sm_at(rtg, (ntrac - 1) * km + j);
  if (!isfinite(du_v) || !isfinite(dv_v) || !isfinite(tdt_v) || !isfinite(dkt_v) || !isfinite(dku_v) || !isfinite(rtg_tke)) bad_fin = 1;
  du_out[idx] = (float)du_v;
  dv_out[idx] = (float)dv_v;
  dtheta_out[idx] = (float)(tdt_v / sm_at(prslk, j));
  dtke_out[idx] = (float)rtg_tke;
  exch_h_out[idx] = (float)dkt_v;
  exch_m_out[idx] = (float)dku_v;

  double old_qv = sm_at(q1, j);
  double rtg_qv = sm_at(rtg, j);
  if (!isfinite(rtg_qv)) bad_fin = 1;
  double new_qv = old_qv + dt * rtg_qv;
  double den_old = 1.0 - old_qv;
  double den_new = 1.0 - new_qv;
  if (den_new <= 0.0) bad_den = 1;
  for (int m = 0; m < ntrac - 1; ++m) {
   double old_m = sm_at(q1, m * km + j);
   double rtg_m = sm_at(rtg, m * km + j);
   if (!isfinite(rtg_m)) bad_fin = 1;
   double new_m = old_m + dt * rtg_m;
   double rate_m = (new_m / den_new - old_m / den_old) / dt;
   dq_out_ptrs[m][idx] = (float)rate_m;
  }
 }
 atomicMax(&status[0], ws.highwater);
 if (bad_fin) atomicOr(&status[1], 1);
 if (bad_den) atomicOr(&status[2], 1);
 int err_bits = (ws.highwater > capacity ? 1 : 0) | (bad_fin ? 2 : 0) | (bad_den ? 4 : 0);
 if (err_bits) atomicOr(&status[3], err_bits);
}
#endif

#ifndef GPUWM_SATMEDMF_HOST
// funcphys.f90:841-888 and :1044-1074. Generated with WOOF's math routines.
extern "C" __global__ void satmedmf_fpvs_table(double* table) {
 int j=blockIdx.x*blockDim.x+threadIdx.x;if(j>=7501)return;
 double xinc=sm_div(sm_sub(330.,180.),7500.);
 double t=sm_add(180.,sm_mul((double)j,xinc));
 double tr=sm_div(273.16,t);
 double dl=sm_sub(1846.,4185.5),di=sm_sub(1846.,2106.);
 double al=sm_div(-dl,sm_rv),ai=sm_div(-di,sm_rv);
 double bl=sm_add(al,sm_div(sm_hvap,sm_mul(sm_rv,273.16)));
 double bi=sm_add(ai,sm_div(sm_add(sm_hvap,sm_hfus),sm_mul(sm_rv,273.16)));
 double pvl=sm_mul(sm_mul(610.78,sm_pow(tr,al)),sm_exp(sm_mul(bl,sm_sub(1.,tr))));
 double pvi=sm_mul(sm_mul(610.78,sm_pow(tr,ai)),sm_exp(sm_mul(bi,sm_sub(1.,tr))));
 if(t>=273.16)table[j]=pvl;
 else if(t<sm_sub(273.16,20.))table[j]=pvi;
 else{
  double tice=sm_sub(273.16,20.);
  double w=sm_div(sm_sub(t,tice),sm_sub(273.16,tice));
  table[j]=sm_add(sm_mul(w,pvl),sm_mul(sm_sub(1.,w),pvi));
 }
}
#endif

#ifndef GPUWM_SATMEDMF_HOST
extern "C" __global__ void satmedmf_exner(const double* p,const double* pi,double* exner,double* psk,int nc,int km){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i<nc*km)exner[i]=sm_pow(sm_div(p[i],100000.),sm_div(sm_rd,sm_cp));
 if(i<nc)psk[i]=sm_pow(sm_div(pi[i],100000.),sm_div(sm_rd,sm_cp));
}
#endif
