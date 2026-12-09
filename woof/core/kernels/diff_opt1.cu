// WRF v4.7.1 model-coordinate horizontal diffusion.
// module_big_step_utilities_em.F:2715-3060. Explicit REAL staging keeps
// coordinate fluxes separate from the unchanged diff_opt=2 kernels.
__device__ __forceinline__ float d1add(float a,float b){return __fadd_rn(a,b);}
__device__ __forceinline__ float d1sub(float a,float b){return __fsub_rn(a,b);}
__device__ __forceinline__ float d1mul(float a,float b){return __fmul_rn(a,b);}
__device__ __forceinline__ float d1four(float a,float b,float c,float d){
    return d1mul(0.25f,d1add(d1add(d1add(a,b),c),d));
}
__device__ __forceinline__ int d1index(int n,int size,int boundary){
    return boundary ? max(0,min(n,size-1)) : (n%size+size)%size;
}
struct Diff1 {
    const float *field,*km,*mu,*c1,*c2,*base,*msft,*msfu,*msfv;
    int nz,ny,nx,stag,bx,by,perturb;
    float rdx,rdy;  // read only by wrf_diff_opt1_value
    __device__ float mass(int k,int j,int i) const {
        return d1add(d1mul(c1[k],mu[d1index(j,ny,by)*nx+d1index(i,nx,bx)]),c2[k]);
    }
    __device__ float kval(int k,int j,int i) const {
        return km[(max(0,min(k,nz-1))*ny+d1index(j,ny,by))*nx+d1index(i,nx,bx)];
    }
    __device__ float fval(int k,int j,int i) const {
        int ii=stag==1 ? (bx ? max(0,min(i,nx)) : d1index(i,nx,0)) : d1index(i,nx,bx);
        int jj=stag==2 ? (by ? max(0,min(j,ny)) : d1index(j,ny,0)) : d1index(j,ny,by);
        return field[(k*(ny+(stag==2))+jj)*(nx+(stag==1))+ii];
    }
    __device__ float bval(int k,int j,int i) const {
        return base[(k*ny+d1index(j,ny,by))*nx+d1index(i,nx,bx)];
    }
    __device__ float map(int stagger,int j,int i) const {
        int width=nx+(stagger==1);
        int ii=stagger==1 && bx ? max(0,min(i,nx)) : d1index(i,nx,bx);
        int jj=stagger==2 && by ? max(0,min(j,ny)) : d1index(j,ny,by);
        return (stagger==1?msfu:stagger==2?msfv:msft)[jj*width+ii];
    }
    __device__ float delta(int k,int j1,int i1,int j0,int i0) const {
        float v=d1sub(fval(k,j1,i1),fval(k,j0,i0));
        if(perturb) v=d1add(d1sub(v,bval(k,j1,i1)),bval(k,j0,i0));
        return v;
    }
};

extern "C" __global__ void wrf_diff_opt1_horizontal(
    const float* field,const float* km,const float* mu,const float* c1,const float* c2,
    const float* base,const float* msft,const float* msfu,const float* msfv,
    float rdx,float rdy,float* tendency,int nz,int ny,int nx,
    int stag,int bx,int by,int perturb)
{
    int i=blockIdx.x*blockDim.x+threadIdx.x,j=blockIdx.y,k=blockIdx.z;
    int nxs=nx+(stag==1),nys=ny+(stag==2),nzs=nz+(stag==3);
    if(i>=nxs||j>=nys||k>=nzs||(stag==3&&(k==0||k==nz)))return;
    if(bx&&(i==0||i>=nx-(stag!=1)))return;
    if(by&&(j==0||j>=ny-(stag!=2)))return;
    Diff1 q={field,km,mu,c1,c2,base,msft,msfu,msfv,nz,ny,nx,stag,bx,by,perturb};
    float xm,xp,ym,yp;
    if(stag==1){
        xm=d1mul(d1mul(q.mass(k,j,i-1),q.kval(k,j,i-1)),rdx);
        xp=d1mul(d1mul(q.mass(k,j,i),q.kval(k,j,i)),rdx);
        ym=d1mul(d1mul(d1four(q.mass(k,j,i),q.mass(k,j-1,i),q.mass(k,j-1,i-1),q.mass(k,j,i-1)),
                      d1four(q.kval(k,j,i),q.kval(k,j-1,i),q.kval(k,j-1,i-1),q.kval(k,j,i-1))),rdy);
        yp=d1mul(d1mul(d1four(q.mass(k,j,i),q.mass(k,j+1,i),q.mass(k,j+1,i-1),q.mass(k,j,i-1)),
                      d1four(q.kval(k,j,i),q.kval(k,j+1,i),q.kval(k,j+1,i-1),q.kval(k,j,i-1))),rdy);
    }else if(stag==2){
        xm=d1mul(d1mul(d1four(q.mass(k,j,i),q.mass(k,j-1,i),q.mass(k,j-1,i-1),q.mass(k,j,i-1)),
                      d1four(q.kval(k,j,i),q.kval(k,j-1,i),q.kval(k,j-1,i-1),q.kval(k,j,i-1))),rdx);
        xp=d1mul(d1mul(d1four(q.mass(k,j,i),q.mass(k,j-1,i),q.mass(k,j-1,i+1),q.mass(k,j,i+1)),
                      d1four(q.kval(k,j,i),q.kval(k,j-1,i),q.kval(k,j-1,i+1),q.kval(k,j,i+1))),rdx);
        // This WRF v4.7.1 coordinate-v meridional row omits dry mass.
        ym=d1mul(q.kval(k,j-1,i),rdy);
        yp=d1mul(q.kval(k,j,i),rdy);
    }else if(stag==3){
        xm=d1mul(d1mul(d1four(q.mass(k,j,i),q.mass(k,j,i-1),q.mass(k,j,i),q.mass(k,j,i-1)),
                      d1four(q.kval(k,j,i),q.kval(k,j,i-1),q.kval(k-1,j,i),q.kval(k-1,j,i-1))),rdx);
        xp=d1mul(d1mul(d1four(q.mass(k,j,i+1),q.mass(k,j,i),q.mass(k,j,i+1),q.mass(k,j,i)),
                      d1four(q.kval(k,j,i+1),q.kval(k,j,i),q.kval(k-1,j,i+1),q.kval(k-1,j,i))),rdx);
        ym=d1mul(d1mul(d1mul(q.map(2,j,i),__fdiv_rn(1.0f,q.map(2,j,i))),
                      d1four(q.mass(k,j,i),q.mass(k,j-1,i),q.mass(k,j,i),q.mass(k,j-1,i))),
                      d1four(q.kval(k,j,i),q.kval(k,j-1,i),q.kval(k-1,j,i),q.kval(k-1,j-1,i)));
        ym=d1mul(ym,rdy);
        yp=d1mul(d1mul(d1mul(q.map(2,j+1,i),__fdiv_rn(1.0f,q.map(2,j+1,i))),
                      d1four(q.mass(k,j+1,i),q.mass(k,j,i),q.mass(k,j+1,i),q.mass(k,j,i))),
                      d1four(q.kval(k,j+1,i),q.kval(k,j,i),q.kval(k-1,j+1,i),q.kval(k-1,j,i)));
        yp=d1mul(yp,rdy);
    }else{
        xm=d1mul(d1mul(d1mul(d1mul(0.5f,d1add(q.kval(k,j,i),q.kval(k,j,i-1))),0.5f),
                      d1add(q.mass(k,j,i),q.mass(k,j,i-1))),rdx);
        xp=d1mul(d1mul(d1mul(d1mul(0.5f,d1add(q.kval(k,j,i+1),q.kval(k,j,i))),0.5f),
                      d1add(q.mass(k,j,i+1),q.mass(k,j,i))),rdx);
        ym=d1mul(d1mul(d1mul(d1mul(d1mul(q.map(2,j,i),__fdiv_rn(1.0f,q.map(2,j,i))),0.5f),
                      d1add(q.kval(k,j,i),q.kval(k,j-1,i))),0.5f),
                      d1add(q.mass(k,j,i),q.mass(k,j-1,i)));
        ym=d1mul(ym,rdy);
        yp=d1mul(d1mul(d1mul(d1mul(d1mul(q.map(2,j+1,i),__fdiv_rn(1.0f,q.map(2,j+1,i))),0.5f),
                      d1add(q.kval(k,j+1,i),q.kval(k,j,i))),0.5f),
                      d1add(q.mass(k,j+1,i),q.mass(k,j,i)));
        yp=d1mul(yp,rdy);
    }
    float map=q.map(stag==3?0:stag,j,i),map2=d1mul(map,map);
    float tx=d1mul(d1mul(map2,rdx),d1sub(d1mul(xp,q.delta(k,j,i+1,j,i)),d1mul(xm,q.delta(k,j,i,j,i-1))));
    float ty=d1mul(d1mul(map2,rdy),d1sub(d1mul(yp,q.delta(k,j+1,i,j,i)),d1mul(ym,q.delta(k,j,i,j-1,i))));
    int idx=(k*nys+j)*nxs+i;
    tendency[idx]=d1add(tendency[idx],d1add(tx,ty));
}

// The coordinate flux of one row at (k, j, i): wrf_diff_opt1_horizontal's
// arithmetic, operation for operation.  Returns 0 where that kernel writes
// nothing, which the two writing kernels below store, as the zeroed buffer it
// adds into would have held.
__device__ __forceinline__ float wrf_diff_opt1_value(const Diff1& q,int k,int j,int i){
    int nx=q.nx,ny=q.ny,nz=q.nz,stag=q.stag,bx=q.bx,by=q.by;
    float rdx=q.rdx,rdy=q.rdy;
    if(stag==3&&(k==0||k==nz))return 0.0f;
    if(bx&&(i==0||i>=nx-(stag!=1)))return 0.0f;
    if(by&&(j==0||j>=ny-(stag!=2)))return 0.0f;
    float xm,xp,ym,yp;
    if(stag==1){
        xm=d1mul(d1mul(q.mass(k,j,i-1),q.kval(k,j,i-1)),rdx);
        xp=d1mul(d1mul(q.mass(k,j,i),q.kval(k,j,i)),rdx);
        ym=d1mul(d1mul(d1four(q.mass(k,j,i),q.mass(k,j-1,i),q.mass(k,j-1,i-1),q.mass(k,j,i-1)),
                      d1four(q.kval(k,j,i),q.kval(k,j-1,i),q.kval(k,j-1,i-1),q.kval(k,j,i-1))),rdy);
        yp=d1mul(d1mul(d1four(q.mass(k,j,i),q.mass(k,j+1,i),q.mass(k,j+1,i-1),q.mass(k,j,i-1)),
                      d1four(q.kval(k,j,i),q.kval(k,j+1,i),q.kval(k,j+1,i-1),q.kval(k,j,i-1))),rdy);
    }else if(stag==2){
        xm=d1mul(d1mul(d1four(q.mass(k,j,i),q.mass(k,j-1,i),q.mass(k,j-1,i-1),q.mass(k,j,i-1)),
                      d1four(q.kval(k,j,i),q.kval(k,j-1,i),q.kval(k,j-1,i-1),q.kval(k,j,i-1))),rdx);
        xp=d1mul(d1mul(d1four(q.mass(k,j,i),q.mass(k,j-1,i),q.mass(k,j-1,i+1),q.mass(k,j,i+1)),
                      d1four(q.kval(k,j,i),q.kval(k,j-1,i),q.kval(k,j-1,i+1),q.kval(k,j,i+1))),rdx);
        ym=d1mul(q.kval(k,j-1,i),rdy);
        yp=d1mul(q.kval(k,j,i),rdy);
    }else if(stag==3){
        xm=d1mul(d1mul(d1four(q.mass(k,j,i),q.mass(k,j,i-1),q.mass(k,j,i),q.mass(k,j,i-1)),
                      d1four(q.kval(k,j,i),q.kval(k,j,i-1),q.kval(k-1,j,i),q.kval(k-1,j,i-1))),rdx);
        xp=d1mul(d1mul(d1four(q.mass(k,j,i+1),q.mass(k,j,i),q.mass(k,j,i+1),q.mass(k,j,i)),
                      d1four(q.kval(k,j,i+1),q.kval(k,j,i),q.kval(k-1,j,i+1),q.kval(k-1,j,i))),rdx);
        ym=d1mul(d1mul(d1mul(q.map(2,j,i),__fdiv_rn(1.0f,q.map(2,j,i))),
                      d1four(q.mass(k,j,i),q.mass(k,j-1,i),q.mass(k,j,i),q.mass(k,j-1,i))),
                      d1four(q.kval(k,j,i),q.kval(k,j-1,i),q.kval(k-1,j,i),q.kval(k-1,j-1,i)));
        ym=d1mul(ym,rdy);
        yp=d1mul(d1mul(d1mul(q.map(2,j+1,i),__fdiv_rn(1.0f,q.map(2,j+1,i))),
                      d1four(q.mass(k,j+1,i),q.mass(k,j,i),q.mass(k,j+1,i),q.mass(k,j,i))),
                      d1four(q.kval(k,j+1,i),q.kval(k,j,i),q.kval(k-1,j+1,i),q.kval(k-1,j,i)));
        yp=d1mul(yp,rdy);
    }else{
        xm=d1mul(d1mul(d1mul(d1mul(0.5f,d1add(q.kval(k,j,i),q.kval(k,j,i-1))),0.5f),
                      d1add(q.mass(k,j,i),q.mass(k,j,i-1))),rdx);
        xp=d1mul(d1mul(d1mul(d1mul(0.5f,d1add(q.kval(k,j,i+1),q.kval(k,j,i))),0.5f),
                      d1add(q.mass(k,j,i+1),q.mass(k,j,i))),rdx);
        ym=d1mul(d1mul(d1mul(d1mul(d1mul(q.map(2,j,i),__fdiv_rn(1.0f,q.map(2,j,i))),0.5f),
                      d1add(q.kval(k,j,i),q.kval(k,j-1,i))),0.5f),
                      d1add(q.mass(k,j,i),q.mass(k,j-1,i)));
        ym=d1mul(ym,rdy);
        yp=d1mul(d1mul(d1mul(d1mul(d1mul(q.map(2,j+1,i),__fdiv_rn(1.0f,q.map(2,j+1,i))),0.5f),
                      d1add(q.kval(k,j+1,i),q.kval(k,j,i))),0.5f),
                      d1add(q.mass(k,j+1,i),q.mass(k,j,i)));
        yp=d1mul(yp,rdy);
    }
    float map=q.map(stag==3?0:stag,j,i),map2=d1mul(map,map);
    float tx=d1mul(d1mul(map2,rdx),d1sub(d1mul(xp,q.delta(k,j,i+1,j,i)),d1mul(xm,q.delta(k,j,i,j,i-1))));
    float ty=d1mul(d1mul(map2,rdy),d1sub(d1mul(yp,q.delta(k,j+1,i,j,i)),d1mul(ym,q.delta(k,j,i,j-1,i))));
    return d1add(tx,ty);
}

// wrf_diff_opt1_horizontal into a buffer it OWNS: every cell of the row's
// grid is written, as 0 + the flux the adding kernel would add to a zeroed
// buffer (the same word, -0 included), so the caller's memset is not needed.
extern "C" __global__ void wrf_diff_opt1_horizontal_set(
    const float* field,const float* km,const float* mu,const float* c1,const float* c2,
    const float* base,const float* msft,const float* msfu,const float* msfv,
    float rdx,float rdy,float* tendency,int nz,int ny,int nx,
    int stag,int bx,int by,int perturb)
{
    int i=blockIdx.x*blockDim.x+threadIdx.x,j=blockIdx.y*blockDim.y+threadIdx.y,k=blockIdx.z;
    int nxs=nx+(stag==1),nys=ny+(stag==2),nzs=nz+(stag==3);
    if(i>=nxs||j>=nys||k>=nzs)return;
    Diff1 q={field,km,mu,c1,c2,base,msft,msfu,msfv,nz,ny,nx,stag,bx,by,perturb,rdx,rdy};
    tendency[(k*nys+j)*nxs+i]=d1add(0.0f,wrf_diff_opt1_value(q,k,j,i));
}

// Up to eight unstaggered, unperturbed scalar rows that share K and the
// coupled mass (the moisture, number and chemistry rows of one step) in one
// launch.  Each row's word is wrf_diff_opt1_value's; the coefficient words
// they share are formed by the same operations on the same inputs for every
// row, so computing them once per cell changes no row.
extern "C" __global__ void wrf_diff_opt1_scalars_set(
    const float* f0,float* t0,const float* f1,float* t1,const float* f2,float* t2,
    const float* f3,float* t3,const float* f4,float* t4,const float* f5,float* t5,
    const float* f6,float* t6,const float* f7,float* t7,int nrows,
    const float* km,const float* mu,const float* c1,const float* c2,
    const float* msft,const float* msfu,const float* msfv,
    float rdx,float rdy,int nz,int ny,int nx,int bx,int by)
{
    const float* fs[8]={f0,f1,f2,f3,f4,f5,f6,f7};
    float* ts[8]={t0,t1,t2,t3,t4,t5,t6,t7};
    int i=blockIdx.x*blockDim.x+threadIdx.x,j=blockIdx.y*blockDim.y+threadIdx.y,k=blockIdx.z;
    if(i>=nx||j>=ny||k>=nz)return;
    int idx=(k*ny+j)*nx+i;
    if((bx&&(i==0||i>=nx-1))||(by&&(j==0||j>=ny-1))){
        #pragma unroll
        for(int s=0;s<8;++s) if(s<nrows) ts[s][idx]=0.0f;
        return;
    }
    Diff1 q={f0,km,mu,c1,c2,f0,msft,msfu,msfv,nz,ny,nx,0,bx,by,0,rdx,rdy};
    float xm=d1mul(d1mul(d1mul(d1mul(0.5f,d1add(q.kval(k,j,i),q.kval(k,j,i-1))),0.5f),
                  d1add(q.mass(k,j,i),q.mass(k,j,i-1))),rdx);
    float xp=d1mul(d1mul(d1mul(d1mul(0.5f,d1add(q.kval(k,j,i+1),q.kval(k,j,i))),0.5f),
                  d1add(q.mass(k,j,i+1),q.mass(k,j,i))),rdx);
    float ym=d1mul(d1mul(d1mul(d1mul(d1mul(q.map(2,j,i),__fdiv_rn(1.0f,q.map(2,j,i))),0.5f),
                  d1add(q.kval(k,j,i),q.kval(k,j-1,i))),0.5f),
                  d1add(q.mass(k,j,i),q.mass(k,j-1,i)));
    ym=d1mul(ym,rdy);
    float yp=d1mul(d1mul(d1mul(d1mul(d1mul(q.map(2,j+1,i),__fdiv_rn(1.0f,q.map(2,j+1,i))),0.5f),
                  d1add(q.kval(k,j+1,i),q.kval(k,j,i))),0.5f),
                  d1add(q.mass(k,j+1,i),q.mass(k,j,i)));
    yp=d1mul(yp,rdy);
    float map=q.map(0,j,i),map2=d1mul(map,map);
    float cx=d1mul(map2,rdx),cy=d1mul(map2,rdy);
    #pragma unroll
    for(int s=0;s<8;++s){
        if(s>=nrows)break;
        q.field=fs[s];
        float tx=d1mul(cx,d1sub(d1mul(xp,q.delta(k,j,i+1,j,i)),d1mul(xm,q.delta(k,j,i,j,i-1))));
        float ty=d1mul(cy,d1sub(d1mul(yp,q.delta(k,j+1,i,j,i)),d1mul(ym,q.delta(k,j,i,j-1,i))));
        ts[s][idx]=d1add(0.0f,d1add(tx,ty));
    }
}

// module_diffusion_em.F:1934-2044, diff_opt=1 has no slope reduction.
extern "C" __global__ void wrf_diff_opt1_km4(const float* d11,const float* d22,
    const float* d12,const float* msft,float dx,float dy,float cs,float pr,
    float* km,float* kh,int nz,int ny,int nx,int bx,int by)
{
    int i=blockIdx.x*blockDim.x+threadIdx.x,j=blockIdx.y,k=blockIdx.z;
    if(i>=nx||j>=ny||k>=nz)return;
    int idx=(k*ny+j)*nx+i;
    if((bx&&(i==0||i==nx-1))||(by&&(j==0||j==ny-1))){km[idx]=kh[idx]=0.0f;return;}
    int ip=d1index(i+1,nx,bx),jp=d1index(j+1,ny,by);
    float d=d1sub(d11[idx],d22[idx]);
    float cross=d1four(d12[idx],d12[(k*ny+jp)*nx+i],d12[(k*ny+j)*nx+ip],d12[(k*ny+jp)*nx+ip]);
    float strain=sqrtf(d1add(d1mul(0.25f,d1mul(d,d)),d1mul(cross,cross)));
    float map=msft[j*nx+i],length=sqrtf(__fdiv_rn(d1mul(__fdiv_rn(dx,map),dy),map));
    float value=fminf(d1mul(d1mul(d1mul(d1mul(cs,cs),length),length),strain),d1mul(10.0f,length));
    km[idx]=value;kh[idx]=__fdiv_rn(value,pr);
}
