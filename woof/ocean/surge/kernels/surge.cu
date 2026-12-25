// SPDX-License-Identifier: Apache-2.0
// Original regular-grid finite-volume SWE implementation. No ADCIRC code.
// MUSCL hydrostatic reconstruction, HLL flux, SSPRK2, spherical metrics,
// wet/dry fronts, air stress, atmospheric pressure, Coriolis, Manning drag.
// Kernels only: gpuwm/ocean/surge/_gpu.py compiles this text with the runtime compiler
// (NVRTC on NVIDIA, hiprtc on AMD), so no CUDA toolkit is needed; driver.py owns the time loop.
#ifndef INFINITY
#define INFINITY __int_as_float(0x7f800000)
#endif
#ifndef NAN
#define NAN __int_as_float(0x7fc00000)
#endif
struct Parameters {
    int nx,ny,fx,fy,nt,ng,boundary_mask;
    double west,south,dlon,dlat,fwest,fsouth,fdlon,fdlat,duration,max_dt,output_interval;
    float dry,manning,cfl,reference_pressure,initial_level;
};
struct State { double h; float x,y; };
struct Flux { double h,x,y,pl,pr; };
struct Riemann { double h,x,y; };
struct Clock { double t,stop; float dt,wave; unsigned long long steps; int bad; float worst_negative; double boundary,roundoff; };
struct Statistics { double volume; float max_eta,max_speed,min_h; unsigned long long wet_land; };
constexpr float G=9.80665f,RHO=1025.f,AIR=1.225f;
constexpr double RAD=0.017453292519943295,EARTH=6371000.;
__device__ float mm(float a,float b){return a*b<=0.f?0.f:copysignf(fminf(fabsf(a),fabsf(b)),a);}
__device__ State primitive(State a,float b,float dry){float inv=a.h>dry?1.f/a.h:0.f;return {a.h+b,a.x*inv,a.y*inv};}
__device__ double latitude(Parameters p,int j){return (p.south+j*p.dlat)*RAD;}
__device__ double dx(Parameters p,int j){return EARTH*p.dlon*RAD*cos(latitude(p,j));}
__device__ float tide(Parameters p,const double*times,const double*values,double t){
    int lo=0,hi=p.nt-1;while(hi-lo>1){int mid=(hi+lo)/2;if(times[mid]<=t)lo=mid;else hi=mid;}
    float w=float(fmax(0.,fmin(1.,(t-times[lo])/(times[hi]-times[lo]))));return float(values[lo]*(1-w)+values[hi]*w);
}
__device__ float sample(Parameters p,const float*f,const double*times,int component,double lon,double lat,double t){
    double xx=fmax(0.,fmin(p.fx-1.000001,(lon-p.fwest)/p.fdlon));
    double yy=fmax(0.,fmin(p.fy-1.000001,(lat-p.fsouth)/p.fdlat));int i=int(xx),j=int(yy);float x=xx-i,y=yy-j;
    int lo=0,hi=p.nt-1;while(hi-lo>1){int mid=(hi+lo)/2;if(times[mid]<=t)lo=mid;else hi=mid;}
    float w=float(fmax(0.,fmin(1.,(t-times[lo])/(times[hi]-times[lo]))));
    int n=p.fx*p.fy;const float*a=f+(lo*3+component)*n,*b=f+(hi*3+component)*n;
    int k=j*p.fx+i;
    float va=(1-y)*((1-x)*a[k]+x*a[k+1])+y*((1-x)*a[k+p.fx]+x*a[k+p.fx+1]);
    float vb=(1-y)*((1-x)*b[k]+x*b[k+1])+y*((1-x)*b[k+p.fx]+x*b[k+p.fx+1]);return (1-w)*va+w*vb;
}
extern "C" __global__ void init(Parameters p,const float*bed,State*u,float*maxeta,float*maxdepth){
    int k=blockIdx.x*blockDim.x+threadIdx.x;if(k>=p.nx*p.ny)return;
    double h=fmax(double(p.initial_level)-bed[k],0.);u[k]={h,0,0};maxeta[k]=h>p.dry?0.f:-INFINITY;
    maxdepth[k]=bed[k]>=p.initial_level?0.f:NAN;
}
extern "C" __global__ void reset_wave(Clock*c){c->wave=0;}
extern "C" __global__ void wave(Parameters p,const State*u,Clock*c){
    __shared__ float v[256];int k=blockIdx.x*blockDim.x+threadIdx.x;float x=0;
    if(k<p.nx*p.ny && c->t<c->stop){State a=u[k];float inv=a.h>p.dry?1.f/a.h:0.f;float speed=sqrtf(G*fmaxf(a.h,0.f));
      x=(fabsf(a.x)*inv+speed)/float(dx(p,k/p.nx))+(fabsf(a.y)*inv+speed)/float(EARTH*p.dlat*RAD);}
    v[threadIdx.x]=x;__syncthreads();for(int s=128;s;s>>=1){if(threadIdx.x<s)v[threadIdx.x]=fmaxf(v[threadIdx.x],v[threadIdx.x+s]);__syncthreads();}
    if(threadIdx.x==0)atomicMax(reinterpret_cast<int*>(&c->wave),__float_as_int(v[0]));
}
extern "C" __global__ void timestep(Parameters p,Clock*c){c->dt=float(fmin(c->stop-c->t,fmin(p.max_dt,double(p.cfl/fmaxf(c->wave,1e-12f)))));}
__device__ State reconstruct(Parameters p,const State*u,const float*bed,int k,int normal,float side){
    State a=primitive(u[k],bed[k],p.dry);int i=k%p.nx,j=k/p.nx;
    if((normal==0&&(i==0||i==p.nx-1))||(normal==1&&(j==0||j==p.ny-1))||u[k].h<=p.dry)return a;
    int stride=normal==0?1:p.nx; if(u[k-stride].h<=p.dry||u[k+stride].h<=p.dry)return a;
    State l=primitive(u[k-stride],bed[k-stride],p.dry),r=primitive(u[k+stride],bed[k+stride],p.dry);
    float se=mm(a.h-l.h,r.h-a.h);se=copysignf(fminf(fabsf(se),2*u[k].h),se);
    return {a.h+side*0.5f*se,a.x+side*0.5f*mm(a.x-l.x,r.x-a.x),a.y+side*0.5f*mm(a.y-l.y,r.y-a.y)};
}
extern "C" __global__ void faces(Parameters p,const State*u,const float*bed,const float*forcing,const double*times,const double*tides,Clock*c,Flux*flux,int normal,int stage,const State*sea){
    if(c->dt<=0)return;int id=blockIdx.x*blockDim.x+threadIdx.x;
    int count=normal==0?(p.nx+1)*p.ny:p.nx*(p.ny+1);if(id>=count)return;
    int i=normal==0?id%(p.nx+1):id%p.nx,j=normal==0?id/(p.nx+1):id/p.nx;
    int lk=normal==0?j*p.nx+i-1:(j-1)*p.nx+i,rk=normal==0?j*p.nx+i:j*p.nx+i;
    bool left=normal==0?i==0:j==0,right=normal==0?i==p.nx:j==p.ny;
    if(left)lk=rk;if(right)rk=lk;
    State l=reconstruct(p,u,bed,lk,normal,1),r=reconstruct(p,u,bed,rk,normal,-1);
    float bl=bed[lk],br=bed[rk];
    if(left||right){
        State inner=primitive(u[left?rk:lk],bed[left?rk:lk],p.dry);l=r=inner;
        int bit=normal==0?(left?1:2):(left?4:8);
        State ghost=inner;
        if((p.boundary_mask&bit)&&u[left?rk:lk].h>p.dry){
            double t=c->t+(stage?c->dt:0);int cell=left?rk:lk;
            double lat=p.south+(cell/p.nx)*p.dlat,lon=p.west+(cell%p.nx)*p.dlon;
            float pressure=sample(p,forcing,times,2,lon,lat,t);
            float level=p.initial_level+tide(p,times,tides,t),outside=0;
            // The sea outside stands at the external level: see device_boundary in device.cu. With a tide it also
            // carries the tide's own current, taken from the same sea without weather (sea). That sea is its own
            // outside: the velocity below then holds its edge at the tide exactly.
            if(sea&&sea[cell].h>p.dry){State a=primitive(sea[cell],bed[cell],p.dry);
                outside=(normal==0?a.x:a.y)+(left?1.f:-1.f)*sqrtf(G/float(sea[cell].h))*float(level-a.h);}
            ghost.h=level+(p.reference_pressure-pressure)/(RHO*G);
            if(normal==0)ghost.x=outside;else ghost.y=outside;
        }else{if(normal==0)ghost.x=-inner.x;else ghost.y=-inner.y;}
        if(left)l=ghost;else r=ghost;
    }
    float top=fmaxf(bl,br);double hl=fmax(l.h-bl,0.),hr=fmax(r.h-br,0.);
    double hL=fmax(l.h-top,0.),hR=fmax(r.h-top,0.);
    float unL=normal==0?l.x:l.y,unR=normal==0?r.x:r.y;
    if(hL<=p.dry)l.x=l.y=unL=0;if(hR<=p.dry)r.x=r.y=unR=0;
    Riemann a={hL,hL*l.x,hL*l.y},b={hR,hR*r.x,hR*r.y};
    Riemann fa={hL*unL,hL*unL*l.x+(normal==0?0.5f*G*hL*hL:0),hL*unL*l.y+(normal==1?0.5f*G*hL*hL:0)};
    Riemann fb={hR*unR,hR*unR*r.x+(normal==0?0.5f*G*hR*hR:0),hR*unR*r.y+(normal==1?0.5f*G*hR*hR:0)};
    float sl=fminf(unL-sqrtf(G*hL),unR-sqrtf(G*hR)),sr=fmaxf(unL+sqrtf(G*hL),unR+sqrtf(G*hR));
    Riemann f={0,0,0};if(sl>=0)f=fa;else if(sr<=0)f=fb;else {double inv=1./(double(sr)-sl);f={(sr*fa.h-sl*fb.h+sl*sr*(b.h-a.h))*inv,(sr*fa.x-sl*fb.x+sl*sr*(b.x-a.x))*inv,(sr*fa.y-sl*fb.y+sl*sr*(b.y-a.y))*inv};}
    flux[id]={f.h,f.x,f.y,0.5f*G*(hl*hl-hL*hL),0.5f*G*(hr*hr-hR*hR)};
}
// Donor-cell draining limiter keeps both RK stages positive at moving shores.
// One shared face flux is scaled, preserving mass exchanged between cells.
extern "C" __global__ void draining(Parameters p,const State*u,const Flux*xf,const Flux*yf,Clock*c,float*theta){
    int k=blockIdx.x*blockDim.x+threadIdx.x;if(k>=p.nx*p.ny||c->dt<=0)return;int i=k%p.nx,j=k/p.nx;
    double lat=latitude(p,j);float n=cos(lat+0.5*p.dlat*RAD)/cos(lat),s=cos(lat-0.5*p.dlat*RAD)/cos(lat);
    float leaving=(fmaxf(0,xf[j*(p.nx+1)+i+1].h)+fmaxf(0,-xf[j*(p.nx+1)+i].h))/float(dx(p,j))+
       (n*fmaxf(0,yf[(j+1)*p.nx+i].h)+s*fmaxf(0,-yf[j*p.nx+i].h))/float(EARTH*p.dlat*RAD);
    theta[k]=leaving>0?fminf(1.f,fmaxf(u[k].h,0.f)/(c->dt*leaving)*(1.f-2e-7f)):1.f;
}
extern "C" __global__ void limit_faces(Parameters p,Flux*f,const float*theta,Clock*c,int normal){
    int id=blockIdx.x*blockDim.x+threadIdx.x;if(c->dt<=0)return;
    int count=normal==0?(p.nx+1)*p.ny:p.nx*(p.ny+1);if(id>=count)return;
    int i=normal==0?id%(p.nx+1):id%p.nx,j=normal==0?id/(p.nx+1):id/p.nx;
    int donor=normal==0?(f[id].h>=0?i-1:i):(f[id].h>=0?j-1:j);
    int length=normal==0?p.nx:p.ny;if(donor<0||donor>=length)return;
    int k=normal==0?j*p.nx+donor:donor*p.nx+i;float scale=theta[k];
    f[id].h*=scale;f[id].x*=scale;f[id].y*=scale;f[id].pl*=scale;f[id].pr*=scale;
}
extern "C" __global__ void advance(Parameters p,const State*u,const State*initial,State*out,const float*bed,const float*forcing,const double*times,const double*tides,Clock*c,const Flux*xf,const Flux*yf,int stage,float*maxeta,float*maxdepth){
    if(c->dt<=0)return;int k=blockIdx.x*blockDim.x+threadIdx.x;if(k>=p.nx*p.ny)return;int i=k%p.nx,j=k/p.nx;
    State a=u[k];float inv=a.h>p.dry?1.f/a.h:0.f;float ux=a.x*inv,uy=a.y*inv;
    double lat=latitude(p,j),cosc=cos(lat),cn=cos(lat+0.5*p.dlat*RAD),cs=cos(lat-0.5*p.dlat*RAD);
    float ddx=float(dx(p,j)),ddy=float(EARTH*p.dlat*RAD),n=float(cn/cosc),s=float(cs/cosc);
    Flux w=xf[j*(p.nx+1)+i],e=xf[j*(p.nx+1)+i+1],b=yf[j*p.nx+i],t=yf[(j+1)*p.nx+i];
    double dh=-(e.h-w.h)/ddx-(n*t.h-s*b.h)/ddy;
    float qx=-(e.x+e.pl-w.x-w.pr)/ddx-(n*t.x-s*b.x)/ddy;
    float qy=-(e.y-w.y)/ddx-(n*(t.y+t.pl)-s*(b.y+b.pr))/ddy+0.5f*G*a.h*a.h*(n-s)/ddy;
    double now=c->t+(stage?c->dt:0);double lon=p.west+i*p.dlon,latdeg=p.south+j*p.dlat;
    float wu=sample(p,forcing,times,0,lon,latdeg,now),wv=sample(p,forcing,times,1,lon,latdeg,now);
    float speed=hypotf(wu,wv),cd=fminf(0.0025f,(0.75f+0.067f*speed)*0.001f);
    float px=(sample(p,forcing,times,2,lon+p.dlon,latdeg,now)-sample(p,forcing,times,2,lon-p.dlon,latdeg,now))/(2*ddx);
    float py=(sample(p,forcing,times,2,lon,latdeg+p.dlat,now)-sample(p,forcing,times,2,lon,latdeg-p.dlat,now))/(2*ddy);
    float coriolis=float(1.458423e-4*sin(lat)),curvature=float(tan(lat)/EARTH);
    if(a.h>p.dry){qx+=AIR/RHO*cd*speed*wu-a.h/RHO*px+coriolis*a.y+a.h*ux*uy*curvature;
                   qy+=AIR/RHO*cd*speed*wv-a.h/RHO*py-coriolis*a.x-a.h*ux*ux*curvature;}
    State v={a.h+c->dt*dh,a.x+c->dt*qx,a.y+c->dt*qy};
    if(stage){State old=initial[k];v={(old.h+v.h)*0.5f,(old.x+v.x)*0.5f,(old.y+v.y)*0.5f};}
    if(!isfinite(v.h)||!isfinite(v.x)||!isfinite(v.y)){atomicAdd(&c->bad,1);v={0,0,0};}
    if(v.h<0){atomicMax(reinterpret_cast<int*>(&c->worst_negative),__float_as_int(-v.h));
        if(v.h < -1e-4f)atomicAdd(&c->bad,1);atomicAdd(&c->roundoff,(stage?1.:0.5)*double(-v.h)*ddx*ddy);v.h=0;}
    if(v.h<=p.dry)v.x=v.y=0;
    if(stage&&v.h>p.dry){float damping=1+c->dt*G*p.manning*p.manning*hypotf(v.x,v.y)/powf(v.h,7.f/3.f);v.x/=damping;v.y/=damping;}
    out[k]=v;
    double bv=0;if(i==0)bv-=w.h*ddy;if(i==p.nx-1)bv+=e.h*ddy;
    if(j==0)bv-=b.h*ddx*s;if(j==p.ny-1)bv+=t.h*ddx*n;
    if(bv!=0)atomicAdd(&c->boundary,0.5*c->dt*bv);
    if(stage){if(v.h>p.dry)maxeta[k]=fmaxf(maxeta[k],v.h+bed[k]-p.initial_level-tide(p,times,tides,c->t+c->dt));
        if(bed[k]>=p.initial_level)maxdepth[k]=fmaxf(maxdepth[k],v.h);}
}
extern "C" __global__ void tick(Clock*c){if(c->dt>0){c->t=fmin(c->stop,c->t+c->dt);++c->steps;}}
// The tide-only sea steps with the main sea's clock and keeps its own error count and boundary budget.
extern "C" __global__ void follow(const Clock*c,Clock*own){own->t=c->t;own->stop=c->stop;own->dt=c->dt;}
// Queued steps past the stop time have dt = 0 and leave the scratch states untouched.
extern "C" __global__ void keep(Parameters p,const Clock*c,State*u,const State*second){int k=blockIdx.x*blockDim.x+threadIdx.x;if(c->dt>0&&k<p.nx*p.ny)u[k]=second[k];}
extern "C" __global__ void extract(Parameters p,const State*u,const float*bed,float*eta){int k=blockIdx.x*blockDim.x+threadIdx.x;if(k<p.nx*p.ny)eta[k]=u[k].h>p.dry?u[k].h+bed[k]:NAN;}
extern "C" __global__ void gauge(Parameters p,const State*u,const float*bed,const int*cells,const double*times,const double*tides,Clock*c,float*values){int i=threadIdx.x+blockDim.x*blockIdx.x;if(i<p.ng){int k=cells[i];values[i]=u[k].h>p.dry?u[k].h+bed[k]-p.initial_level-tide(p,times,tides,c->t):NAN;}}
extern "C" __global__ void statistics(Parameters p,const State*u,const float*bed,Statistics*stats){
    int k=blockIdx.x*blockDim.x+threadIdx.x;if(k>=p.nx*p.ny)return;State a=u[k];
    atomicAdd(&stats->volume,double(a.h)*dx(p,k/p.nx)*EARTH*p.dlat*RAD);
    atomicMin(reinterpret_cast<int*>(&stats->min_h),__float_as_int(a.h));
    if(a.h>p.dry){atomicMax(reinterpret_cast<int*>(&stats->max_speed),__float_as_int(hypotf(a.x,a.y)/a.h));
        // float atomic max ordered via integer only for nonnegative anomaly here.
        atomicMax(reinterpret_cast<int*>(&stats->max_eta),__float_as_int(fmaxf(0,a.h+bed[k]-p.initial_level)));}
    if(bed[k]>=p.initial_level&&a.h>p.dry)atomicAdd(&stats->wet_land,1ULL);
}
extern "C" __global__ void mask_maxima(Parameters p,float*maxeta){int k=blockIdx.x*blockDim.x+threadIdx.x;if(k<p.nx*p.ny&&!isfinite(maxeta[k]))maxeta[k]=NAN;}
