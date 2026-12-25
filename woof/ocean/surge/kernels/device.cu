// SPDX-License-Identifier: Apache-2.0
// Incremental device ABI. Reuse the standalone solver's hydrostatic MUSCL
// reconstruction, HLL fluxes and shared-face positive draining limiter.
#include "surge.cu"

struct DeviceParameters {
    int nx,ny,boundary_mask;
    double dx,dy;
    float dry,manning,initial_level,boundary_level,reference_pressure,cfl;
};
struct DevicePlanes {
    const float *bed,*wet,*lat,*ca,*sa,*pressure,*tx,*ty,*hs,*tp,*direction;
    State *u,*first,*second;
    Flux *xf,*yf;
    Clock*clock;
    float *theta,*stress,*eta,*inundation;
    int*bad;
    float *sx,*sy;
};
extern "C" __global__ void device_init(DeviceParameters p,DevicePlanes a){
    int k=blockIdx.x*blockDim.x+threadIdx.x;if(k>=p.nx*p.ny)return;
    double h=a.wet[k]>.5f?fmax(double(p.initial_level)-a.bed[k],0.):0.;
    a.u[k]={h,0,0};a.eta[k]=float(h+a.bed[k]);a.inundation[k]=a.wet[k]>.5f?0.f:float(h);
}
// True width of every cell on the ground, from its neighbours' coordinates. A geographic grid's cells narrow toward the
// pole and a projected grid's by its map factor; one spacing for all of them puts that ratio into every slope.
__device__ double ground(const float*lat,const float*lon,int a,int b){
    double y=.5*RAD*(double(lat[b])-lat[a]),x=.5*RAD*remainder(double(lon[b])-lon[a],360.);
    double s=sin(y)*sin(y)+cos(lat[a]*RAD)*cos(lat[b]*RAD)*sin(x)*sin(x);return 2*EARTH*asin(sqrt(fmin(1.,s)));
}
extern "C" __global__ void device_metric(DeviceParameters p,DevicePlanes a,const float*lon){
    int k=blockIdx.x*blockDim.x+threadIdx.x;if(k>=p.nx*p.ny)return;int i=k%p.nx,j=k/p.nx;
    int w=i>0?1:0,e=i+1<p.nx?1:0,s=j>0?1:0,n=j+1<p.ny?1:0;
    double x=ground(a.lat,lon,k-w,k+e)/(w+e),y=ground(a.lat,lon,k-s*p.nx,k+n*p.nx)/(s+n);
    a.sx[k]=float(x>0?x:p.dx);a.sy[k]=float(y>0?y:p.dy);  // planes without coordinates keep the grid's spacing
}
extern "C" __global__ void device_clock(Clock*c,float dt){c->dt=dt;}
// Radiation stress divided by water density, in grid coordinates. Linear
// finite-depth dispersion and group/phase-speed ratio retain shallow-water
// setup; Hs is depth limited by the 0.78 breaking index.
extern "C" __global__ void device_stress(DeviceParameters p,DevicePlanes a,const State*u){
    int k=blockIdx.x*blockDim.x+threadIdx.x,n=p.nx*p.ny;if(k>=n)return;
    float h=float(u[k].h),height=a.hs[k],period=a.tp[k];
    float xx=0,xy=0,yy=0;
    if(!isfinite(height)||!isfinite(period)||!isfinite(a.direction[k])||height<0||period<0){atomicAdd(a.bad+3,1);}
    else if(h>p.dry&&height>0&&period>0){
        height=fminf(height,.78f*h);float om=6.28318530718f/period;
        float w=fmaxf(om*om/G,om/sqrtf(G*h));
        for(int j=0;j<8;++j){float th=tanhf(w*h);w=fmaxf(1e-10f,w-(G*w*th-om*om)/(G*(th+w*h*(1-th*th))));}
        float kh=w*h,ratio=kh>20?.5f:.5f*(1+2*kh/fmaxf(sinhf(2*kh),1e-20f));
        float east=sinf(a.direction[k]*RAD),north=cosf(a.direction[k]*RAD);
        float x=a.ca[k]*east+a.sa[k]*north,y=-a.sa[k]*east+a.ca[k]*north;
        float energy=G*height*height/16;
        xx=energy*(ratio*(1+x*x)-.5f);xy=energy*ratio*x*y;yy=energy*(ratio*(1+y*y)-.5f);
    }
    a.stress[k]=xx;a.stress[n+k]=xy;a.stress[2*n+k]=yy;
}
__device__ Flux boundary_flux(State l,State r,float bed,int normal,float dry){
    double hl=fmax(l.h-bed,0.),hr=fmax(r.h-bed,0.);
    float unL=normal==0?l.x:l.y,unR=normal==0?r.x:r.y;
    if(hl<=dry)l.x=l.y=unL=0;if(hr<=dry)r.x=r.y=unR=0;
    Riemann a={hl,hl*l.x,hl*l.y},b={hr,hr*r.x,hr*r.y};
    Riemann fa={hl*unL,hl*unL*l.x+(normal==0?.5*G*hl*hl:0),hl*unL*l.y+(normal==1?.5*G*hl*hl:0)};
    Riemann fb={hr*unR,hr*unR*r.x+(normal==0?.5*G*hr*hr:0),hr*unR*r.y+(normal==1?.5*G*hr*hr:0)};
    float sl=fminf(unL-sqrtf(G*hl),unR-sqrtf(G*hr)),sr=fmaxf(unL+sqrtf(G*hl),unR+sqrtf(G*hr));
    Riemann f={0,0,0};if(sl>=0)f=fa;else if(sr<=0)f=fb;else{double inv=1./(double(sr)-sl);
        f={(sr*fa.h-sl*fb.h+sl*sr*(b.h-a.h))*inv,(sr*fa.x-sl*fb.x+sl*sr*(b.x-a.x))*inv,(sr*fa.y-sl*fb.y+sl*sr*(b.y-a.y))*inv};}
    return {f.h,f.x,f.y,0,0};
}
extern "C" __global__ void device_boundary(DeviceParameters p,DevicePlanes a,const State*u){
    int id=blockIdx.x*blockDim.x+threadIdx.x;if(id>=2*(p.nx+p.ny))return;
    bool normal=id>=2*p.ny;int q=normal?id-2*p.ny:id;
    int len=normal?p.nx:p.ny;bool left=q<len;int index=q%len;
    int k=normal?(left?0:p.ny-1)*p.nx+index:index*p.nx+(left?0:p.nx-1);
    int bit=normal?(left?4:8):(left?1:2);
    if(!(p.boundary_mask&bit)||a.wet[k]<=.5f||u[k].h<=p.dry)return;
    State inner=primitive(u[k],a.bed[k],p.dry),ghost=inner;
    float ext=p.boundary_level+(p.reference_pressure-a.pressure[k])/(RHO*G);
    // The sea outside stands at the external level and carries no current of its own. The Riemann flux between it and
    // the cell then lets an outgoing wave (hu = c*(eta-ext)) leave whole. A ghost that also moves at the radiation
    // speed counts that outflow twice, and a third of every wave comes back into the domain with its sign turned.
    ghost.h=ext;if(normal)ghost.y=0;else ghost.x=0;
    Flux f=boundary_flux(left?ghost:inner,left?inner:ghost,a.bed[k],normal,p.dry);
    if(normal)a.yf[(left?0:p.ny)*p.nx+index]=f;else a.xf[index*(p.nx+1)+(left?0:p.nx)]=f;
}
// Lengths of a cell's four faces and its area. A face has one length for the two cells that share it.
struct Cell { double w,e,s,n,area; };
__device__ Cell cell(DeviceParameters p,DevicePlanes a,int k){
    int i=k%p.nx,j=k/p.nx;double x=a.sx[k],y=a.sy[k];
    return {i>0?.5*(y+a.sy[k-1]):y,i+1<p.nx?.5*(y+a.sy[k+1]):y,
            j>0?.5*(x+a.sx[k-p.nx]):x,j+1<p.ny?.5*(x+a.sx[k+p.nx]):x,x*y};
}
extern "C" __global__ void device_draining(DeviceParameters p,DevicePlanes a,const State*u){
    int k=blockIdx.x*blockDim.x+threadIdx.x;if(k>=p.nx*p.ny)return;int i=k%p.nx,j=k/p.nx;
    Cell c=cell(p,a,k);
    double leaving=(c.e*fmax(0.,a.xf[j*(p.nx+1)+i+1].h)+c.w*fmax(0.,-a.xf[j*(p.nx+1)+i].h)
                   +c.n*fmax(0.,a.yf[(j+1)*p.nx+i].h)+c.s*fmax(0.,-a.yf[j*p.nx+i].h))/c.area;
    a.theta[k]=leaving>0?float(fmin(1.,fmax(u[k].h,0.)/(a.clock->dt*leaving)*(1-2e-7))):1.f;
}
__device__ float derivative(const float*f,int k,int stride,int index,int length,double spacing){
    int lo=index>0?k-stride:k,hi=index+1<length?k+stride:k;
    return float((f[hi]-f[lo])/((index>0&&index+1<length?2:1)*spacing));
}
extern "C" __global__ void device_advance(DeviceParameters p,DevicePlanes a,const State*u,State*out,int stage){
    int k=blockIdx.x*blockDim.x+threadIdx.x,n=p.nx*p.ny;if(k>=n)return;int i=k%p.nx,j=k/p.nx;
    State v=u[k];float dt=a.clock->dt;
    Flux w=a.xf[j*(p.nx+1)+i],e=a.xf[j*(p.nx+1)+i+1],b=a.yf[j*p.nx+i],t=a.yf[(j+1)*p.nx+i];
    Cell c=cell(p,a,k);double dx=a.sx[k],dy=a.sy[k],still=.5*G*v.h*v.h;
    double dh=-(c.e*e.h-c.w*w.h+c.n*t.h-c.s*b.h)/c.area;
    // The pressure on faces of unequal length is balanced by the pressure on the sides between them (still).
    double qx=-(c.e*(e.x+e.pl)-c.w*(w.x+w.pr)+c.n*t.x-c.s*b.x-still*(c.e-c.w))/c.area;
    double qy=-(c.e*e.y-c.w*w.y+c.n*(t.y+t.pl)-c.s*(b.y+b.pr)-still*(c.n-c.s))/c.area;
    if(v.h>p.dry){
        float px=derivative(a.pressure,k,1,i,p.nx,dx),py=derivative(a.pressure,k,p.nx,j,p.ny,dy);
        float tx=a.ca[k]*a.tx[k]+a.sa[k]*a.ty[k],ty=-a.sa[k]*a.tx[k]+a.ca[k]*a.ty[k];
        if(!isfinite(tx)||!isfinite(ty)||!isfinite(px)||!isfinite(py)){atomicAdd(a.bad+3,1);tx=ty=px=py=0;}
        // Coriolis and the turning of the grid lines themselves.
        float f=1.458423e-4f*sinf(a.lat[k]*RAD)+float((v.y*(c.e-c.w)-v.x*(c.n-c.s))/(v.h*c.area));
        qx+=tx/RHO-v.h/RHO*px+f*v.y-derivative(a.stress,k,1,i,p.nx,dx)-derivative(a.stress+n,k,p.nx,j,p.ny,dy);
        qy+=ty/RHO-v.h/RHO*py-f*v.x-derivative(a.stress+n,k,1,i,p.nx,dx)-derivative(a.stress+2*n,k,p.nx,j,p.ny,dy);
        double gravity=sqrt(G*v.h),rate=(fabs(v.x)/v.h+gravity)/dx+(fabs(v.y)/v.h+gravity)/dy;
        if(dt*rate>p.cfl*(1+1e-5))atomicAdd(a.bad+2,1);
    }
    v={v.h+dt*dh,float(v.x+dt*qx),float(v.y+dt*qy)};
    if(stage){State old=a.u[k];v={(old.h+v.h)*.5,(old.x+v.x)*.5f,(old.y+v.y)*.5f};}
    if(!isfinite(v.h)||!isfinite(v.x)||!isfinite(v.y)){atomicAdd(a.bad,1);v={0,0,0};}
    if(v.h<0){if(v.h < -1e-6)atomicAdd(a.bad+1,1);v.h=0;}
    if(v.h<=p.dry)v.x=v.y=0;
    if(stage&&v.h>p.dry){float damping=1+dt*G*p.manning*p.manning*hypotf(v.x,v.y)/powf(v.h,7.f/3.f);v.x/=damping;v.y/=damping;}
    out[k]=v;
    if(stage){a.eta[k]=float(v.h+a.bed[k]);a.inundation[k]=a.wet[k]>.5f?0.f:float(v.h);}
}
