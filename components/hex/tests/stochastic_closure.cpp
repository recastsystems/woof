// The random factor on a closed mesh: what the actual CUDA kernels add to all the water and heat. Never a runtime path.
#include <math.h>
#include <algorithm>
#include <iomanip>
#include <iostream>
#include <vector>

#define __device__
#define __global__
#define __forceinline__ inline
struct uint4 { unsigned int x, y, z, w; };
inline uint4 make_uint4(unsigned int x, unsigned int y, unsigned int z, unsigned int w) { return {x, y, z, w}; }
struct { unsigned int x; } blockDim, blockIdx, threadIdx;
inline unsigned int atomicAdd(unsigned int *a, unsigned int v) { unsigned int o=*a; *a+=v; return o; }
#include "../../../woof/hex/stochastic.cu"

template<class F> void launch(int count, F kernel) {
    blockDim.x=128;
    for (unsigned int i=0; i<unsigned((count+127)/128*128); ++i) { blockIdx.x=0; threadIdx.x=i; kernel(); }
}

int main() {
    // 300 columns of 20 levels; heat and water rates of both signs, moist air below. The pattern leans to one side, as
    // one draw does over a globe; padded rows hold words that must not be read.
    const int cells=300, levels=20, wide=cells+3, n=wide*levels;
    unsigned seed=7;
    auto u=[&] { seed=seed*1664525u+1013904223u; return (seed>>8)/16777216.0; };
    std::vector<float> theta(n,1e9f), qv(n,1e9f), rho(n,1e9f), rtheta(n,1e9f), q(n,1e9f);
    std::vector<float> taper(cells*levels), zz(cells*levels), pattern(cells), mass(levels), area(cells), none(cells*levels);
    for (int c=0; c<cells; ++c) { pattern[c]=1.6f*(u()-.5)+.3f; area[c]=(.5+u())/cells; }
    for (int k=0; k<levels; ++k) {
        mass[k]=100+90*k;
        for (int c=0; c<cells; ++c) {
            const int i=k*wide+c, j=k*cells+c;
            taper[j]=k==0 ? 0 : k==1 ? .5f : 1; zz[j]=1-.004f*k;
            rho[i]=1.15*exp(-k/9.); q[i]=.014*exp(-k/4.)*(.7+.3*u());
            rtheta[i]=rho[i]*(299+2.2*k)*(1+461.6/287*q[i]);
            theta[i]=rho[i]*2e-4*(u()-.35); qv[i]=rho[i]*2e-7*exp(-k/5.)*(u()-.35);
        }
    }
    double left[2][2], size[2], most=0, open_gap=0;
    std::vector<float> sums(4*cells);
    launch(cells,[&] {
        sppt_columns(theta.data(),qv.data(),rho.data(),taper.data(),pattern.data(),wide,1,wide,1,wide,1,cells,levels,1,1.f,1,
                     rtheta.data(),q.data(),zz.data(),wide,1,wide,1,60.f,mass.data(),sums.data());
    });
    double total[4]={};
    for (int j=0; j<4; ++j) for (int c=0; c<cells; ++c) total[j]+=double(sums[j*cells+c])*area[c];
    const float closure[2]={float(total[0]/total[1]),float(total[2]/total[3])};
    for (int closed=0; closed<2; ++closed) {
        auto t=theta, w=qv;
        launch(cells*levels,[&] {
            force_cells(t.data(),w.data(),rho.data(),taper.data(),pattern.data(),none.data(),none.data(),
                        wide,1,wide,1,wide,1,cells,levels,1,0,1,1,1.f,0,1,rtheta.data(),q.data(),zz.data(),
                        wide,1,wide,1,60.f,nullptr,taper.data(),closed,closure);
        });
        double sum[2]={}, abs_sum[2]={};
        for (int k=0; k<levels; ++k) for (int c=0; c<cells; ++c) {
            const int i=k*wide+c;
            const double x=double(area[c])*mass[k], ratio=461.6/287, moist=1+ratio*q[i], dry=rtheta[i]/double(rho[i])/moist;
            const double dq=double(w[i])-qv[i], dt=double(t[i])-theta[i];
            const double exner=pow(zz[k*cells+c]*287.*rtheta[i]/1e5,287./717.5);
            const double heat=exner*(dt-ratio*dry*dq)/moist;
            sum[0]+=x*dq; abs_sum[0]+=x*fabs(dq); sum[1]+=x*heat; abs_sum[1]+=x*fabs(heat);
            if (!closed) {          // the open form is the plain factor, on the theta_m rate and on the water alike
                const float r=qv[i]!=0 ? float(dq/qv[i]) : 0;
                open_gap=std::max(open_gap,fabs(dt-r*double(theta[i]))/fabs(theta[i]));
            }
            if (closed) most=std::max(most,fabs(dq/qv[i]));
        }
        for (int j=0; j<2; ++j) { left[closed][j]=sum[j]/abs_sum[j]; if (!closed) size[j]=abs_sum[j]; }
        for (int i=0; i<n; ++i) if (i%wide>=cells && (t[i]!=1e9f || w[i]!=1e9f)) return 2;
    }
    std::cout << std::setprecision(9) << "{\"open\":[" << left[0][0] << "," << left[0][1] << "],\"closed\":["
        << left[1][0] << "," << left[1][1] << "],\"closure\":[" << closure[0] << "," << closure[1]
        << "],\"largest_factor\":" << most << ",\"open_gap\":" << open_gap << ",\"size\":[" << size[0] << "," << size[1] << "]}\n";
}
