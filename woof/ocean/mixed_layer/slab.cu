// The slab mixed layer of kernels/oml.cu (WRF v4.6.1 phys/module_sf_oml.F, OML1D, public domain) for fast numerics.
#define GPUWM_OWN_WIDTHS 1
// Same equations. The layer's temperature and depth are held to more digits than one binary32 word: TLO and HLO carry
// what TML and HML round away, and the column is evaluated in binary64 (some sixty operations per ocean column and
// surface step). One word cannot hold the layer's change: at 300 K it moves in steps of 3.05e-5 K, and 150 W m-2 out of
// a 50 m layer cool it by 1.3e-5 K in an 18 s step. With one word, as in WRF, a layer losing 150 W m-2 for two days
// cooled by 0.023 K instead of 0.122 K, and one gaining 150 W m-2 warmed by 0.287 K.
extern "C" __global__ void slab_step(
    float *tmlp, const float *t0mlp, float *hp, const float *h0p,
    float *humlp, float *hvmlp, const float *tmomlp, float *tskp,
    const float *hfx, const float *lh, const float *gsw, const float *glw,
    const float *uair, const float *vair, const float *ust, const float *f,
    const float *emiss, const float *xland,
    const float *ice_heat, const float *ice_mask, float *tlo, float *hlo, int coupled_ice,
    float dt, float gam, float relaxation, float rhowater, float cwater,
    float stbolt, float gravity, int n) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=n || !(xland[i]>1.5f || (coupled_ice && ice_mask[i]>0.f))) return;
    bool ice=coupled_ice && ice_mask[i]>0.f;
    double told=(double)tmlp[i]+tlo[i], hold=(double)hp[i]+hlo[i], t0=t0mlp[i], h0=h0p[i];
    double alp=fmax((told-273.15)*1.e-5,1.e-6), bv2=alp*gravity*gam;
    double thp=t0-gam*(hold-h0), a1=(told-thp)*hold-0.5*gam*hold*hold;
    double q=(-(double)hfx[i]-lh[i]+gsw[i]+(double)glw[i]*emiss[i]
              -(double)stbolt*emiss[i]*told*told*told*told)/((double)rhowater*cwater);
    if(ice) q=ice_heat[i]/((double)rhowater*cwater);
    double wspd=fmax(sqrt((double)uair[i]*uair[i]+(double)vair[i]*vair[i]),1.e-10);
    double ust2=0.5*ust[i], stress=ust2*ust2/(rhowater*wspd);
    double hu=humlp[i], hv=hvmlp[i];
    hu+=dt*(f[i]*hv+stress*uair[i]);
    hv+=dt*(-f[i]*hu+stress*vair[i]);
    double a2=a1+q*dt, b2=hu*hu+hv*hv;
    double square=-a2/gam+sqrt(a2*a2/((double)gam*gam)+2.*b2/bv2);
    double h=fmax(sqrt(fmax(square,0.)),hold), t=t0;
    if(told>=tmomlp[i] && h!=0.) t=fmax(t0-gam*(h-h0)+0.5*gam*h+a2/h,(double)tmomlp[i]);
    if(ice && h>0.) {
        // Entrained sea water is never colder than freezing: see oml_step.
        double deep=fmax((double)271.35f,t0-gam*(h-h0));
        t=(told*hold+deep*(h-hold)+q*dt)/h;
    }
    if(relaxation>0.f) {
        t-=(t-t0)*dt/relaxation; h-=(h-h0)*dt/relaxation;
        hu-=hu*dt/relaxation; hv-=hv*dt/relaxation;
    }
    tmlp[i]=(float)t; tlo[i]=(float)(t-tmlp[i]);
    hp[i]=(float)h; hlo[i]=(float)(h-hp[i]);
    humlp[i]=(float)hu; hvmlp[i]=(float)hv; tskp[i]=tmlp[i];
}
