// Added to the observation nudging kernels when the run carries moist theta (use_theta_m = 1).
// WRF hands fddaobs_driver the dry th_phy_m_t0 and converts the summed tendency afterwards
// (module_first_rk_step_part2.F: fddaobs_driver, then conv_t_tendf_to_moist).
extern "C" __global__ void fddaobs_dry_theta(
 float*tb,const float*qv,float*tr,int nx,int ny,int nk,int stepbl,const Frame*frame){
 int a=int(blockIdx.x*blockDim.x+threadIdx.x),nxy=(nx+1)*(ny+1);if(a>=nxy*nk)return;
 float factor=1.f+(461.6f/287.f)*qv[a];
 tb[a]=(tb[a]+300.f)/factor-300.f;
 int i=a%(nx+1),k=(a/(nx+1))%nk,j=a/((nx+1)*nk);
 // The surface temperature ratio is formed on these steps only (fddaobs_pack).
 if(k==0&&(frame->ktau==0||(frame->ktau+1)%stepbl==0))tr[i+(nx+1)*j]/=factor;
}
extern "C" __global__ void fddaobs_moist_tendency(
 float*at,const float*aq,const float*tb,const float*qv,int count){
 int a=int(blockIdx.x*blockDim.x+threadIdx.x);if(a>=count)return;
 float ratio=461.6f/287.f;
 at[a]=(1.f+ratio*qv[a])*at[a]+ratio*(tb[a]+300.f)*aq[a];
}
