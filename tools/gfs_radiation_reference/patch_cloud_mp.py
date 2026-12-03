p="patched/GFS_rrtmgp_cloud_mp.F90"
s=open(p).read()
a="""    if (imp_physics == imp_physics_thompson) then

       ! MYNN-EDMF PBL clouds?"""
b="""    ! gfs_v17 (woof's reference): stock ccpp-physics 8b1a008 has no branch for TEMPO
    ! (imp_physics 88), so stock RRTMGP+TEMPO sees no clouds. TEMPO is routed through the
    ! Thompson branch, with the TEMPO effective radii (effrin_*) in place of cmp_reff_Thompson.
    if (imp_physics == imp_physics_thompson .or. imp_physics == 88) then

       ! MYNN-EDMF PBL clouds?"""
assert s.count(a)==1; s=s.replace(a,b)
a="""       call cmp_reff_Thompson(nLev, nCol, i_cldliq, i_cldice, i_cldsnow, i_cldice_nc,   &
            i_cldliq_nc, i_twa, q_lay, p_lay, t_lay, tracer, con_eps, con_rd, ltaerosol,&
            mraerosol, lsmask,  effrin_cldliq, effrin_cldice, effrin_cldsnow)"""
b="""       if (imp_physics == imp_physics_thompson) then
       call cmp_reff_Thompson(nLev, nCol, i_cldliq, i_cldice, i_cldsnow, i_cldice_nc,   &
            i_cldliq_nc, i_twa, q_lay, p_lay, t_lay, tracer, con_eps, con_rd, ltaerosol,&
            mraerosol, lsmask,  effrin_cldliq, effrin_cldice, effrin_cldsnow)
       endif"""
assert s.count(a)==1; s=s.replace(a,b)
open(p,"w").write(s)
