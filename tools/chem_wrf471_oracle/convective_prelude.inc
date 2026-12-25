! chem_opt=300 GOCART_SIMPLE Registry order, registry.chem:4022, from index 2
! (param_first_scalar). A species the package does not carry is 1, as the
! Registry leaves it. so2 is 1 too: the routine partitions it with `dens`,
! which only the aqueous-chemistry mechanisms assign (:1701, :1818), so its
! own answer is whatever the stack held.
use convective_gd
use module_state_description, only: mozart_mosaic_4bin_kpp, mozart_mosaic_4bin_aq_kpp, &
  mozcart_kpp, t1_mozcart_kpp
implicit none
integer, parameter :: p_qv=1, p_so2=1, p_sulf=3, p_dms=4, p_bc1=7, p_bc2=8, p_oc1=9, p_oc2=10
integer, parameter :: p_seas_1=16, p_seas_2=17, p_seas_3=18, p_seas_4=19
integer, parameter :: p_acetp=1, p_ald=1, p_alkooh=1, p_asoa1_a01=1, p_asoa1_a02=1, p_asoa1_a03=1, p_asoa1_a04=1, p_asoa2_a01=1
integer, parameter :: p_asoa2_a02=1, p_asoa2_a03=1, p_asoa2_a04=1, p_asoa3_a01=1, p_asoa3_a02=1, p_asoa3_a03=1, p_asoa3_a04=1, p_asoa4_a01=1
integer, parameter :: p_asoa4_a02=1, p_asoa4_a03=1, p_asoa4_a04=1, p_asoax_a01=1, p_asoax_a02=1, p_asoax_a03=1, p_asoax_a04=1, p_bc_a01=1
integer, parameter :: p_bc_a02=1, p_bc_a03=1, p_bc_a04=1, p_biog1_c_a01=1, p_biog1_c_a02=1, p_biog1_c_a03=1, p_biog1_c_a04=1, p_biog1_o_a01=1
integer, parameter :: p_biog1_o_a02=1, p_biog1_o_a03=1, p_biog1_o_a04=1, p_bsoa1_a01=1, p_bsoa1_a02=1, p_bsoa1_a03=1, p_bsoa1_a04=1, p_bsoa2_a01=1
integer, parameter :: p_bsoa2_a02=1, p_bsoa2_a03=1, p_bsoa2_a04=1, p_bsoa3_a01=1, p_bsoa3_a02=1, p_bsoa3_a03=1, p_bsoa3_a04=1, p_bsoa4_a01=1
integer, parameter :: p_bsoa4_a02=1, p_bsoa4_a03=1, p_bsoa4_a04=1, p_bsoax_a01=1, p_bsoax_a02=1, p_bsoax_a03=1, p_bsoax_a04=1, p_c2h5oh=1
integer, parameter :: p_c3h6ooh=1, p_ca_a01=1, p_ca_a02=1, p_ca_a03=1, p_ca_a04=1, p_ch3cooh=1, p_ch3oh=1, p_ch3ooh=1
integer, parameter :: p_cl_a01=1, p_cl_a02=1, p_cl_a03=1, p_cl_a04=1, p_co=1, p_co3_a01=1, p_co3_a02=1, p_co3_a03=1
integer, parameter :: p_co3_a04=1, p_cvasoa1=1, p_cvasoa2=1, p_cvasoa3=1, p_cvasoa4=1, p_cvasoax=1, p_cvbsoa1=1, p_cvbsoa2=1
integer, parameter :: p_cvbsoa3=1, p_cvbsoa4=1, p_cvbsoax=1, p_etooh=1, p_facd=1, p_glyald=1, p_glysoa_nh4_a01=1, p_glysoa_nh4_a02=1
integer, parameter :: p_glysoa_nh4_a03=1, p_glysoa_nh4_a04=1, p_glysoa_oh_a01=1, p_glysoa_oh_a02=1, p_glysoa_oh_a03=1, p_glysoa_oh_a04=1, p_glysoa_r1_a01=1, p_glysoa_r1_a02=1
integer, parameter :: p_glysoa_r1_a03=1, p_glysoa_r1_a04=1, p_glysoa_r2_a01=1, p_glysoa_r2_a02=1, p_glysoa_r2_a03=1, p_glysoa_r2_a04=1, p_glysoa_sfc_a01=1, p_glysoa_sfc_a02=1
integer, parameter :: p_glysoa_sfc_a03=1, p_glysoa_sfc_a04=1, p_h2o2=1, p_hcho=1, p_hcooh=1, p_hno3=1, p_hno4=1, p_hydrald=1
integer, parameter :: p_isooh=1, p_isopn=1, p_macr=1, p_mekooh=1, p_mepx=1, p_mgly=1, p_mvk=1, p_mvkooh=1
integer, parameter :: p_n2o5=1, p_na_a01=1, p_na_a02=1, p_na_a03=1, p_na_a04=1, p_nh3=1, p_nh4_a01=1, p_nh4_a02=1
integer, parameter :: p_nh4_a03=1, p_nh4_a04=1, p_nh4aj=1, p_no3_a01=1, p_no3_a02=1, p_no3_a03=1, p_no3_a04=1, p_no3aj=1
integer, parameter :: p_o3=1, p_oc_a01=1, p_oc_a02=1, p_oc_a03=1, p_oc_a04=1, p_oin_a01=1, p_oin_a02=1, p_oin_a03=1
integer, parameter :: p_oin_a04=1, p_onit=1, p_onitr=1, p_op1=1, p_ora1=1, p_paa=1, p_pacd=1, p_prooh=1
integer, parameter :: p_smpa_a01=1, p_smpa_a02=1, p_smpa_a03=1, p_smpa_a04=1, p_smpbb_a01=1, p_smpbb_a02=1, p_smpbb_a03=1, p_smpbb_a04=1
integer, parameter :: p_so4_a01=1, p_so4_a02=1, p_so4_a03=1, p_so4_a04=1, p_so4aj=1, p_terpooh=1, p_tolooh=1, p_xooh=1
real, parameter :: qcldwtr_cutoff=1.0e-6, mwdry=28.966, mwso4=96.00, mwno3=62.0
real, parameter :: mwnh4=18.0985, mwoa=250.0
integer, allocatable :: HLC_ndx(:)
