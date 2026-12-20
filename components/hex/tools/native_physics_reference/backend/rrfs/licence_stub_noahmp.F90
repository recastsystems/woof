! SPDX-License-Identifier: Apache-2.0
! Copyright 2026 gpuwm-hex contributors.
!
! Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in
! compliance with the License.  You may obtain a copy of the License at
! http://www.apache.org/licenses/LICENSE-2.0
! Unless required by applicable law or agreed to in writing, software distributed under the License is
! distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
!
! Written clean-room from MPAS-Model BSD driver files; contains no Noah-MP code.
!
! Licence stub for the Noah-MP land surface model in the RRFS MPAS-Model fork (1d6e370e).
! It lets the MPAS BSD driver files (mpas_atmphys_vars.F, mpas_atmphys_driver_lsm_noahmp.F,
! mpas_atmphys_lsm_noahmpinit.F, mpas_atmphys_lsm_noahmpfinalize.F) compile and link with Noah-MP absent.
! Each module, routine and type component below is one those files name; the type, kind and rank of each
! component is that of the MPAS-side expression it is assigned to or from.  Every routine stops the run:
! MPAS calls them only when config_lsm_scheme = 'sf_noahmp'.


!=================================================================================================================
 module noahmp_licence_stub
!=================================================================================================================
 use mpas_derived_types,only: MPAS_LOG_ERR, MPAS_LOG_CRIT
 use mpas_log,only: mpas_log_write
 use iso_fortran_env,only: error_unit
 implicit none
 private
 public:: noahmp_licence_stub_stop

 contains

 subroutine noahmp_licence_stub_stop(routine)
 character(len=*),intent(in):: routine
 write(error_unit,'(a)') 'Noah-MP is not included in this build (licence stub); see licences'
 write(error_unit,'(a)') '(called: '//trim(routine)//')'
 flush(error_unit)
 call mpas_log_write('Noah-MP is not included in this build (licence stub); see licences',messageType=MPAS_LOG_ERR)
 call mpas_log_write('(called: '//trim(routine)//')',messageType=MPAS_LOG_ERR)
 call mpas_log_write('Noah-MP is not included in this build (licence stub); see licences',messageType=MPAS_LOG_CRIT)
 error stop 'Noah-MP is not included in this build (licence stub); see licences'
 end subroutine noahmp_licence_stub_stop

 end module noahmp_licence_stub


!=================================================================================================================
 module NoahmpIOVarType
!=================================================================================================================
 use mpas_kind_types,only: RKIND, StrKIND
 implicit none
 private
 public:: NoahmpIO_type

 type:: NoahmpIO_type
    integer:: day
    integer:: iopt_alb
    integer:: iopt_btr
    integer:: iopt_crop
    integer:: iopt_crs
    integer:: iopt_dveg
    integer:: iopt_frz
    integer:: iopt_gla
    integer:: iopt_inf
    integer:: iopt_infdv
    integer:: iopt_irr
    integer:: iopt_irrm
    integer:: iopt_pedo
    integer:: iopt_rad
    integer:: iopt_rsf
    integer:: iopt_runsrf
    integer:: iopt_runsub
    integer:: iopt_sfc
    integer:: iopt_snf
    integer:: iopt_soil
    integer:: iopt_stc
    integer:: iopt_tbot
    integer:: iopt_tdrn
    integer:: iopt_tksno
    integer:: isice_table
    integer:: ite
    integer:: itimestep
    integer:: its
    integer:: kte
    integer:: kts
    integer:: month
    integer:: nsnow
    integer:: nsoil
    integer:: sf_urban_physics
    integer:: soiltstep
    integer:: yr
    logical:: fndsnowh
    logical:: restart_flag
    real(kind=RKIND):: dtbl
    real(kind=RKIND):: julian
    real(kind=RKIND):: xice_threshold
    character(len=StrKIND):: llanduse
    integer,allocatable,dimension(:):: irnumfi
    integer,allocatable,dimension(:):: irnummi
    integer,allocatable,dimension(:):: irnumsi
    integer,allocatable,dimension(:):: isltyp
    integer,allocatable,dimension(:):: isnowxy
    integer,allocatable,dimension(:):: ivgtyp
    real(kind=RKIND),allocatable,dimension(:):: acc_dwaterxy
    real(kind=RKIND),allocatable,dimension(:):: acc_ecanxy
    real(kind=RKIND),allocatable,dimension(:):: acc_edirxy
    real(kind=RKIND),allocatable,dimension(:):: acc_etranxy
    real(kind=RKIND),allocatable,dimension(:):: acc_prcpxy
    real(kind=RKIND),allocatable,dimension(:):: acc_qinsurxy
    real(kind=RKIND),allocatable,dimension(:):: acc_qsevaxy
    real(kind=RKIND),allocatable,dimension(:):: acc_ssoilxy
    real(kind=RKIND),allocatable,dimension(:):: acsnom
    real(kind=RKIND),allocatable,dimension(:):: acsnow
    real(kind=RKIND),allocatable,dimension(:):: albedo
    real(kind=RKIND),allocatable,dimension(:):: alboldxy
    real(kind=RKIND),allocatable,dimension(:):: aparxy
    real(kind=RKIND),allocatable,dimension(:):: areaxy
    real(kind=RKIND),allocatable,dimension(:):: bexp_table
    real(kind=RKIND),allocatable,dimension(:):: bgapxy
    real(kind=RKIND),allocatable,dimension(:):: canhsxy
    real(kind=RKIND),allocatable,dimension(:):: canicexy
    real(kind=RKIND),allocatable,dimension(:):: canliqxy
    real(kind=RKIND),allocatable,dimension(:):: canwat
    real(kind=RKIND),allocatable,dimension(:):: chb2xy
    real(kind=RKIND),allocatable,dimension(:):: chbxy
    real(kind=RKIND),allocatable,dimension(:):: chleafxy
    real(kind=RKIND),allocatable,dimension(:):: chucxy
    real(kind=RKIND),allocatable,dimension(:):: chv2xy
    real(kind=RKIND),allocatable,dimension(:):: chvxy
    real(kind=RKIND),allocatable,dimension(:):: chxy
    real(kind=RKIND),allocatable,dimension(:):: cmxy
    real(kind=RKIND),allocatable,dimension(:):: coszen
    real(kind=RKIND),allocatable,dimension(:):: deeprechxy
    real(kind=RKIND),allocatable,dimension(:):: dzs
    real(kind=RKIND),allocatable,dimension(:):: eahxy
    real(kind=RKIND),allocatable,dimension(:):: ecanxy
    real(kind=RKIND),allocatable,dimension(:):: edirxy
    real(kind=RKIND),allocatable,dimension(:):: eflxbxy
    real(kind=RKIND),allocatable,dimension(:):: emiss
    real(kind=RKIND),allocatable,dimension(:):: etranxy
    real(kind=RKIND),allocatable,dimension(:):: evbxy
    real(kind=RKIND),allocatable,dimension(:):: evcxy
    real(kind=RKIND),allocatable,dimension(:):: evgxy
    real(kind=RKIND),allocatable,dimension(:):: fastcpxy
    real(kind=RKIND),allocatable,dimension(:):: firaxy
    real(kind=RKIND),allocatable,dimension(:):: forcplsm
    real(kind=RKIND),allocatable,dimension(:):: forcqlsm
    real(kind=RKIND),allocatable,dimension(:):: forctlsm
    real(kind=RKIND),allocatable,dimension(:):: forcwlsm
    real(kind=RKIND),allocatable,dimension(:):: forczlsm
    real(kind=RKIND),allocatable,dimension(:):: fpicexy
    real(kind=RKIND),allocatable,dimension(:):: fsaxy
    real(kind=RKIND),allocatable,dimension(:):: fvegxy
    real(kind=RKIND),allocatable,dimension(:):: fwetxy
    real(kind=RKIND),allocatable,dimension(:):: gddxy
    real(kind=RKIND),allocatable,dimension(:):: ghbxy
    real(kind=RKIND),allocatable,dimension(:):: ghvxy
    real(kind=RKIND),allocatable,dimension(:):: glw
    real(kind=RKIND),allocatable,dimension(:):: gppxy
    real(kind=RKIND),allocatable,dimension(:):: grainxy
    real(kind=RKIND),allocatable,dimension(:):: graupelncv
    real(kind=RKIND),allocatable,dimension(:):: grdflx
    real(kind=RKIND),allocatable,dimension(:):: gvfmax
    real(kind=RKIND),allocatable,dimension(:):: gvfmin
    real(kind=RKIND),allocatable,dimension(:):: hailncv
    real(kind=RKIND),allocatable,dimension(:):: hfx
    real(kind=RKIND),allocatable,dimension(:):: irbxy
    real(kind=RKIND),allocatable,dimension(:):: ircxy
    real(kind=RKIND),allocatable,dimension(:):: ireloss
    real(kind=RKIND),allocatable,dimension(:):: irfivol
    real(kind=RKIND),allocatable,dimension(:):: irgxy
    real(kind=RKIND),allocatable,dimension(:):: irmivol
    real(kind=RKIND),allocatable,dimension(:):: irrsplh
    real(kind=RKIND),allocatable,dimension(:):: irwatfi
    real(kind=RKIND),allocatable,dimension(:):: irwatmi
    real(kind=RKIND),allocatable,dimension(:):: irwatsi
    real(kind=RKIND),allocatable,dimension(:):: lai
    real(kind=RKIND),allocatable,dimension(:):: lfmassxy
    real(kind=RKIND),allocatable,dimension(:):: lh
    real(kind=RKIND),allocatable,dimension(:):: mp_graup
    real(kind=RKIND),allocatable,dimension(:):: mp_hail
    real(kind=RKIND),allocatable,dimension(:):: mp_rainc
    real(kind=RKIND),allocatable,dimension(:):: mp_rainnc
    real(kind=RKIND),allocatable,dimension(:):: mp_shcv
    real(kind=RKIND),allocatable,dimension(:):: mp_snow
    real(kind=RKIND),allocatable,dimension(:):: neexy
    real(kind=RKIND),allocatable,dimension(:):: nppxy
    real(kind=RKIND),allocatable,dimension(:):: pahbxy
    real(kind=RKIND),allocatable,dimension(:):: pahgxy
    real(kind=RKIND),allocatable,dimension(:):: pahvxy
    real(kind=RKIND),allocatable,dimension(:):: pahxy
    real(kind=RKIND),allocatable,dimension(:):: pondingxy
    real(kind=RKIND),allocatable,dimension(:):: psisat_table
    real(kind=RKIND),allocatable,dimension(:):: psnxy
    real(kind=RKIND),allocatable,dimension(:):: q2mbxy
    real(kind=RKIND),allocatable,dimension(:):: q2mvxy
    real(kind=RKIND),allocatable,dimension(:):: q2mxy
    real(kind=RKIND),allocatable,dimension(:):: qdewcxy
    real(kind=RKIND),allocatable,dimension(:):: qdriprxy
    real(kind=RKIND),allocatable,dimension(:):: qdripsxy
    real(kind=RKIND),allocatable,dimension(:):: qevacxy
    real(kind=RKIND),allocatable,dimension(:):: qfrocxy
    real(kind=RKIND),allocatable,dimension(:):: qfrzcxy
    real(kind=RKIND),allocatable,dimension(:):: qfx
    real(kind=RKIND),allocatable,dimension(:):: qintrxy
    real(kind=RKIND),allocatable,dimension(:):: qintsxy
    real(kind=RKIND),allocatable,dimension(:):: qmeltcxy
    real(kind=RKIND),allocatable,dimension(:):: qmeltxy
    real(kind=RKIND),allocatable,dimension(:):: qrainxy
    real(kind=RKIND),allocatable,dimension(:):: qsfc
    real(kind=RKIND),allocatable,dimension(:):: qsnbotxy
    real(kind=RKIND),allocatable,dimension(:):: qsnfroxy
    real(kind=RKIND),allocatable,dimension(:):: qsnowxy
    real(kind=RKIND),allocatable,dimension(:):: qsnsubxy
    real(kind=RKIND),allocatable,dimension(:):: qsubcxy
    real(kind=RKIND),allocatable,dimension(:):: qtdrain
    real(kind=RKIND),allocatable,dimension(:):: qthrorxy
    real(kind=RKIND),allocatable,dimension(:):: qthrosxy
    real(kind=RKIND),allocatable,dimension(:):: rainbl
    real(kind=RKIND),allocatable,dimension(:):: raincv
    real(kind=RKIND),allocatable,dimension(:):: rainlsm
    real(kind=RKIND),allocatable,dimension(:):: rainncv
    real(kind=RKIND),allocatable,dimension(:):: rainshv
    real(kind=RKIND),allocatable,dimension(:):: rechxy
    real(kind=RKIND),allocatable,dimension(:):: rs
    real(kind=RKIND),allocatable,dimension(:):: rsshaxy
    real(kind=RKIND),allocatable,dimension(:):: rssunxy
    real(kind=RKIND),allocatable,dimension(:):: rtmassxy
    real(kind=RKIND),allocatable,dimension(:):: runsbxy
    real(kind=RKIND),allocatable,dimension(:):: runsfxy
    real(kind=RKIND),allocatable,dimension(:):: sagxy
    real(kind=RKIND),allocatable,dimension(:):: savxy
    real(kind=RKIND),allocatable,dimension(:):: seaice
    real(kind=RKIND),allocatable,dimension(:):: sfcrunoff
    real(kind=RKIND),allocatable,dimension(:):: shbxy
    real(kind=RKIND),allocatable,dimension(:):: shcxy
    real(kind=RKIND),allocatable,dimension(:):: shgxy
    real(kind=RKIND),allocatable,dimension(:):: smcmax_table
    real(kind=RKIND),allocatable,dimension(:):: smstav
    real(kind=RKIND),allocatable,dimension(:):: smstot
    real(kind=RKIND),allocatable,dimension(:):: sneqvoxy
    real(kind=RKIND),allocatable,dimension(:):: snow
    real(kind=RKIND),allocatable,dimension(:):: snowbl
    real(kind=RKIND),allocatable,dimension(:):: snowc
    real(kind=RKIND),allocatable,dimension(:):: snowenergy
    real(kind=RKIND),allocatable,dimension(:):: snowh
    real(kind=RKIND),allocatable,dimension(:):: snowlsm
    real(kind=RKIND),allocatable,dimension(:):: snowncv
    real(kind=RKIND),allocatable,dimension(:):: soilcl1
    real(kind=RKIND),allocatable,dimension(:):: soilcl2
    real(kind=RKIND),allocatable,dimension(:):: soilcl3
    real(kind=RKIND),allocatable,dimension(:):: soilcl4
    real(kind=RKIND),allocatable,dimension(:):: soilenergy
    real(kind=RKIND),allocatable,dimension(:):: sr
    real(kind=RKIND),allocatable,dimension(:):: stblcpxy
    real(kind=RKIND),allocatable,dimension(:):: stmassxy
    real(kind=RKIND),allocatable,dimension(:):: swddif
    real(kind=RKIND),allocatable,dimension(:):: swddir
    real(kind=RKIND),allocatable,dimension(:):: swdown
    real(kind=RKIND),allocatable,dimension(:):: t2mbxy
    real(kind=RKIND),allocatable,dimension(:):: t2mvxy
    real(kind=RKIND),allocatable,dimension(:):: t2mxy
    real(kind=RKIND),allocatable,dimension(:):: tahxy
    real(kind=RKIND),allocatable,dimension(:):: taussxy
    real(kind=RKIND),allocatable,dimension(:):: tgbxy
    real(kind=RKIND),allocatable,dimension(:):: tgvxy
    real(kind=RKIND),allocatable,dimension(:):: tgxy
    real(kind=RKIND),allocatable,dimension(:):: tmn
    real(kind=RKIND),allocatable,dimension(:):: tradxy
    real(kind=RKIND),allocatable,dimension(:):: trxy
    real(kind=RKIND),allocatable,dimension(:):: tsk
    real(kind=RKIND),allocatable,dimension(:):: tvxy
    real(kind=RKIND),allocatable,dimension(:):: udrunoff
    real(kind=RKIND),allocatable,dimension(:):: vegfra
    real(kind=RKIND),allocatable,dimension(:):: waxy
    real(kind=RKIND),allocatable,dimension(:):: wgapxy
    real(kind=RKIND),allocatable,dimension(:):: woodxy
    real(kind=RKIND),allocatable,dimension(:):: wslakexy
    real(kind=RKIND),allocatable,dimension(:):: wtxy
    real(kind=RKIND),allocatable,dimension(:):: xice
    real(kind=RKIND),allocatable,dimension(:):: xland
    real(kind=RKIND),allocatable,dimension(:):: xlat
    real(kind=RKIND),allocatable,dimension(:):: xlong
    real(kind=RKIND),allocatable,dimension(:):: xsaixy
    real(kind=RKIND),allocatable,dimension(:):: z0
    real(kind=RKIND),allocatable,dimension(:):: znt
    real(kind=RKIND),allocatable,dimension(:):: zwtxy
    real(kind=RKIND),allocatable,dimension(:,:):: dz8w
    real(kind=RKIND),allocatable,dimension(:,:):: p8w
    real(kind=RKIND),allocatable,dimension(:,:):: qv_curr
    real(kind=RKIND),allocatable,dimension(:,:):: sh2o
    real(kind=RKIND),allocatable,dimension(:,:):: smois
    real(kind=RKIND),allocatable,dimension(:,:):: snicexy
    real(kind=RKIND),allocatable,dimension(:,:):: snliqxy
    real(kind=RKIND),allocatable,dimension(:,:):: soilcomp
    real(kind=RKIND),allocatable,dimension(:,:):: t_phy
    real(kind=RKIND),allocatable,dimension(:,:):: tslb
    real(kind=RKIND),allocatable,dimension(:,:):: tsnoxy
    real(kind=RKIND),allocatable,dimension(:,:):: u_phy
    real(kind=RKIND),allocatable,dimension(:,:):: v_phy
    real(kind=RKIND),allocatable,dimension(:,:):: zsnsoxy
 end type NoahmpIO_type

 end module NoahmpIOVarType


!=================================================================================================================
 module NoahmpDriverMainMod
!=================================================================================================================
 use NoahmpIOVarType,only: NoahmpIO_type
 use noahmp_licence_stub,only: noahmp_licence_stub_stop
 implicit none
 private
 public:: NoahmpDriverMain

 contains

 subroutine NoahmpDriverMain(io)
 type(NoahmpIO_type),intent(inout):: io
 call noahmp_licence_stub_stop('NoahmpDriverMain')
 end subroutine NoahmpDriverMain

 end module NoahmpDriverMainMod


!=================================================================================================================
 module NoahmpInitMainMod
!=================================================================================================================
 use NoahmpIOVarType,only: NoahmpIO_type
 use noahmp_licence_stub,only: noahmp_licence_stub_stop
 implicit none
 private
 public:: NoahmpInitMain

 contains

 subroutine NoahmpInitMain(io)
 type(NoahmpIO_type),intent(inout):: io
 call noahmp_licence_stub_stop('NoahmpInitMain')
 end subroutine NoahmpInitMain

 end module NoahmpInitMainMod


!=================================================================================================================
 module NoahmpIOVarInitMod
!=================================================================================================================
 use NoahmpIOVarType,only: NoahmpIO_type
 use noahmp_licence_stub,only: noahmp_licence_stub_stop
 implicit none
 private
 public:: NoahmpIOVarInitDefault

 contains

 subroutine NoahmpIOVarInitDefault(io)
 type(NoahmpIO_type),intent(inout):: io
 call noahmp_licence_stub_stop('NoahmpIOVarInitDefault')
 end subroutine NoahmpIOVarInitDefault

 end module NoahmpIOVarInitMod


!=================================================================================================================
 module NoahmpIOVarFinalizeMod
!=================================================================================================================
 use NoahmpIOVarType,only: NoahmpIO_type
 use noahmp_licence_stub,only: noahmp_licence_stub_stop
 implicit none
 private
 public:: NoahmpIOVarFinalizeDefault

 contains

 subroutine NoahmpIOVarFinalizeDefault(io)
 type(NoahmpIO_type),intent(inout):: io
 call noahmp_licence_stub_stop('NoahmpIOVarFinalizeDefault')
 end subroutine NoahmpIOVarFinalizeDefault

 end module NoahmpIOVarFinalizeMod


!=================================================================================================================
 module NoahmpReadTableMod
!=================================================================================================================
 use NoahmpIOVarType,only: NoahmpIO_type
 use noahmp_licence_stub,only: noahmp_licence_stub_stop
 implicit none
 private
 public:: NoahmpReadTable

 contains

 subroutine NoahmpReadTable(io)
 type(NoahmpIO_type),intent(inout):: io
 call noahmp_licence_stub_stop('NoahmpReadTable')
 end subroutine NoahmpReadTable

 end module NoahmpReadTableMod


!=================================================================================================================
! mpas_atmphys_lsm_noahmpinit.F uses this module with no ONLY list and calls nothing from it.
 module NoahmpReadNamelistMod
!=================================================================================================================
 implicit none
 private
 end module NoahmpReadNamelistMod
