! Runs WRF v4.7.1's own rcon_init once and writes every lookup table it leaves
! in memory to one stream, little endian, in the name order of
! gpuwm/data/rcon/table-schema.json (gpuwm/core/rcon.py reads it by that order).
! The aerosol arguments only switch on table_ccnAct, which reads WRF's
! CCN_ACTIVATE.BIN; no table depends on their values.
program generate_rcon_tables
  use module_mp_rcon
  implicit none
  real :: hgt(2,2,2), nwfa(2,2,2), nifa(2,2,2), nbca(2,2,2)
  real :: nwfa2d(2,2), nbca2d(2,2), urban(2,2)

  hgt(:,1,:) = 100.0
  hgt(:,2,:) = 200.0
  nwfa = 1.0e8; nifa = 1.0e6; nbca = 1.0e6; nwfa2d = 0.0; nbca2d = 0.0; urban = 0.0
  call rcon_init(hgt=hgt, nwfa2d=nwfa2d, nbca2d=nbca2d,                  &
       nwfa=nwfa, nifa=nifa, nbca=nbca, wif_input_opt=1, frc_urb2d=urban, &
       dx=3000.0, dy=3000.0, is_start=.true.,                            &
       ids=1, ide=3, jds=1, jde=3, kds=1, kde=2,                         &
       ims=1, ime=2, jms=1, jme=2, kms=1, kme=2,                         &
       its=1, ite=2, jts=1, jte=2, kts=1, kte=2)
  open(71, file='rcon-wrf471-tables.bin', access='stream', form='unformatted', &
       status='replace', action='write', convert='little_endian')
  write(71) t_efrw, t_efsw, tcg_racg, tcr_gacr, tcr_sacr1, tcr_sacr2, tcs_racs1, tcs_racs2
  write(71) tmr_racg, tmr_racs1, tmr_racs2, tms_sacr1, tms_sacr2, tnc_wev, tnccn_act, tni_iaus
  write(71) tni_qcfz, tni_qrfz, tnr_gacr, tnr_qrfz, tnr_racg, tnr_racs1, tnr_racs2, tnr_rev
  write(71) tnr_sacr1, tnr_sacr2, tpc_wev, tpg_qrfz, tpi_ide, tpi_qcfz, tpi_qrfz, tps_iaus
  close(71)
  print '(A)', 'RCON_TABLE_GENERATION_COMPLETE'
end program generate_rcon_tables
