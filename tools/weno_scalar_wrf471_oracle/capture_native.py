"""Copy WRF's module_advect_em.F so that a whole native run also stores calls of its two WENO scalar routines.

Only WRITE statements are added.  With WOOF_WENO_CAPTURE=DIR and WOOF_WENO_CALLS="W1 W2 P1 P2" each rank stores
calls W1 to W2 of advect_scalar_weno and P1 to P2 of advect_scalar_wenopd: header, inputs and the tendency WRF gives,
in the stream of tools/advect_wrf471_oracle.  usage: capture_native.py WRF_module_advect_em.F COPY.F
"""
import sys
from pathlib import Path

FLAGS = ("periodic_x", "periodic_y", "specified", "nested", "open_xs", "open_xe", "open_ys", "open_ye",
         "symmetric_xs", "symmetric_xe", "symmetric_ys", "symmetric_ye", "polar")

DECLARE = """   INTEGER, SAVE :: cap_count=0
   INTEGER :: cap_unit,cap_status,cap_flags,cap_calls(4)
   CHARACTER(LEN=1024) :: cap_dir,cap_path,cap_text
   LOGICAL :: cap_on
"""


def once(text, anchor, new):
    if text.count(anchor) != 1:
        raise SystemExit(f"{text.count(anchor)} places for {anchor!r}")
    return text.replace(anchor, new, 1)


def edit(source, routine, mode):
    start = source.index(f"SUBROUTINE {routine} ")
    end = source.index(f"END SUBROUTINE {routine}", start)
    body = once(source[start:end], "   INTEGER :: horz_order, vert_order\n",
                DECLARE + "   INTEGER :: horz_order, vert_order\n")
    pd = mode == 11
    flags = "\n".join(f"     IF(config_flags%{key}) cap_flags=IBSET(cap_flags,{n})" for n, key in enumerate(FLAGS))
    masses, dt = ("mut,mub,mu_old", "dt") if pd else ("mut,mut,mut", "0.0")
    tap = f"""   cap_count=cap_count+1
   CALL get_environment_variable('WOOF_WENO_CAPTURE',cap_dir,STATUS=cap_status)
   cap_on=cap_status==0 .AND. LEN_TRIM(cap_dir)>0
   IF (cap_on) THEN
     CALL get_environment_variable('WOOF_WENO_CALLS',cap_text)
     READ(cap_text,*) cap_calls
     cap_on=cap_count>=cap_calls({3 if pd else 1}) .AND. cap_count<=cap_calls({4 if pd else 2})
   END IF
   IF (cap_on) THEN
     WRITE(cap_path,'(A,A,I6.6,A,I0,A,I0,A)') TRIM(cap_dir),'/{routine[14:]}-',cap_count,'-',its,'-',jts,'.bin'
     OPEN(NEWUNIT=cap_unit,FILE=TRIM(cap_path),ACCESS='STREAM',FORM='UNFORMATTED', &
       STATUS='REPLACE',CONVERT='LITTLE_ENDIAN')
     cap_flags=0
{flags}
     WRITE(cap_unit) 1,{mode},ids,ide,jds,jde,kds,kde,ims,ime,jms,jme,kms,kme, &
       its,ite,jts,jte,kts,kte,time_step,config_flags%h_mom_adv_order, &
       config_flags%v_mom_adv_order,config_flags%h_sca_adv_order, &
       config_flags%v_sca_adv_order,cap_flags,0
     WRITE(cap_unit) rdx,rdy,{dt}
     WRITE(cap_unit) field,field_old,tendency,ru,rv,rom,rom
     WRITE(cap_unit) {masses},msfux,msfuy,msfvx,msfvy,msftx,msfty
     WRITE(cap_unit) c1,c2,fzm,fzp,rdzw,rdzw
   END IF
"""
    body = once(body, "! set order for the advection schemes\n", tap + "! set order for the advection schemes\n")
    body += "\n   IF (cap_on) THEN\n     WRITE(cap_unit) tendency\n     CLOSE(cap_unit)\n   END IF\n"
    return source[:start] + body + source[end:]


source = Path(sys.argv[1]).read_text()
source = edit(source, "advect_scalar_weno", 10)
source = edit(source, "advect_scalar_wenopd", 11)
Path(sys.argv[2]).write_text(source)
