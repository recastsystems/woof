"""diag_patch.py MODULE_MP_THOMPSON.F I J STEPS: diagnosis copy only. After mp_gt_driver's call to mp_thompson, at
global column (I, J) on the listed itimesteps, write the column's driver inputs (still in the 3D arrays) and
mp_thompson's outputs as raw float32 to diag_mp_<step>.bin.  WRITE statements only; no value is changed."""
import sys, re
path, I, J, steps = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
src = open(path).read()
decl = "      INTEGER, INTENT(IN):: itimestep\n"
assert src.count(decl) == 1
src = src.replace(decl, decl + "      INTEGER :: gdiag_u\n      CHARACTER(LEN=32) :: gdiag_f\n")
call_end = "                      kts, kte, dt, i, j)\n\n         pcp_ra(i,j) = pptrain\n"
assert src.count(call_end) == 1, src.count(call_end)
cond = " .OR. ".join(f"itimestep .EQ. {int(s)}" for s in steps.split(","))
block = f"""                      kts, kte, dt, i, j)

         IF ( ( {cond} ) .AND. i .EQ. {I} .AND. j .EQ. {J} ) THEN
            WRITE(gdiag_f,'(A,I4.4,A)') 'diag_mp_', itimestep, '.bin'
            OPEN(NEWUNIT=gdiag_u, FILE=TRIM(gdiag_f), ACCESS='STREAM', FORM='UNFORMATTED', STATUS='REPLACE')
            WRITE(gdiag_u) kts, kte, itimestep, dt
            WRITE(gdiag_u) th(i,kts:kte,j), pii(i,kts:kte,j), p(i,kts:kte,j), w(i,kts:kte,j), dz(i,kts:kte,j)
            WRITE(gdiag_u) qv(i,kts:kte,j), qc(i,kts:kte,j), qr(i,kts:kte,j), qi(i,kts:kte,j), qs(i,kts:kte,j)
            WRITE(gdiag_u) qg(i,kts:kte,j), ni(i,kts:kte,j), nr(i,kts:kte,j)
            WRITE(gdiag_u) qv1d(kts:kte), qc1d(kts:kte), qr1d(kts:kte), qi1d(kts:kte), qs1d(kts:kte)
            WRITE(gdiag_u) qg1d(kts:kte), ni1d(kts:kte), nr1d(kts:kte), t1d(kts:kte)
            WRITE(gdiag_u) pptrain, pptsnow, pptgraul, pptice
            CLOSE(gdiag_u)
         ENDIF

         pcp_ra(i,j) = pptrain
"""
src = src.replace(call_end, block)
open(path, "w").write(src)
print("patched", path)
