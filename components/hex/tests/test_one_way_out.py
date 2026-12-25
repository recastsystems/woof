"""The searches of the translated schemes leave their loops one way only, with the values the jumps gave (CPU tier).

THE BREAKAGE THIS PREVENTS: woof/hex/mpasphys/one_way_out.py's: columns that leave a loop at different turns part from their
group on sm_75 to sm_90 and move an address the group shares once more, so a value goes to another place or the run stops.
The machine code itself is read by tools/kernel_lane_exits.py, which tools/build_kernel_packs.py runs on every pack.
"""
import re
import shutil
import subprocess

import pytest

from woof.hex.mpasphys import one_way_out

DECADE = """
int decade(const float* a, int nic, int* last) {
int n = -99, nn;
// the decade of a mixing ratio
for(nn=nic-1; nn<=nic+1; nn+=1) {
n = nn;
if((((a[nn])>=1.0f)&&((a[nn])<10.0f))) { goto label_141; }
// end do
}
// after
label_141: ;
*last = nn;
return n;
}
"""
MELTING = """
int melting(const float* t, const bool* r, const bool* s, const bool* g, int kts, int kte, int* last) {
int k_0 = kts, k; bool melti = false;
for (k=(kte - 1); k>=kts; k+=(-1)) { // F90:2357
if (((t[k] > 273.15f) && r[k]) && (s[k + 1] || g[k + 1])) {
k_0 = k + 1 > k_0 ? k + 1 : k_0;
melti = true;
goto label195; // F90:2362
} // F90:2363
} // F90:2364
label195:; // F90:2365
*last = melti;
return k_0;
}
"""
GATHER = """
int gather(const bool* w, int ngs, int nx, int nz, int* igs, int* kgs, int* resume) {
int ngscnt = 0, ix = 1, kz = 1, nxmpb = 1 + nx / 2, nzmpb = 1;
for (int first_6=((kz=nzmpb),0), end_6=(nz), stride_6=(1); stride_6>0 ? kz<=end_6 : kz>=end_6; kz+=stride_6) {
// F:12761
for (int first_7=((ix=nxmpb),0), end_7=(nx), stride_7=(1); stride_7>0 ? ix<=end_7 : ix>=end_7; ix+=stride_7) {
if (w[(kz-1)*nx+ix-1]) {
ngscnt = ((ngscnt) + (1));
igs[ngscnt-1] = ix;
kgs[ngscnt-1] = kz;
// F:12816
if (((ngscnt) == (ngs))) { goto nssl_label_1100; }
// F:12817
}
}
// F:12819
nxmpb = 1;
}
// F:12820
nssl_label_1100: ;
resume[0] = ix; resume[1] = kz; resume[2] = nxmpb;
return ngscnt;
}
"""
MAIN = """
int main() {
 unsigned s = 12345u; double sum = 0.;
 for (int c = 0; c < 20000; ++c) {
  float v[16]; bool r[16], w[16], g[16];
  for (int k = 0; k < 16; ++k) {
   s = s * 1664525u + 1013904223u; v[k] = (s >> 8) % 3000 / 100.f;
   r[k] = (s >> 5) & 1; w[k] = (s >> 7) % 5 == 0; g[k] = (s >> 11) % 7 == 0;
  }
  if (c % 50 == 0) v[c % 16] = NAN;
  int last = 0; int n = decade(v, 1 + c % 14, &last); printf("%d %d ", n, last);
  for (int k = 0; k < 16; ++k) v[k] += 260.f;
  n = melting(v, r, w, g, 0, 15, &last); printf("%d %d ", n, last);
  int igs[16], kgs[16], on[3], held = gather(w, 1 + c % 5, 4, 4, igs, kgs, on); printf("%d %d %d %d", held, on[0], on[1], on[2]);
  for (int k = 0; k < held; ++k) printf(" %d,%d", igs[k], kgs[k]);
  printf("\\n");
 }
}
"""


def test_a_search_gives_the_values_the_jump_gave(tmp_path):
    compiler = shutil.which("g++") or shutil.which("c++")
    if compiler is None:
        pytest.skip("no host compiler")
    text = DECADE + MELTING + GATHER
    rewritten = one_way_out.gathers(one_way_out.flagged(text))
    assert "goto" in text and not re.search(r"\bgoto\b", rewritten)
    answers = []
    for name, body in (("before", text), ("after", rewritten)):
        source = tmp_path / f"{name}.cpp"
        source.write_text("#include <math.h>\n#include <stdio.h>\n" + body + MAIN)
        subprocess.run([compiler, "-O1", "-o", str(tmp_path / name), str(source)], check=True)
        answers.append(subprocess.run([str(tmp_path / name)], check=True, capture_output=True, text=True).stdout)
    assert answers[0] == answers[1] and len(set(answers[0].splitlines())) > 100


def test_a_jump_past_more_than_one_loop_stays():
    """Two jumps to one label, a jump out of two loops, a jump over work: none of them is a search that ends its loop."""
    for text in (
            "for (k=0; k<n; k+=1) {\nif (a[k]) { goto out; }\nif (b[k]) { goto out; }\n}\nout:;\n",
            "for (j=0; j<n; j+=1) {\nfor (k=0; k<n; k+=1) {\nif (a[k]) { goto out; }\n}\n}\nout:;\nx();\ngoto out;\n",
            "for (k=0; k<n; k+=1) {\nif (a[k]) { goto out; }\nb[k] = 1;\n}\nout:;\n",
            "for (k=0; k<n; k+=1) {\nb[k] = 1;\n}\n{\ngoto out;\n}\nout:;\n"):
        assert one_way_out.flagged(text) == text


@pytest.mark.parametrize("numerics", ["fast", "strict"])
def test_the_schemes_searches_end_by_their_own_test(numerics):
    from woof.hex import rkind_libm
    from woof.hex.mpasphys import rrtmg_sw_v842, thompson_v842, wsm6_v842
    from woof.hex.mpasphys.rrfs import mp_nssl2m, nssl_math, tempo_v303, tempo_v325
    wsm6 = wsm6_v842.cuda_source(rkind_libm.wsm6_device_math_header(), max_levels=59, numerics=numerics)
    assert "goto label195" not in wsm6 and wsm6.count("&&!at_label195") >= 1
    thompson = thompson_v842.cuda_source(device_math_source="// maths", max_levels=59, numerics=numerics)
    assert "goto " not in thompson and thompson.count("&&!at_label_") == 14
    nssl = mp_nssl2m.cuda_source(shared_math_source=nssl_math.source(), numerics=numerics)
    assert not re.search(r"\(ngs\)\)\) \{ goto", nssl) and nssl.count("&& !at_nssl_label_") >= 6
    assert "++selected_level" not in nssl and nssl.count("selected_level+=next") == (numerics == "fast")
    for text, name in ((tempo_v303._COLUMN, "find_melting_level"), (tempo_v325._COLUMN, "find_melting_level"),
                       (rrtmg_sw_v842.CUDA_SOURCE, "mpas_ozone_interp")):
        start = text.index(" " + name + "(")
        assert "break;" not in text[start:text.index("\n}\n", start)]


START = """
float vi_was(float x,const float*z,const float*v,int n,int mode,int*error){
 if(x<z[0]){if(mode==0)return v[0];if(mode==2)return v[0]-(x-z[0])*0.0065f;
   float slope=(v[1]-v[0])/(z[1]-z[0]);return v[0]+slope*(x-z[0]);}
 if(x>=z[n-1]){if(mode==0)return v[n-1];if(mode==2){*error=1;return v[0];}
   float slope=(v[n-1]-v[n-2])/(z[n-1]-z[n-2]);return v[n-1]+slope*(x-z[n-1]);}
 for(int k=0;k<n-1;k++)if(x>=z[k]&&x<z[k+1]){
   float wm=(z[k+1]-x)/(z[k+1]-z[k]),wp=(x-z[k])/(z[k+1]-z[k]);return wm*v[k]+wp*v[k+1];}
 return v[n-1];
}
void sort_was(float*z,int*ix,int n){
 for(int i=0;i<n;i++)ix[i]=i;
 for(int i=1;i<n;i++){float key=z[i];int id=ix[i],j=i-1;
   while(j>=0&&z[j]>key){z[j+1]=z[j];ix[j+1]=ix[j];j--;}z[j+1]=key;ix[j+1]=id;}
}
int main() {
 unsigned s = 777u; int found = 0;
 for (int c = 0; c < 40000; ++c) {
  float a[13], b[13], v[13]; int ia[13], ib[13], ea = 0, eb = 0;
  for (int k = 0; k < 13; ++k) { s = s * 1664525u + 1013904223u; a[k] = b[k] = (s >> 8) % 60; v[k] = (s >> 11) % 1000 / 7.f; }
  if (c % 40 == 0) a[c % 13] = b[c % 13] = NAN;
  int n = 2 + c % 12; sort_was(a, ia, n); sort_index(b, ib, n);
  if (memcmp(a, b, n * 4) || memcmp(ia, ib, n * 4)) return 1;
  float x = c % 97 == 0 ? NAN : (s >> 9) % 640 / 10.f - 2.f, p = vi_was(x, a, v, n, c % 3, &ea), q = vi(x, b, v, n, c % 3, &eb);
  if (memcmp(&p, &q, 4) || ea != eb) return 2;
  found += x > a[0] && x < a[n-1];
 }
 return found > 1000 ? 0 : 3;
}
"""


def test_the_starts_level_search_and_sort_give_the_values_they_gave(tmp_path):
    from pathlib import Path

    import woof.hex
    compiler = shutil.which("g++") or shutil.which("c++")
    if compiler is None:
        pytest.skip("no host compiler")
    text = (Path(woof.hex.__file__).parent / "init_gpu" / "physics.cu").read_text(encoding="utf-8")
    assert "break;" not in text
    held = text[text.index("__device__ float vi("):text.index('extern "C" __global__ void vertical_cells(')]
    source = tmp_path / "start.cpp"
    source.write_text("#include <math.h>\n#include <string.h>\n#define __device__\n#define atomicExch(p, v) (*(p) = (v))\n" + held + START)
    subprocess.run([compiler, "-O1", "-ffp-contract=off", "-o", str(tmp_path / "start"), str(source)], check=True)
    assert subprocess.run([str(tmp_path / "start")]).returncode == 0


MYJ = """
#include <stdio.h>
#include <string.h>
typedef float real;
#define MYJP_EPSQ2 0.02f
#define PBL_FH 1.01f
int lpbl_was(const float* q2, int lmh) {
 int lpbl = lmh;
 for (int kf = lmh - 1; kf >= 1; --kf) { if (q2[kf - 1] <= MYJP_EPSQ2 * PBL_FH) { lpbl = kf; goto mixlen_110; } }
 lpbl = 1;
mixlen_110:
 return lpbl;
}
void turn_was(float* s1, int lmh, float ct) {
 for (int kf = lmh - 2; kf >= 1; --kf) { if (s1[kf - 1] > 0.0f && s1[kf] <= 0.0f) { s1[kf - 1] = s1[kf - 1] + ct; break; } }
}
int lpbl_is(const float* q2, int lmh) {
 %s
 return lpbl;
}
void turn_is(float* s1, int lmh, float ct) {
 %s
}
int main() {
 unsigned s = 99u; int levels = 0;
 for (int c = 0; c < 40000; ++c) {
  float q[20], a[20], b[20]; int lmh = 2 + c %% 18;
  for (int k = 0; k < 20; ++k) {
   s = s * 1664525u + 1013904223u; q[k] = ((s >> 9) %% 100) * (c %% 3 ? 0.004f : 0.0005f); a[k] = b[k] = ((s >> 12) %% 41 - 20.f) / (c %% 5 + 1);
  }
  int p = lpbl_was(q, lmh); if (p != lpbl_is(q, lmh)) return 1;
  turn_was(a, lmh, 0.25f); turn_is(b, lmh, 0.25f); if (memcmp(a, b, sizeof a)) return 2;
  levels |= 1 << p;
 }
 return levels == (1 << 19) - 2 ? 0 : 3;
}
"""


def test_myj_finds_the_levels_its_jumps_found(tmp_path):
    from woof.hex.mpasphys.rrfs import myj
    compiler = shutil.which("g++") or shutil.which("c++")
    if compiler is None:
        pytest.skip("no host compiler")
    text = myj.cuda_source(59)
    assert not re.search(r"\bgoto\b|\bbreak;", text)
    parts = [text[text.index(first):text.index(last) + len(last)]
             for first, last in (("int lpbl = 0;", "if (lpbl == 0) lpbl = 1;"), ("int turn = 0;", "s1[turn - 1] + ct;"))]
    source = tmp_path / "myj.cpp"
    source.write_text(MYJ % tuple(parts))
    subprocess.run([compiler, "-O1", "-o", str(tmp_path / "myj"), str(source)], check=True)
    assert subprocess.run([str(tmp_path / "myj")]).returncode == 0


def test_a_return_from_two_labelled_loops_is_refused():
    inner = "for (k = 1; k <= n; k += 1) { loop2_cycle: ;\nif (a[k]) {\n%s\n}\nloop2_continue: ;\n} loop2_exit: ;"
    outer = "for (;;) { loop1_cycle: ;\n%s\nloop1_continue: ;\n} loop1_exit: ;"
    assert "goto loop2_continue" in one_way_out.labelled(outer % (inner % "goto loop2_exit;"))
    for jump in ("return;", "goto loop1_exit;"):
        with pytest.raises(ValueError, match="at once"):
            one_way_out.labelled(outer % (inner % jump))


TRANSLATED = """
int scheme (const int *a, const int *b, int n, int *trace)
{
  int i; int k; int __result_scheme; int turns;
  turns = 0;
  k = 0;
  while (1)
    {
      bool D_1;
      D_1 = k >= n;
      if (D_1) goto L_1;
      trace[turns] = k; turns = turns + 1;
      if (a[k] == 0) goto L_1;
      k = k + 1;
    }
  L_1:;
  i = 0;
  while (1)
    {
      if (i >= n) goto L_9;
      k = 0;
      while (1)
        {
          if (k > i) goto L_5;
          if (a[k] == 7 && b[i] == 7) goto L_8; // "past { both }"
          if (a[k] == 9) { __result_scheme = turns; return __result_scheme; }
          L_4:;
          k = k + 1;
        }
      L_5:;
      trace[turns % 200] = 100 * i + k; turns = turns + 1;
      if (b[i] == 5) goto L_8;
      i = i + 1;
    }
  L_9:;
  turns = turns + 1000;
  L_8:;
  k = a[0];
  goto __label_000002;
  __label_000001:;
  k = k + 1;
  if (k > 12) goto __label_000003;
  __label_000002:;
  if (b[k % n] > 4) goto __label_000001;
  if (b[k % n] == 3)
    {
      k = k + 2;
      if (k > 14) goto __label_000003;
      goto __label_000002;
    }
  __label_000003:;
  i = 0;
  while (1)
    {
      if (i >= n) goto L_20;
      turns = turns + b[i];
      i = i + 1;
    }
  L_20:;
  __result_scheme = turns + 10000 * k;
  return __result_scheme;
}
"""
TRANSLATED_MAIN = """
int main() {
 unsigned s = 4321u;
 for (int c = 0; c < 20000; ++c) {
  int a[12], b[12], trace[400] = {0}; long h = 0;
  for (int k = 0; k < 12; ++k) { s = s * 1664525u + 1013904223u; a[k] = (s >> 9) % (c % 2 ? 10 : 40); b[k] = (s >> 13) % (c % 3 ? 9 : 5); }
  int n = scheme(a, b, 1 + c % 12, trace); for (int k = 0; k < 400; ++k) h = h * 31 + trace[k];
  printf("%d %ld\\n", n, h);
 }
}
"""


def test_a_translated_loop_takes_the_way_its_jump_took(tmp_path):
    """GF-Li: a loop with several ways out, a jump past two loops, a result returned from inside, a loop entered midway."""
    compiler = shutil.which("g++") or shutil.which("c++")
    if compiler is None:
        pytest.skip("no host compiler")
    text = one_way_out.ways(TRANSLATED)
    assert text.count("while (way_") == 4 and text.count("while (1)") == 1      # the last loop has one way out: untouched
    answers = []
    for name, body in (("before", TRANSLATED), ("after", text)):
        source = tmp_path / f"{name}.cpp"
        source.write_text("#include <stdio.h>\n" + body + TRANSLATED_MAIN)
        subprocess.run([compiler, "-O1", "-o", str(tmp_path / name), str(source)], check=True)
        answers.append(subprocess.run([str(tmp_path / name)], check=True, capture_output=True, text=True).stdout)
    assert answers[0] == answers[1] and len(set(answers[0].splitlines())) > 1000
    with pytest.raises(ValueError, match="returns an expression"):
        one_way_out.ways("int f (int a) {\n while (1) { if (a) return a + 1; goto out; }\n out:; }\n")


def test_gf_li_leaves_every_loop_one_way_and_stops_behind_its_columns():
    from woof.hex.mpasphys.rrfs import cu_gfl_bf6a4b0 as gfl
    text = gfl.lower(gfl._SUPPORT, gfl._SCHEME_SOURCE, gfl._lane_entry())
    assert one_way_out.ways(text) == text and text.count("while (way_") > 40
    workspace = text[text.index("struct GFWorkspace {"):text.index("struct GFFrame {")]
    assert "gf_trap" not in workspace and workspace.count("full=true") == 2
    assert text.rstrip().endswith("full|=workspace.full;\n }\n if(full)gf_trap();\n}\n#endif")
