"""Compile the package column expressions in double precision on the CPU.

An independent dual number supplies the forward tangent. Directional
derivatives of the reverse code are discarded. Run with the source path
and optionally one or more operator names. No GPU is used.
"""

import ast
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

prefix = r"""
#include <cmath>
#include <cstdio>
#include <vector>
#include <algorithm>
#define __device__
#define __global__
#define __forceinline__ inline
struct Id{int x;};
static thread_local Id blockIdx{0}, blockDim{1}, threadIdx{0};
struct D {
  double v,t;
  D(double v=0,double t=0):v(v),t(t){}
  D& operator+=(D b){v+=b.v;t+=b.t;return *this;}
  D& operator-=(D b){v-=b.v;t-=b.t;return *this;}
  D& operator*=(D b){t=b.v*t+v*b.t;v*=b.v;return *this;}
  D& operator/=(D b){v/=b.v;t=(t-v*b.t)/b.v;return *this;}
};
D operator+(D a,D b){return a+=b;}
D operator-(D a,D b){return a-=b;}
D operator*(D a,D b){return a*=b;}
D operator/(D a,D b){return a/=b;}
D operator-(D a){return {-a.v,-a.t};}
bool operator>(D a,D b){return a.v>b.v;}
bool operator>=(D a,D b){return a.v>=b.v;}
bool operator<(D a,D b){return a.v<b.v;}
bool operator<=(D a,D b){return a.v<=b.v;}
bool operator==(D a,D b){return a.v==b.v;}
bool operator!=(D a,D b){return a.v!=b.v;}
D xmax(D a,D b){return a>b?a:b;}
D xmin(D a,D b){return a<b?a:b;}
D xtanh(D a){double v=std::tanh(a.v);return {v,(1-v*v)*a.t};}
D xexp(D a){double v=std::exp(a.v);return {v,v*a.t};}
D xlog(D a){return {std::log(a.v),a.t/a.v};}
D xlog1p(D a){return {std::log1p(a.v),a.t/(1+a.v)};}
D xsqrt(D a){double v=std::sqrt(a.v);return {v,.5*a.t/v};}
D xpow(D a,D b){double v=std::pow(a.v,b.v);return {v,v*(b.v*a.t/a.v+std::log(a.v)*b.t)};}
"""
# Expressions on column index s in [0,1] and level k. Perturbation in physical units.
values = {
    "u_in": ("8+.18*k+s", 0.3),
    "v_in": ("2+.02*k-s", 0.2),
    "th_in": ("298+.2*k+s", 0.25),
    "qv_in": (".005-.0001*k", 0.0001),
    "theta_in": ("293+.45*k+s", 0.3),
    "qv": (".005*exp(-.08*k)", 0.00001),
    "qc": (".000015+.00001*s", 1e-6),
    "qi": (".000007+.000002*s", 3e-7),
    "qs": (".00002", 3e-6),
    "qg": (".00001", 1e-6),
    "rho": ("1.1*exp(-.035*k)", 0.001),
    "pres": ("95000*exp(-.035*k)", 100),
    "exner": (".985-.006*k", 0.0002),
    "dz": (300, 0),
    "dp": ("3300*exp(-.035*k)", 1),
    "sw_down": (500, 10),
    "lw_down": (350, 2),
    "chv": (0.06, 0.001),
    "albedo": (0.18, 0),
    "tskin": ("294+5*s", 0.5),
    "cosz": (".5+.1*s", 0),
    "keep_mask": (1, 0),
    "z_mid": ("150+300*k", 0),
    "smois0": (0.3, 0),
    "vegfra": (0.5, 0),
    "landmask": (1, 0),
    "z0_arr": (0.1, 0),
    "tskin_in": ("294+5*s", 0.4),
    "tsoil_in": (292, 0.2),
    "tdeep": (290, 0),
    "th0": (298, 0.3),
    "qv0": (0.004, 0.0001),
    "rho0": (1.1, 0.02),
    "p0": (94000, 60),
    "ex0": (0.99, 0),
    "z1": (150, 0),
    "u0": (8, 0.3),
    "v0": (2, 0.2),
}
specs = {
    "pbl_sfclay": ("PBL", 28, 11),
    "rad_swlw": ("RAD", 59, 3),
    "ruc_lsm": ("LSM", 1, 2),
    "diag_sfc_2m10m": ("PBL", 1, 4),
}
mass = set(
    "u_in v_in th_in qv_in theta_in qv qc qi qs qg rho pres exner dz dp z_mid du_out dv_out th_out qv_out theta_out".split()
)


def generate(src, name, uniform=None):
    key, nz, no = specs[name]
    if key == "PBL":
        src = src[: src.index('extern "C" __global__ void pbl_edge_mom_fwd')]
    src = re.sub(r"\bfloat\b", "D", src)
    src = re.sub(r"(?<=\d)f\b", "", src)
    for f in ["fmax", "fmin", "log", "log1p", "exp", "tanh", "pow", "sqrt"]:
        src = src.replace(f + "f(", "x" + f.lstrip("f") + "(")

    def signature(way):
        sig = src.split("void " + name + "_" + way + "_f32(")[1].split(")")[0]
        return [s.split()[-1].strip("*") for s in re.sub("//.*", "", sig).split(",")]

    fwd, ad = signature("fwd"), signature("ad")
    params = {
        "nCells": "n",
        "nz": str(nz),
        "dt": "25.0",
        "stride_c": "n",
        "freeze_diff_coeff": "0",
    }
    inputs = [i for i in fwd[:-no] if i not in params]
    outputs = fwd[-no:]
    seeds = [i for i in ad if i not in params and i not in inputs][:no]
    grads = [i for i in ad if i not in params and i not in inputs][no:]

    def size(i):
        return nz - 1 if i == "km_out" else nz if i in mass else 1

    def inp(i):
        # The surface array names have _arr on the forward arguments only.
        key = i[2:]
        return key if key in inputs else key + "_arr"

    def call(args, way):
        return (
            name
            + "_"
            + way
            + "_f32("
            + ",".join(params.get(i, i + ".data()") for i in args)
            + ");"
        )

    alloc = ""
    initial = ""
    dot = ""
    taylor = ""
    for idx, (var, key) in enumerate(
        [(i, i) for i in inputs + outputs]
        + list(zip(seeds, outputs))
        + [(i, inp(i)) for i in grads]
    ):
        count = f"n*{size(key)}"
        alloc += f"std::vector<D> {var}({count});\n"
        if var in inputs:
            val, scale = values[var.removesuffix("_arr") if var != "z0_arr" else var]
            if name == "diag_sfc_2m10m" and var == "ex0_arr":
                scale = 0.0002
            direction = f"{scale}*(.55+.6*s+.01*(k%3))"
            if uniform:
                val = {
                    "u_in": 8,
                    "v_in": 2,
                    "th_in": 298,
                    "qv_in": 0.005,
                    "rho": 1,
                    "pres": 95000,
                    "exner": 0.985,
                    "tskin": 295,
                    "landmask": 0,
                }.get(var, val)
                direction = 1 if uniform == var else 0
            initial += f"""for(int j=0;j<{count};j++){{
               double s=(offset+j%n+0.5)/N; int k=j/n;
               double d={direction};
               {var}[j]=D(({val})+e*d,d);
            }}\n"""
        elif var in seeds:
            seed = (
                f".1+((offset+j%n+{idx}*41+j/n*11)%317)/317.0"
                if not uniform
                else int(key == "t2m_out")
            )
            initial += f"for(int j=0;j<{count};j++) {var}[j]=D({seed});\n"
            dot += (
                f"for(int j=0;j<{count};j++) lhs+=(long double){var}[j].v*{key}[j].t;\n"
            )
            alloc += f"std::vector<D> ref_{key}({count});\n"
            dot += f"ref_{key}={key};\n"
            taylor += f"for(int j=0;j<{count};j++){{double d={key}[j].v-ref_{key}[j].v-e*ref_{key}[j].t;rs[t]+=d*d;}}\n"
        elif var in grads:
            dot += (
                f"for(int j=0;j<{count};j++) rhs+=(long double){var}[j].v*{key}[j].t;\n"
            )
    return (
        prefix
        + src
        + f"""
int main(){{
 const int N=94592;
 long double lhs=0,rhs=0,rs[9]={{}};
 for(int offset=0;offset<N;offset+=2048){{
   int n=std::min(2048,N-offset);
   {alloc}
   for(int t=-1;t<{0 if uniform else 9};t++){{
     double e=t<0?0:std::pow(10.,-.5*t);
     {initial}
     for(int c=0;c<n;c++){{blockIdx.x=c; {call(fwd, "fwd")} }}
     if(t<0){{
       for(int c=0;c<n;c++){{blockIdx.x=c; {call(ad, "ad")} }}
       {dot}
     }} else {{
       {taylor}
     }}
   }}
 }}
 printf("%.19Lg %.19Lg ",lhs,rhs);
 if({int(not uniform)}) for(auto v:rs) printf("%.19Lg ",std::sqrt(v));
}}
"""
    )


def check(path, names):
    code = {
        a.targets[0].id: ast.literal_eval(a.value)
        for a in ast.parse(path.read_text()).body
        if isinstance(a, ast.Assign)
        and getattr(a.targets[0], "id", "").endswith("_CUDA_SRC")
        and isinstance(a.value, ast.Constant)
    }
    failures = []
    tests = [(name, None) for name in names]
    if "pbl_sfclay" in names:
        # Compare the uniform-column T2 seed separately. A rounded two-point
        # difference at this state has very few significant bits in FP32.
        tests.extend([("pbl_sfclay", field) for field in ("rho", "pres")])
    for name, uniform in tests:
        key, nz, _ = specs[name]
        with tempfile.TemporaryDirectory() as root:
            exe = Path(root) / "columns"
            src = generate(code["_" + key + "_CUDA_SRC"], name, uniform)
            subprocess.run(
                [
                    "g++",
                    "-std=c++17",
                    "-O3",
                    "-ffp-contract=off",
                    "-x",
                    "c++",
                    "-o",
                    exe,
                    "-",
                ],
                input=src,
                text=True,
                check=True,
            )
            a, b, *res = map(float, subprocess.check_output([exe]).split())
            err = abs(a - b) / max(abs(a), abs(b))
            if uniform:
                print(
                    json.dumps(
                        dict(
                            name=name + "_" + uniform,
                            columns=94592,
                            nz=nz,
                            device="cpu",
                            dtype="float64",
                            lhs=a,
                            rhs=b,
                            dot=err,
                            seed="t2m_out",
                        )
                    ),
                    flush=True,
                )
                if not (a != 0 and err <= 1e-13):
                    failures.append(name + "_" + uniform)
                continue
            eps = np.logspace(0, -4, 9)
            slope = np.polyfit(np.log10(eps), np.log10(res), 1)[0]
            print(
                json.dumps(
                    dict(
                        name=name,
                        columns=94592,
                        nz=nz,
                        device="cpu",
                        dtype="float64",
                        lhs=a,
                        rhs=b,
                        dot=err,
                        eps=eps.tolist(),
                        residual=res,
                        slope=float(slope),
                    )
                ),
                flush=True,
            )
            if not (err <= 1e-13 and 1.97 < slope < 2.03):
                failures.append(name)
    assert not failures, failures


if __name__ == "__main__":
    check(Path(sys.argv[1]), sys.argv[2:] or list(specs))
