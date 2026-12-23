"""Real-size independent tangent of the fast and inner-model radar operator.

Run with the path of tempo_refl_gpu.py. Compile its CUDA arithmetic for
the host and compare the analytic gradient with derivatives propagated
through the forward expressions. The intercept, the graupel density and the
hail's share are fixed background fields. This does not emulate GPU math library rounding.
"""

import ast
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from check_column_tangents import prefix

driver = r"""
int main(){
    const int nc=94592,nz=59;
    const double d[5]={.0004,.00025,.0002,.003,.2};
    long double lhs=0,rhs=0,res[9]={},base=0;
    for (int c=0;c<nc;c++) for(int k=0;k<nz;k++){
        const double s=(c%511)/511.;
        // Graupel under, inside and over the band in which hail sets in.
        const double vars[5]={.014+.002*s,.009+.004*s,(c/511)%5?.005+.003*s:.012+.045*s,
                              1.17-.017*k,(k%3==0?277:k%3==1?251:209)+2*s};
        // Cases away from switches, including both particle size limits,
        // density and mixing ratio floors and frozen snow temperature.
        const int branch=(c/511)%5;
        Scalar n0r=branch==1?2.e4:branch==2?1.e12:5.6e6;
        Scalar n0g=branch==1?.5:branch==2?1.e12:2.e6;
        Scalar rhog=440.;
        Scalar seed=.1+s;
        Scalar hail=branch==0?.5:0.;
        double z0=0,t=0;
        for(int h=-1;h<9;h++){
            double e=h<0?0:std::pow(10.,-.5*h);
            Scalar x[5],a[5],z;
            for(int i=0;i<5;i++){
                bool under=branch==3 && i==3 || branch==4 && i==k%3;
                double dir=(under&&i!=3?1.e-6:d[i])*(.55+s*.4);
                double b=under?(i==3?.038:3.e-6):vars[i];
                x[i]=init(b+e*dir,dir);
            }
            tempo_refl_fwd_grad_s_f32(1,x,x+1,x+2,x+3,x+4,&n0r,&n0g,&rhog,
                                   1,&seed,&z,a,a+1,a+2,a+3,a+4,&hail);
            if(h<0){
                z0=value(z); t=tangent(z);
                base+=z0*z0;
                lhs+=value(seed)*t;
                for(int i=0;i<5;i++) rhs+=value(a[i])*tangent(x[i]);
#ifdef NATIVE
                fwrite(&z,sizeof(z),1,stdout);
                fwrite(a,sizeof(a),1,stdout);
#endif
            }else{
                long double r=value(z)-z0-e*t;
                res[h]+=r*r;
            }
        }
    }
    fprintf(stderr,"%.19Lg %.19Lg %.19Lg ",lhs,rhs,sqrtl(base));
    for(auto v:res) fprintf(stderr,"%.19Lg ",sqrtl(v));
}
"""


def check(path, native, mass_moment):
    src = next(
        ast.literal_eval(a.value)
        for a in ast.parse(path.read_text()).body
        if isinstance(a, ast.Assign)
        and getattr(a.targets[0], "id", "") == "_TEMPO_REFL_CUDA"
    )
    src = f"#define TEMPO_SNOW_MASS_MOMENT {mass_moment}\n" + src.split("// Diagnostic kernel")[0]
    if native:
        prolog = """
#define NATIVE
using Scalar=float;
float init(double v,double){return v;}
double value(float x){return x;}
double tangent(float){return 0.;}
"""
    else:
        src = re.sub(r"\bfloat\b", "D", src)
        src = src.replace("log10f(", "xlog10(")
        src = re.sub(r"(?<=\d)f\b", "", src)
        for f in ("min", "max", "pow", "log"):
            src = src.replace(
                ("f" if f in ("min", "max") else "") + f + "f(", "x" + f + "("
            )
        prolog = """
using Scalar=D;
D xlog10(D a){return {std::log10(a.v),a.t/(a.v*std::log(10.))};}
D init(double v,double t){return {v,t};}
double value(D x){return x.v;}
double tangent(D x){return x.t;}
"""
    with tempfile.TemporaryDirectory() as td:
        exe = Path(td) / "reflectivity"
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
            input=prefix + prolog + src + driver,
            text=True,
            check=True,
        )
        result = subprocess.run([exe], capture_output=True, check=True)
        if native:
            arr = np.frombuffer(result.stdout, dtype=np.float32).reshape(94592, 59, 6)
            assert np.isfinite(arr).all()
            print(
                json.dumps(
                    dict(
                        shape=arr.shape,
                        snow_mass_moment=mass_moment,
                        device="cpu",
                        dtype="float32",
                        sha256=[
                            hashlib.sha256(arr[:, :, i].tobytes()).hexdigest()
                            for i in range(6)
                        ],
                    )
                ),
                flush=True,
            )
            return
        lhs, rhs, norm, *res = map(float, result.stderr.split())
        dot = abs(lhs - rhs) / max(abs(lhs), abs(rhs))
        eps = np.logspace(0, -4, 9)
        slope = float(np.polyfit(np.log10(eps), np.log10(res), 1)[0])
        print(
            json.dumps(
                dict(
                    shape=[94592, 59],
                    snow_mass_moment=mass_moment,
                    device="cpu",
                    dtype="float64",
                    lhs=lhs,
                    rhs=rhs,
                    dot=dot,
                    norm=norm,
                    eps=eps.tolist(),
                    residual=res,
                    slope=slope,
                )
            ),
            flush=True,
        )
        assert dot <= 1.0e-13 and 1.97 < slope < 2.03


if __name__ == "__main__":
    for native in (True, False):
        for mass_moment in (1, 0):
            check(Path(sys.argv[1]), native, mass_moment)
