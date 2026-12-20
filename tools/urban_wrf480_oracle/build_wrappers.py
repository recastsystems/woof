"""Compile the pristine WRF 4.8 Noah wrapper and exact release providers.

Only files of the WRF repository are fetched. The Noah-MP urban wrapper is not:
WRF v4.8.0's phys/noahmp gitlink is UCAR-licensed Noah-MP v5 (licences.md), so
a request for it is refused by name.
"""
from pathlib import Path
import argparse,hashlib,json,re,subprocess,urllib.request

PIN='06d4240ae989cc3e50af412bb472df3d9048783c'
NOAHMP_REFUSAL=('the WRF v4.8.0 phys/noahmp gitlink (NCAR/noahmp 5da0b241) is UCAR-licensed Noah-MP v5 '
                'and is not fetched; see licences.md')
FILES=['share/module_model_constants.F','frame/module_wrf_error.F','phys/module_sf_urban.F',
       'phys/module_bep_bem_helper.F','phys/module_sf_bep.F','phys/module_sf_bem.F',
       'phys/module_sf_bep_bem.F','phys/module_sf_noahlsm.F','phys/module_sf_noahlsm_glacial_only.F',
       'phys/module_ra_gfdleta.F','phys/module_sf_noahdrv.F']


def main():
    p=argparse.ArgumentParser();p.add_argument('out',type=Path)
    p.add_argument('--noahmp-wrapper',action='store_true',help='refused: '+NOAHMP_REFUSAL)
    a=p.parse_args()
    if a.noahmp_wrapper:raise SystemExit(NOAHMP_REFUSAL)
    out=a.out.resolve();out.mkdir(exist_ok=True)
    root=Path(__file__).resolve().parents[2];flags=['-c','-O0','-g','-cpp','-Dwrfmodel','-DEM_CORE=1','-DNMM_CORE=0','-DRWORDSIZE=4','-DIWORDSIZE=4','-DDWORDSIZE=8','-DLWORDSIZE=4','-ffree-form','-ffree-line-length-none','-fallow-argument-mismatch']
    sources=[];commands=[]
    for rel in FILES:
        raw=urllib.request.urlopen(f'https://raw.githubusercontent.com/wrf-model/WRF/{PIN}/{rel}').read()
        file=out/Path(rel).name;file.write_bytes(raw)
        sources.append({'path':rel,'sha256':hashlib.sha256(raw).hexdigest()})
    text=(out/'module_ra_gfdleta.F').read_text();found=re.search(r'^ *SUBROUTINE CAL_MON_DAY\b.*?^ *END SUBROUTINE CAL_MON_DAY',text,re.M|re.S)
    if found is None:raise ValueError('calendar helper anchor moved')
    (out/'calendar.F90').write_text('module module_ra_gfdleta\ncontains\n'+found[0]+'\nend module module_ra_gfdleta\n')
    files=[root/'tools/urban_wrf471_oracle/stub_wrf.F90',*[out/Path(r).name for r in FILES[:-2]],out/'calendar.F90',out/'module_sf_noahdrv.F']
    for i,file in enumerate(files):
        command=['gfortran',*flags,str(file)];commands.append(command)
        q=subprocess.run(command,cwd=out,text=True,capture_output=True)
        (out/f'compile-{i:02d}.log').write_text(q.stdout+q.stderr)
        if q.returncode:
            receipt={'source_commit':PIN,'sources':sources,'commands':commands,'exit':q.returncode,'failed_source':str(file)}
            (out/'receipt.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt));print((q.stdout+q.stderr)[:5000]);raise SystemExit(q.returncode)
    receipt={'source_commit':PIN,'sources':sources,'commands':commands,'exit':0}
    (out/'receipt.json').write_text(json.dumps(receipt,indent=2));print('PRISTINE_NOAH_WRAPPER_COMPILE_PASS')


if __name__=='__main__':main()
