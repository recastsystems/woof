"""Host replay of Noah's packed surface driver on full land masks.

Use atmospheric and land fields from a forecast history. Hold forcing
constant, using the accumulated rain divided by forecast lead as input.
Recover two pressure interfaces using the surface and first mass level.
Use zero bulk Richardson number and diagnose saturation from level one.
This isolates the land solver and does not replay the surface layer.
"""
import argparse
import ctypes
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

import netCDF4
import numpy as np

from woof.hex.mpasphys import noah_v842 as noah


HOST = """
#include <cmath>
#define __device__
#define __global__
#define AD(a,b) ((a)+(b))
#define SU(a,b) ((a)-(b))
#define MU(a,b) ((a)*(b))
#define DV(a,b) ((a)/(b))
#define __fsqrt_rn sqrtf
#define r_log logf
#define r_exp expf
#define r_atan atanf
#define r_log10 log10f
#define r_pow powf
static thread_local double* obs;
"""


def compile_driver(tmp, trace):
    src = noah._CORE_CUDA
    entry = noah._ENTRY_CUDA.split('void replay_driver(', 1)[1].split('\n}', 1)[0]
    entry = 'extern "C" void launch(' + entry + '\n}}'
    device = 'int c=blockIdx.x*blockDim.x+threadIdx.x;if(c>=n)return;'
    assert entry.count(device) == 1
    entry = entry.replace('int n){', 'int n, double* a){').replace(
        device, 'for(int c=0;c<n;c++){ obs=a+21*c;')
    if trace:
        # The first pass of the two-stage solver writes a provisional
        # moisture column. Only the last pass commits its moisture floor.
        def insert(marker, before):
            nonlocal src
            assert src.count(marker) == 1, marker
            src = src.replace(marker, before+'\n'+marker)
        insert('SMC[(K)-(1)] = noah_max(noah_min(STOT,SMCMAX)',
               'if(K==1) obs[0]=0; obs[0]+=1000.*DDZ*fmax(0.,double(.02f)-STOT);')
        for line in (222, 1071):
            insert('SNEQV = 0x1.99999a0000000p-4f; // module_sf_noahlsm_glacial_only.F:'+str(line),
                   'obs[1]+=1000.*(double(.1f)-SNEQV);')
        insert('SNEQV = 0x0.0p+0f; // module_sf_noahlsm.F:508', 'obs[2]-=1000.*SNEQV;')
        for var in ('ESD', 'SNEQV'):
            insert(f'{var} = noah_max(0x0.0p+0f,SU({var},ESNOW2));',
                   f'obs[2]+=1000.*fmax(0.,double(ESNOW2)-{var});')
        insert('ESD = 0x0.0p+0f; // module_sf_noahlsm.F:3292',
               'obs[2]+=1000.*(double(ESNOW2)-ESD);')
        insert('SNEQV = 0x0.0p+0f; // module_sf_noahlsm_glacial_only.F:1006',
               'obs[2]+=1000.*(double(ESNOW2)-SNEQV);')
        insert('SMC[(NS)-(1)] = 0x1.0000000000000p+0f; // module_sf_noahdrv.F:1149',
               'obs[3]+=1000.*DZS[NS-1]*(1.-SMC[NS-1]);')
        # Measure the linearized skin equation before any clipping at
        # freezing. RR contains the first-order radiative coefficient and
        # a precipitation heat capacity. Snow has explicit fluxes as well.
        def skin(t, k, latent, precipitation):
            return f"""
{{
    double ts={t}, conductance={k};
    obs[13]=double(EMISSI)*SIGMA*T24;
    obs[14]=RCH*(double(RR)-1.)*(ts-SFCTMP);
    obs[15]=RCH*(ts-TH2);
    obs[16]=conductance*(ts-STC[0]);
    obs[17]={latent};
    obs[18]={precipitation};
    obs[19]=RCH*(RR*(fabs(ts)+fabs(SFCTMP))+fabs(TH2)+fabs(SFCTMP))
            +conductance*(fabs(ts)+fabs(STC[0]))+fabs(FDOWN)+fabs(obs[13])
            +fabs(obs[17])+fabs(obs[18]);
    obs[20]=1.;
}}"""
        insert('FLX1 = MU(MU(CPH2O,PRCP),SU(T1,SFCTMP)); // module_sf_noahlsm.F:2192',
               skin('T1','DF1/(-.5*ZSOIL[0])','double(BETA)*EPSCA*RCH','0.'))
        for pos in ('noahlsm.F:3254','noahlsm_glacial_only.F:964'):
            insert('if ((T12 <= TFREEZ)) { // module_sf_'+pos,
                   skin('T12','double(DF1)/DTOT','ETANRG','double(FLX1)+FLX2'))
        insert('if (UA_PHYS) { // module_sf_noahdrv.F:1304', '''
obs[4]=SOLNET; obs[5]=LWDN; obs[6]=-SHEAT; obs[7]=SSOIL; obs[8]=-ETA;
obs[9]=-double(EMISSI)*STBOLT*pow(double(T1),4);
obs[10]=-FLX1; obs[11]=-FLX2; obs[12]=-FLX3;''')
    path = tmp / ('trace.so' if trace else 'original.so')
    subprocess.run(['c++','-O2','-ffp-contract=off','-std=c++17','-fPIC','-shared',
                    '-x','c++','-','-o',str(path)], check=True,
                   input=HOST+src+entry, text=True)
    f = ctypes.CDLL(str(path)).launch
    f.argtypes = [ctypes.c_void_p]*4+[ctypes.c_int,ctypes.c_void_p]
    f.restype = None
    return f


def get_tables(tmp, resources, decoder, model):
    for name, sha in noah.TABLE_FILE_SHA256.items():
        f = resources / name
        if not f.exists():
            f = resources / sha / name
        assert hashlib.sha256(f.read_bytes()).hexdigest() == sha
        (tmp/name).symlink_to(f.resolve())
    return noah.load_tables(tmp,model,'STAS',decoder=decoder,device=np)[0]


def prepare(init, history, dt, lead, cold_soil):
    for name in ('indexToCellID','latCell','lonCell'):
        np.testing.assert_array_equal(init[name][:].astype(history[name].dtype), history[name][:])
    def h(k):
        return np.asarray(history[k][:]).squeeze()
    def i(k):
        return np.asarray(init[k][:]).squeeze()
    model = i('mminlu').tobytes().strip(b' \x00').decode()
    assert model == 'MODIFIED_IGBP_MODIS_NOAH'
    n = len(h('xland'))
    x = np.zeros((n,79),'f')
    ix = np.zeros((n,7),'i')
    x[:,0:2] = np.diff(h('zgrid')[:,:3],axis=1)
    x[:,2:4] = h('qv')[:,:2]
    p = h('pressure')[:,:2]
    x[:,4] = h('surface_pressure')
    x[:,5] = 2*p[:,0]-x[:,4]
    t = h('theta')[:,:2]*(p/1.e5)**(287./1004.5)
    x[:,6:8] = t
    es = 611.2*np.exp(17.67*(t[:,0]-273.15)/(t[:,0]-29.65))
    x[:,13] = .622*es/(p[:,0]-es)
    x[:,14] = h('gsw')/(1-h('sfc_albedo'))
    mapping = {8:'skintemp',21:'sfc_albedo',22:'sfc_albbck',28:'sfc_emiss',29:'sfc_emibck'}
    for col in [8,9,10,11,12,15,*range(16,32),46,47,48,49,50,52,53,59,60,*range(63,68),74]:
        x[:,col] = h(mapping.get(col,noah.COLUMN_LAYOUTS['driver']['float'][col].lower()))
    rain = h('rainnc') + h('rainc')
    x[:,32] = rain*dt/(lead*3600)
    x[:,33] = dt
    x[:,34:38] = [.1,.3,.6,1.]
    x[:,38:42] = h('smois')
    x[:,42:46] = h('tslb')
    x[:,51] = np.divide(h('snownc'),rain,out=np.zeros(n,'f'),where=rain>0)
    x[:,55:59] = h('sh2o')
    if cold_soil:
        x[:,38:42] = i("smois")
        x[:,42:46] = i("tslb")
        x[:,55:59] = i("sh2o")
    x[:,61] = i('shdmin')
    x[:,62] = i('shdmax')
    x[:,68:72] = h('smcrel')
    x[:,72] = .02
    ix[:,0] = i('ivgtyp')
    ix[:,1] = i('isltyp')
    ix[:,2:] = [13,int(i('isice_lu')),2,1,1]
    weight = h('areaCell').astype('d')
    weight /= weight.sum()
    land = x[:,26]==1
    assert land.any() and np.isfinite(x[land]).all()
    return model, n, weight[land], x[land], ix[land]


def run(a, tmp):
    with netCDF4.Dataset(a.init) as init, netCDF4.Dataset(a.history) as history:
        model,n,weight,x,ix = prepare(init,history,a.dt,a.lead,a.cold_soil)
    tabs = get_tables(tmp,a.tables,a.decoder,model)
    run_columns(a, tmp, n, weight, x, ix, tabs)


def run_columns(a, tmp, n, weight, x, ix, tabs):
    original = compile_driver(tmp,False)
    traced = compile_driver(tmp,True)
    status = np.empty(len(x),'i')
    def apply(driver,v,j):
        trace = np.zeros((len(x),21),'d')
        driver(v.ctypes.data, j.ctypes.data, tabs.ctypes.data, status.ctypes.data,
               len(v),trace.ctypes.data)
        assert not status.any(), np.unique(status, return_counts=True)
        assert np.isfinite(v).all() and np.isfinite(trace).all()
        return trace
    assert a.dt > 0 and 3600 % a.dt == 0 and a.lead > 0 and a.hours >= 0
    steps = 3600//a.dt if a.hours else 1
    active = x[:,27] < x[:,72]
    failed = False
    for hour in range(1,max(a.hours,1)+1):
        yi = x.astype('d')
        acc = np.zeros((len(x),17),'d')
        skin = np.zeros((len(x),9),'d')
        other = tested = 0
        for step in range(steps):
            ix[:,4] = step+2+(hour-1)*steps
            v, j = x.copy(), ix.copy()
            apply(original,v,j)
            sample = apply(traced,x,ix)
            acc[:,:13] += sample[:,:13]
            np.testing.assert_array_equal(sample[:,20],active)
            # Negative control removes the slope from the independent
            # equation only. The physical flux output remains unchanged.
            if a.omit_slope:
                sample[:,14] = 0.
            solve = sample[:,4]+sample[:,5]-sample[:,13:19].sum(axis=1)
            skin[:,:7] += sample[:,13:20]
            skin[:,7] += solve
            skin[:,8] += abs(solve)
            other += np.count_nonzero(v.view('u4')!=x.view('u4')) + np.count_nonzero(ix!=j)
            tested += v.size+j.size
            assert other == 0
            acc[:,13] += x[:,10].astype('d')*a.dt
            acc[:,14] += x[:,74]
            acc[:,15] += x[:,32]
            ta = x[:,6].astype('d')
            ts = x[:,8].astype('d')
            acc[:,16] -= active*x[:,28].astype('d')*5.67e-8*(ts**4-ta**4-4*ta**3*(ts-ta))
        dz = yi[:,34:38]*1000
        delta = x-yi
        soil = (delta[:,38:42]*dz).sum(axis=1)
        water = soil+delta[:,46]+delta[:,47]
        runoff = delta[:,18]+delta[:,19]
        # For sea ice the land driver returns without consuming rain
        # or updating NOAHRES or QFX. Keep those outside its ledger.
        skipped = (~active)*(acc[:,15]-acc[:,13])
        forcing = active*(acc[:,15]-acc[:,13])-runoff
        corrections = acc[:,:4].sum(axis=1)
        raw = water-forcing
        error = raw if a.omit_resets else raw-corrections
        stock = (yi[:,38:42]*dz).sum(axis=1)+yi[:,46]+yi[:,47]
        eps = 2.**-23
        scale = eps*(abs(stock)*steps + abs(water)+abs(forcing)+abs(corrections))
        heat = acc[:,4:13].sum(axis=1)/steps
        discrepancy = heat-active*acc[:,14]/steps
        heat_scale = eps*abs(acc[:,4:13]).sum(axis=1)/steps
        def mean(q):
            return float(weight@q)
        linear = weight @ skin/steps
        # Changes from the provisional solve to the reported fluxes.
        # Show sensible and ground separately since snow may cap T1.
        def shift(i, j):
            return float(linear[i]+mean(acc[:,j])/steps)
        emitted = shift(0,9)
        sensible = shift(2,6)
        ground = shift(3,7)
        latent = shift(4,8)
        precip = linear[5]+mean(acc[:,10:13].sum(axis=1))/steps
        np.testing.assert_allclose(mean(heat), linear[7]+emitted+linear[1]+sensible+
                                   ground+latent+precip, atol=1e-9, rtol=0.)
        solve_limit = eps*linear[6]
        row = dict(file=a.history.name,n=n,land=len(x),land_fraction=weight.sum(),
                   dt=a.dt,steps=steps,hour=hour if a.hours else None,
                   cold_soil=a.cold_soil,lead=a.lead,omit_resets=a.omit_resets,words=tested,changed=int(other),
                   soil=mean(soil),snow=mean(delta[:,46]),canopy=mean(delta[:,47]),
                   precipitation=mean(active*acc[:,15]),qfx=mean(active*acc[:,13]),surface_runoff=mean(delta[:,18]),
                   underground_runoff=mean(delta[:,19]),storage=mean(water),forcing=mean(forcing),
                   raw_mm=mean(raw),raw_W_m2=mean(raw)*2.5e6/(steps*a.dt),
                   source_mm=mean(corrections),error_mm=mean(error),abs_error_mm=mean(abs(error)),
                   error_W_m2=mean(error)*2.5e6/(steps*a.dt),screen_mm=mean(scale),
                   excess_cells=int((abs(error)>scale).sum()),peak_mm=float(max(abs(error))),
                   lw_curvature=mean(acc[:,16])/steps,
                   omitted_slope=a.omit_slope,skin_solve=linear[7],
                   skin_abs=linear[8],skin_screen=solve_limit,
                   emission_change=emitted,skin_slope=linear[1],
                   sensible_change=sensible,ground_change=ground,
                   latent_change=latent,precip_change=precip,
                   residual_heat=mean(heat),abs_heat=mean(abs(heat)),heat_screen=mean(heat_scale),
                   sea_ice=int(sum(~active)),skipped_mm=mean(skipped),noahres=mean(active*acc[:,14])/steps,diagnostic_error=mean(discrepancy),
                   diagnostic_abs_error=mean(abs(discrepancy)))
        for k,label in enumerate(('soil_floor','glacier_snow_floor','snow_reset','glacier_soil_reset',
                                  'solar','longwave','sensible','ground','latent','thermal','flx1','flx2','flx3')):
            row[label] = mean(acc[:,k])/(1 if k<4 else steps)
            if k<4:
                row[label+'_cells'] = int(np.count_nonzero(acc[:,k]))
        for key, condition in (("glacier",ix[:,0]==ix[:,3]),("snow",yi[:,46]>0),("dew",acc[:,13]<0),
                               ("frost",x[:,51]>.5),("rain",acc[:,15]>0),("dry",acc[:,15]==0)):
            mask = condition & active
            row[key+'_residual'] = mean(error*mask)
            row[key+'_abs'] = mean(abs(error)*mask)
        peaks = np.flatnonzero(abs(error)>scale)
        row['largest_cells'] = [dict(land_row=int(i),storage=water[i],forcing=forcing[i],
                                      reset=corrections[i],residual=error[i],screen=scale[i],
                                      snow=yi[i,46],rain=acc[i,15],qfx=acc[i,13],runoff=runoff[i])
                                for i in peaks[np.argsort(-abs(error[peaks]))[:5]]]
        print(json.dumps(row,allow_nan=False),flush=True)
        failed |= (abs(mean(error)) > mean(scale) or mean(abs(discrepancy)) > mean(heat_scale)
                   or linear[8] > solve_limit)
    assert not failed, 'unbalanced water or inconsistent energy diagnostic'


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('init',type=Path)
    p.add_argument('history',type=Path)
    p.add_argument('tables',type=Path)
    p.add_argument('--decoder',default=shutil.which('table_decode'))
    p.add_argument('--dt',type=int,required=True)
    p.add_argument('--lead',type=float,required=True)
    p.add_argument('--cold-soil',action='store_true',
                   help='substitute init soil for saved soil while retaining the atmospheric forcing')
    p.add_argument('--omit-resets',action='store_true')
    p.add_argument('--omit-slope',action='store_true')
    p.add_argument('--hours',type=int,default=0)
    with tempfile.TemporaryDirectory() as tmp:
        run(p.parse_args(), Path(tmp))
