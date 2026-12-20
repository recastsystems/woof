"""Area-weighted one-hour reductions from experimental budget JSON lines.

Use one invocation per grid. Inputs must cover the same steps on all ranks.
Positive fluxes enter storage. A transfer is measured at a stage transition.
Only a separately observed flux/source can produce a residual. A proxy
omits physical terms and does not test closure.
"""
import argparse
from collections import defaultdict
import csv
import gzip
import json
import math
from pathlib import Path

WATER = ('qv','qc','qr','qi','qs','qg','qh')
LV, LF = 2.5e6, 3.34e5
EPS = 2.**-23


def expand_zero_tracers(row):
    """Restore the skipped flux groups in a limited transport trace.

    species_work_plan copies the first zero tracer when the integer OR
    of all old, stage and source words for another tracer is zero.
    Such copies bypass the limiter callbacks. Reject a partial group
    or contradictory observations instead of filling individual holes.
    """
    if row["event"] != "step" or "owned.stock.dry" not in row:
        return row
    zones = [k[:-len(".stock.dry")] for k in row if k.endswith(".stock.dry")]
    for field in WATER:
        if "outer."+field not in row:
            continue
        keys = [zone+"."+tag+"."+field for zone in zones
                for tag in ("source", "flux", "stock", "delta", "density")]
        if all(k in row for k in keys):
            continue
        required = ("outer", "sources", "preadjust")
        if (any(k in row for k in keys)
                or any(row.get(tag+"."+field) != 0. for tag in required)):
            raise ValueError(f"incomplete {field} limiter trace at step {row['step']}")
        row.update(dict.fromkeys(keys, 0.))
    return row


def load(path):
    read = gzip.open if path.suffix == '.gz' else open
    rows = []
    with read(path, 'rt') as f:
        for r in map(json.loads, f):
            if not all(math.isfinite(v) for k,v in r.items() if k != "event"):
                raise ValueError("invalid value in "+str(path))
            rows.append(expand_zero_tracers(r))
    if not rows:
        raise ValueError("empty "+str(path))
    return rows


def combine(inputs):
    for parts in zip(*inputs, strict=True):
        r=parts[0]
        for p in parts:
            for k in ('start','dt','step','event'):
                if p.get(k) != r.get(k):
                    raise ValueError('rank clocks or events differ')
            # A face is either physical or internal on each individual rank.
            if {k for k in p if not k.startswith(('seam.','boundary.west','boundary.east','boundary.south','boundary.north'))} != {
                    k for k in r if not k.startswith(('seam.','boundary.west','boundary.east','boundary.south','boundary.north'))}:
                raise ValueError('inconsistent rank observations')
            if p['area_m2'] <= 0 or p['dt'] <= 0:
                raise ValueError('nonpositive area or timestep')
        area=math.fsum(x['area_m2'] for x in parts)
        keys=set.union(*(set(p) for p in parts))
        out={k: r[k] for k in ('event','start','step','dt') if k in r}
        for k in keys-out.keys()-{'n','area_m2'}:
            if k=='other_word_changes':
                out[k]=sum(p[k] for p in parts)
            else:
                out[k]=math.fsum(p.get(k,0.)*p['area_m2'] for p in parts)/area
                if k.startswith(('owned.flux.', 'seam.')):
                    out['abs.'+k]=math.fsum(abs(p.get(k,0.))*p['area_m2'] for p in parts)/area
        out['area_m2']=area
        yield out


def align(rows):
    events={}
    frames={}
    steps=[]
    for r in rows:
        kind=r['event']
        if kind=='frame':
            if r['step'] in frames: raise ValueError('duplicate frame')
            frames[r['step']]=r
        elif kind=='step':
            if 'step' in r and r['step']!=len(steps)+1:
                raise ValueError('step gap or duplicate')
            steps.append(r)
        elif kind.startswith('before_'):
            if kind[7:] in events: raise ValueError('unpaired feedback')
            events[kind[7:]]=r
        elif kind.startswith('after_'):
            before=events.pop(kind[6:])
            for k,v in r.items():
                if k.startswith('parent.'):
                    key=kind[6:]+k[6:]
                    steps[-1][key]=steps[-1].get(key,0.) + (v-before[k])
        else:
            raise ValueError(kind)
    if events or not steps: raise ValueError('unfinished feedback or no steps')
    return steps, frames


def sumq(r, group):
    return math.fsum(r.get(group+'.'+q,0.) for q in WATER)


def energy(r, group, f):
    return (f['enthalpy'] + f.get('potential',0.) + f.get('ke',0.)
            + f.get('ke_east',0.) + f.get('ke_north',0.)
            + LV*r[group+'.qv'] - LF*sum(r.get(group+'.'+q,0.) for q in ('qi','qs','qg','qh')))


def window(rows, ishex, ranks, hour, frame, previous):
    # Components are (delta, source, residual, screen, screen squared, max absolute step residual).
    table=defaultdict(lambda: [0.,0.,0.,0.,0.,0.])
    # Keep the gross errors as well as their signed sum. Equal and opposite
    # errors at different steps should not be reported as a clean hour.
    counts = defaultdict(int)
    failures = defaultdict(int)
    gross = defaultdict(float)
    excess = defaultdict(float)
    units={}
    def add(name, species, delta, source=None, stock=0., kind='test', unit='kg/m2'):
        key=(name,species)
        tag=('transfer' if source is None else kind, unit)
        if key in units and units[key]!=tag:
            raise ValueError('mixed semantics '+str(key))
        units[key]=tag
        counts[key] += 1
        x=table[key]
        x[0]+=delta
        if source is None:return
        x[1]+=source
        err=delta-source
        x[2]+=err
        floor=EPS*(abs(stock)+abs(source)+abs(delta))
        if unit == 'words':
            floor = 0.
        failures[key] += int(abs(err) > floor)
        gross[key] += abs(err)
        excess[key] = max(excess[key], abs(err) - floor)
        x[3]+=floor
        x[4]+=floor*floor
        x[5]=max(x[5],abs(err))

    species=[s for s in WATER if 'initial.'+s in rows[0]]
    for r in rows:
        g=r.get
        dt=r['dt']
        if 'other_word_changes' in r:
            add('shadow','other_word_changes',r['other_word_changes'],0.,unit='words')
        surface='surface' if ishex else 'final'
        def sf(k):return g(surface+'.'+k,0.)
        def val(tag,k):
            return sumq(r,tag) if k=='water' else g(tag+'.'+k,0.)
        def diff(b,a,k):return val(b,k)-val(a,k)
        def flux(label,k):
            return math.fsum(val(label+'.'+edge,k) if k!='dry' else g(label+'.'+edge,0.)
                             for edge in ('west','east','south','north'))
        last='microphysics' if ishex and 'microphysics.qv' in r else 'final'
        before='prepared' if ishex else 'boundary'
        rain=sf('rainncv')
        cloud=sf('cloudncv')
        conv=sf('raincv') if ishex else diff('final','initial','rainc')
        qfx=sf('qfx')*dt
        for counter in ('rainnc','cloudnc'):
            key=surface+'.'+counter
            if key not in r or key+'v' not in r:continue
            baseline=previous.get(key) if ishex and previous else g('initial.'+counter)
            if baseline is not None:
                add('surface accumulator',counter,sf(counter)-baseline,sf(counter+'v'),baseline)
        external_water=None
        for name,unit in (("heat","J/m2"),("work","J/m2"),("normal","kg/(m s)"),("vapor","kg/m2")):
            if "coupling.actual."+name not in r:continue
            def measured(tag):return r["coupling."+tag+"."+name]
            add("physics assembly",name,measured("actual"),measured("expected"),measured("magnitude"),unit=unit)
            add("physics assembly absolute error",name,measured("abs_error"),0.,measured("magnitude"),unit=unit)
            for label in ("pbl","cu"):
                if "coupling."+label+"."+name in r:
                    add("edge "+label,name,measured(label),unit=unit)
        for k in ('rainncv','snowncv','graupelncv','hailncv','cloudncv'):
            if surface+'.'+k in r:add('ground',k,sf(k))
        if surface+'.rainncv' in r:
            add('ground','liquid',rain-sf('snowncv')-sf('graupelncv')-sf('hailncv'))
        add('ground','convective',conv)
        if surface+'.qfx' in r:add('surface','upward_water',qfx)
        for k in ('hfx','lh','grdflx','swdnt','swupt','swdnb','swupb','lwdnt','lwupt','lwdnb','lwupb'):
            if surface+'.'+k in r:add('surface',k,sf(k)*dt,unit='J/m2')
        for k in ['dry',*species,'water']:
            initial=val('initial',k)
            outer=val('outer',k)
            add('outer physics',k,outer-initial)
            feedback=val('commit',k)+val('finalize',k)
            for name in ('commit','finalize'):
                if name+'.dry' in r:add('feedback '+name,k,val(name,k))
            if previous:
                gap=initial-val_previous(previous,k)
                add('between steps',k,gap,0.,initial)
            else:
                gap=0.
            if ishex:
                for cut in ('owned','active','relax','interior','specified','core','blend'):
                    if cut+'.area' not in r:continue
                    label = cut
                    if 'interior.area' not in r:
                        # The original observer sampled only a pair of inner rings.
                        label = {'active':'mask 0 to 2', 'relax':'mask 1 to 2'}.get(cut, cut)
                    face=val(cut+'.flux',k)
                    if k=='dry':
                        stock=g(cut+'.stock.dry',outer*g(cut+'.area'))
                        direct=cut+'.source.dry' in r or cut=='owned'
                        source=g(cut+'.source.dry',val('sources',k)*g(cut+'.area'))
                        add(label+' dynamics',k,val(cut+'.delta',k),face+source,stock,
                            'test' if direct else 'proxy')
                    if cut+'.target.dry' in r:
                        if k=='dry':
                            add(label+' target mass',k,val(cut+'.target',k),face,stock)
                        else:
                            add(label+' transport',k,val(cut+'.delta',k),face+val(cut+'.source',k),val(cut+'.stock',k))
                            add(label+' density replacement',k,val(cut+'.density',k),0.,val(cut+'.stock',k))
                    if cut=='owned' and ranks>1:
                        add('seam cancellation',k,face,0.,val('abs.owned.flux',k))
                if 'preadjust.qv' in r:
                    if 'owned.target.dry' in r and k!='dry':
                        add('specified copyback',k,diff('preadjust','outer',k)-val('owned.delta',k)-val('owned.density',k))
                    add('boundary adjustment',k,diff('prehalo' if 'prehalo.qv' in r else 'transport','preadjust',k))
                if 'prehalo.qv' in r:
                    add('scalar halo exchange',k,diff('transport','prehalo',k),0.,outer)
                if 'pre_exchange.qv' in r:
                    add('step halo exchange',k,diff('final','pre_exchange',k),0.,outer)
                if before+'.qv' in r:
                    add('transport clamp',k,diff(before,'transport',k),0.,outer)
                if k!='dry' and 'negative.qv' in r:
                    for zone in ('', 'interior','relax','specified'):
                        prefix = zone+'.' if zone else ''
                        title = zone+' ' if zone else ''
                        if prefix+'negative.qv' not in r:continue
                        stock=val(prefix+'transport',k)
                        if zone and prefix+'preadjust.qv' in r:
                            add(title+'boundary adjustment',k,stock-val(prefix+'preadjust',k))
                        add(title+'clamp accounting',k,val(prefix+'prepared',k)-stock,
                            val(prefix+'negative',k),stock)
                if last!='final':add('after microphysics',k,diff('final',last,k),0.,outer)
                if k!='dry' and 'owned.target.dry' in r:
                    add('transport source handoff',k,val('owned.source',k),val('sources',k),val('sources',k))
            else:
                edge,seam=flux('boundary',k),flux('seam',k)
                add('boundary forcing',k,g('rmu',0.) if k=='dry' else val('forcing',k))
                add('boundary flux',k,edge)
                if ranks>1:add('seam cancellation',k,seam,0.,flux('abs.seam',k))
                if k=='dry':
                    add('dynamics',k,diff('transport','outer',k),edge+seam+g('rmu',0.),outer)
                else:
                    held=sum(val(tag,k) for tag in ('fixed','forcing','physics'))
                    add('transport update',k,diff('transport','outer',k),val('advection',k)+held,outer)
                    if 'boundary.west.qv' in r:
                        add('advection vs faces',k,val('advection',k),edge+seam,outer)
                        add('transport',k,diff('transport','outer',k),edge+seam+held,outer)
                    add('fixed source',k,val('fixed',k))
                add('boundary adjustment',k,diff('boundary','transport',k))
            if k!='dry':
                schemes=('pbl','convection') if ishex else ('pbl','cumulus','shallow')
                if 'pbl.qv' in r:
                    for tag in schemes:
                        if tag+'.qv' in r:add('held '+tag,k,val(tag,k))
                    add('source assembly',k,val('sources' if ishex else 'physics',k),
                        sum(val(tag,k) for tag in schemes),sum(abs(val(tag,k)) for tag in schemes))
            if before+'.qv' in r:
                if k=='water' and surface+'.rainncv' in r:
                    add('microphysics with fallout',k,diff(last,before,k),-rain-cloud,outer)
                    add('microphysics excluding cloud',k,diff(last,before,k),-rain,outer,'counterfactual')
                elif k=='dry':add('microphysics',k,diff(last,before,k),0.,outer)
                else:add('microphysics',k,diff(last,before,k))
            net=diff('final','initial',k)+feedback+gap
            add('observed net',k,net)
            if ishex and k in ('water','dry'):
                imposed=0.
                if 'preadjust.qv' in r:
                    # Post-FCT overwrites. The density mismatch remains a separate
                    # discrepancy and is not credited to external forcing.
                    imposed=diff('prehalo' if 'prehalo.qv' in r else 'transport','preadjust',k)
                    if k=='water' and 'owned.target.dry' in r:
                        imposed+=diff('preadjust','outer',k)-val('owned.delta',k)-val('owned.density',k)
                    add('regional imposed change',k,imposed)
                external=imposed+(val('sources',k) if k=='dry' else qfx-rain-cloud-conv)
                if 'active.area' in r:
                    # A regional perimeter need not cancel. The global seam
                    # test remains separate and never counts as open forcing.
                    external += val('owned.flux', k)
                    add('regional perimeter', k, val('owned.flux', k))
                if k=='water':external_water=external
                add('atmosphere external',k,net,external,initial,'proxy')
            if not ishex and 'boundary.west.qv' in r and k in ('water','dry'):
                external=flux('boundary',k)+diff('boundary','transport',k)+feedback
                external+=g('rmu',0.) if k=='dry' else val('forcing',k)+val('fixed',k)+qfx-rain-cloud-conv
                add('atmosphere external',k,net,external,initial,'proxy')
                if k=='water':external_water=external
        if surface+'.qfx' in r and 'pbl.qv' in r:
            add('PBL vs evaporation','water',sumq(r,'pbl'),qfx,sumq(r,'initial'),'proxy')
        cu='convection' if ishex else 'cumulus'
        if cu+'.qv' in r:
            add('convection vs precipitation','water',sumq(r,cu),-conv,sumq(r,'initial'),'proxy')
        for tag in ('pbl','cumulus','shallow','radiation','sw','lw','convection'):
            for k in ('east','north','heat'):
                if tag+'.'+k in r:
                    add('held '+tag,k,val(tag,k),unit='J/m2' if k=='heat' else 'kg/(m s)')
        for k in ('sw','lw'):
            if k+'.heat' in r and all(surface+'.'+k+key in r for key in ('dnt','upt','dnb','upb')):
                src=dt*(sf(k+'dnt')-sf(k+'upt')-sf(k+'dnb')+sf(k+'upb'))
                add('radiation '+k,'heat',val(k,'heat'),src,0.,'proxy','J/m2')
        if 'prepared.enthalpy' in r and 'microphysics.enthalpy' in r:
            add('microphysics enthalpy','heat',diff(last,before,'enthalpy'),
                -LV*diff(last,before,'qv')+LF*(sum(diff(last,before,q) for q in ('qi','qs','qg','qh'))+
                sf('snowncv')+sf('graupelncv')+sf('hailncv')),val(before,'enthalpy'),'proxy','J/m2')
        if 'final.land_noahres' in r:
            add('Noah diagnosed imbalance','heat',val('final','land_noahres')*dt,unit='J/m2')
        if 'final.land_glacier_soil' in r:
            add('glacier placeholder','soil',diff('final','initial','land_glacier_soil'))
        if 'final.land_soil' in r:
            dz=sum(diff('final','initial','land_'+q) for q in ('soil','canwat','snow'))
            for q in ('soil','canwat','snow','sfcrunoff','udrunoff','acrunoff'):
                if 'final.land_'+q in r:add('land stock change',q,diff('final','initial','land_'+q))
            runoff=sum(diff('final','initial','land_'+q) for q in ('sfcrunoff','udrunoff'))
            forcing=val('initial','land_rainncv')+val('initial','land_raincv')-val('final','land_qfx')*dt-runoff
            add('land previous rain','water',dz,forcing,val('initial','land_soil'),'proxy')
            if external_water is not None and 'final.land_rainncv' in r and 'final.land_qfx' in r:
                # A pending precipitation reservoir spans the atmosphere/land
                # scheduling lag. Cloud fallout is a separate ground sink.
                pending=sum(diff('final','initial','land_'+q) for q in ('rainncv','raincv'))
                add('land rain waiting for next call','water',pending)
                land_rain=val('final','land_rainncv')+val('final','land_raincv')
                add('atmosphere and land with pending rain','water',net+dz+pending,
                    external_water+land_rain-val('final','land_qfx')*dt-runoff,
                    val('initial','water')+val('initial','land_soil'),'proxy')
        previous=r
    if frame:
        f0,f1=frame
        for k in ('east','north'):
            held=sum(table.get(('held '+tag,k),[0.])[0] for tag in ('pbl','cumulus','shallow','convection'))
            add('momentum less held','momentum_'+k,f1[k]-f0[k],held,f0[k],'proxy','kg/(m s)')
        e0=energy(rows[0],'initial',f0)
        e1=energy(rows[-1],'final',f1)
        heating=sum(table.get(('held '+tag,'heat'),[0.])[0] for tag in ('pbl','sw','lw','cumulus','shallow','convection'))
        heating+=LV*table.get(('surface','upward_water'),[0.])[0]
        add('moist energy less held','heat',e1-e0,heating,e0,'proxy','J/m2')
    seconds=math.fsum(r['dt'] for r in rows)
    for key,values in sorted(table.items()):
        component,species=key
        kind,unit=units[key]
        delta,src,res,bound,sq,worst=values
        test=kind!='transfer'
        power=LV/seconds if unit=='kg/m2' and species!='dry' else (1./seconds if unit=='J/m2' else None)
        yield dict(hour=hour,steps=len(rows),seconds=seconds,component=component,field=species,kind=kind,unit=unit,
                   observations=counts[key],steps_above=failures[key] if kind=='test' else '',
                   sum_abs_error=gross[key] if test else '',max_excess=excess[key] if test else '',
                   delta=delta,source=src if test else '',residual=res if test else '',
                   rate_per_s=res/seconds if test else '',max_step=worst if test else '',screen=bound if test else '',
                   rss=math.sqrt(sq) if test else '',above=(int(abs(res)>bound) if kind=='test' else ''),
                   W_m2=res*power if test and power else '',delta_W_m2=delta*power if power else '')


def val_previous(p,k):
    return sum(sumq(p,a) if k=='water' else p.get(a+'.'+k,0.) for a in ('final','commit','finalize'))


def reduce(paths):
    paths=list(paths)
    if len({p.resolve() for p in paths}) != len(paths):
        raise ValueError('duplicate rank input')
    steps,frames=align(combine([load(p) for p in paths]))
    ishex='step' in steps[0]
    cut=0
    emitted=0
    elapsed=0.
    for i,r in enumerate(steps,1):
        if not ishex and abs(r['start']-elapsed)>.1:
            raise ValueError(f"clock discontinuity at {i}: {r['start']}, expected {elapsed}")
        elapsed+=r['dt']
        target=(emitted+1)*3600
        if elapsed<target-.05:continue
        if elapsed>target+.05:
            raise ValueError('hour not on a time-step boundary')
        pair=None
        if cut in frames and i in frames:pair=(frames[cut],frames[i])
        if not ishex:
            pair=tuple({k.split('.')[1]:v for k,v in row.items() if k.startswith(tag+'.')}
                       for row,tag in ((steps[cut],'initial'),(r,'final')))
        emitted+=1
        yield from window(steps[cut:i],ishex,len(paths),emitted,pair,steps[cut-1] if cut else None)
        cut=i
    if cut!=len(steps):raise ValueError('partial last hour')


if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('out',type=Path)
    a.add_argument('inputs',nargs='+',type=Path)
    args=a.parse_args()
    rows=list(reduce(args.inputs))
    with args.out.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(args.out,len(rows),'rows',sum(r['above']==1 for r in rows),'above screen')
