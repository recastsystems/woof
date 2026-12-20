"""Missing fluxes, duplicated frames, opposed rank flows and partial hours."""
import json
import pytest

from hourly_budgets import reduce


def row(step=1, dt=3600., area=2.):
    x = dict(event="step", step=step, dt=dt, area_m2=area)
    for phase in ("initial","outer","transport","prepared","microphysics","final"):
        x[phase+".dry"]=10000.
        x[phase+".qv"]=9.
        x[phase+".qc"]=1. if phase not in ("microphysics","final") else .5
    x.update({"surface.rainncv":.375,"surface.cloudncv":.125,
              "surface.snowncv":.125,"surface.graupelncv":.125,
              "surface.hailncv":.0625, "owned.area":1., "owned.target.dry":0.,
              "owned.flux.dry":0., "owned.flux.qv":0., "owned.delta.dry":0.})
    return x


def table(tmp_path, *inputs):
    paths=[]
    for i,rows in enumerate(inputs):
        p=tmp_path/f"rank{i}.jsonl"
        p.write_text("".join(json.dumps(x)+"\n" for x in rows))
        paths.append(p)
    return {(r['component'],r['field']):r for r in reduce(paths)}


def test_counters_and_missing_fallout(tmp_path):
    r=row()
    a=table(tmp_path,[r])
    k='microphysics with fallout','water'
    assert a[k]['residual']==0.
    assert a['ground','liquid']['delta']==.0625
    assert a['ground','liquid']['residual']==''
    del r['surface.cloudncv']
    a=table(tmp_path,[r])
    assert a[k]['residual']==-.125
    assert a[k]['above']==1
    assert a[k]['W_m2']==pytest.approx(-.125*2.5e6/3600.)


def test_unequal_ranks(tmp_path):
    l,r=row(area=2.),row(area=4.)
    l['owned.flux.qv'],r['owned.flux.qv']=2.,-1.
    k="seam cancellation","water"
    assert table(tmp_path,[l],[r])[k]['above']==0
    r['owned.flux.qv']=0.
    got=table(tmp_path,[l],[r])[k]
    assert got['residual']==pytest.approx(2./3.)
    assert got['above']==1


def test_no_invented_hours(tmp_path):
    for inputs in (([row(2)],), ([row()], [row(2)]), ([row(dt=900.)],),
                   ([row(),row()],), ([row()], [row(),row(2)])):
        with pytest.raises(ValueError):
            table(tmp_path,*inputs)


def test_interhour_gap(tmp_path):
    a, b=row(),row(2)
    assert table(tmp_path,[a,b])["between steps","water"]["residual"]==.5


def test_parent_feedback_not_charged_twice(tmp_path):
    a,b=row(),row(2)
    for i,r in enumerate((a,b)):
        del r['step']
        r['start']=i*3600.
        r['boundary.qv'], r['boundary.qc'], r['boundary.dry']=9.,1.,10000.
        r['final.cloudncv']=.125
        r['final.rainncv']=.375
        for name in ('east','north','enthalpy','potential','ke'):
            r['initial.'+name]=r['final.'+name]=0.
    feedback=[dict(event=k,area_m2=2.,start=0.,dt=3600.,**{"parent.qc":q,"parent.dry":10000.})
              for k,q in (("before_commit",.5),("after_commit",1.))]
    got=table(tmp_path,[a,*feedback,b])
    assert got['between steps','water']['residual']==0.
    assert got['feedback commit','water']['delta']==.5


def test_regional_imposed_storage_and_land_queue(tmp_path):
    r=row()
    # The boundary adds .25 water, .375 of rain waits for land.
    r.update({"preadjust.qv":9., "preadjust.qc":1., "preadjust.dry":10000.,
              "owned.stock.qv":9., "owned.stock.qc":1.,
              "surface.qfx":0., "initial.land_rainncv":.1, "final.land_rainncv":.375,
              "initial.land_soil":12., "final.land_soil":12.1, "final.land_qfx":0.})
    for stage in ('transport','prepared','microphysics','final'):
        r[stage+'.qv']+=.25
    report=table(tmp_path,[r])
    assert report['atmosphere external','water']['source']==-.25
    key='atmosphere and land with pending rain','water'
    assert abs(report[key]['residual'])<1.e-12
    assert report[key]['source']==.125
    r['final.land_soil']-=.1
    assert report[key]['kind']=='proxy'
    assert table(tmp_path,[r])[key]['residual']==pytest.approx(-.1)


def test_surface_counter_independent_of_column_loss(tmp_path):
    a,b=row(1,1800.),row(2,1800.)
    a.update({'surface.rainnc':20.,'surface.cloudnc':12.})
    b.update({'surface.rainnc':20.375,'surface.cloudnc':12.125})
    k='surface accumulator','cloudnc'
    assert table(tmp_path,[a,b])[k]['residual']==0.
    b['surface.cloudnc']=12.
    assert table(tmp_path,[a,b])[k]['above']==1


def test_missing_rank_measurement_is_not_zero(tmp_path):
    a,b=row(),row()
    del b['final.qv']
    with pytest.raises(ValueError,match='inconsistent'):
        table(tmp_path,[a],[b])


def test_duplicate_frame_is_rejected(tmp_path):
    a=dict(event='frame',step=0,area_m2=2.,dt=3600.)
    with pytest.raises(ValueError,match='duplicate frame'):
        table(tmp_path,[a,a,row()])


def test_held_sources_with_equal_totals_can_fail_locally(tmp_path):
    r = row()
    for key, value in (("actual",1.),("expected",1.),("abs_error",.125),("magnitude",5.)):
        r["coupling."+key+".work"]=value
    t=table(tmp_path,[r])
    assert t["physics assembly","work"]["above"]==0
    local=t["physics assembly absolute error","work"]
    assert local["above"]==1 and local["W_m2"]==.125/3600.


def test_opposing_errors_in_one_hour_cannot_hide_peak(tmp_path):
    r, s = row(1, 1800.), row(2, 1800.)
    r['surface.rainncv'] += .125
    s['surface.rainncv'] -= .125
    key='microphysics with fallout', 'water'
    out=table(tmp_path,[r, s])[key]
    assert out['residual'] == out['above'] == 0
    assert out['observations'] == out['steps_above'] == 2
    assert out['sum_abs_error'] == .25
    assert out['max_step'] == .125
    assert out['max_excess'] > .124


def test_repeated_rank_path_cannot_double_area(tmp_path):
    p = tmp_path/'same.jsonl'
    p.write_text(json.dumps(row())+'\n')
    with pytest.raises(ValueError, match='duplicate rank'):
        list(reduce([p, p]))


def test_sample_count_and_measured_shadow_changes(tmp_path):
    a,b=row(1,1800.),row(2,1800.)
    a['other_word_changes']=7
    b['other_word_changes']=2
    b['surface.rainnc']=3.
    a['surface.rainnc']=2.625
    out=table(tmp_path,[a,b])
    assert out['surface accumulator','rainnc']['observations']==1
    k=out['shadow','other_word_changes']
    assert k['residual']==9 and k['steps_above']==2
    assert k['screen']==0 and k['above']==1 and k['unit']=='words'


def test_noah_placeholders_outside_active_water(tmp_path):
    r=row()
    r.update({'initial.land_soil':10., 'final.land_soil':10.,
              'initial.land_glacier_soil':2.,'final.land_glacier_soil':6.,
              'final.land_noahres':-.625})
    a=table(tmp_path,[r])
    assert a['land previous rain','water']['residual']==0.
    assert a['glacier placeholder','soil']['delta']==4.
    assert a['Noah diagnosed imbalance','heat']['delta_W_m2']==-.625


def test_blend_uses_its_own_dry_source_even_if_global_sum_is_zero(tmp_path):
    r=row()
    r.update({'blend.area':.1,'blend.delta.dry':.25,'blend.source.dry':.25,
              'blend.stock.dry':2500.,'sources.dry':0.})
    key='blend dynamics','dry'
    assert table(tmp_path,[r])[key]['above']==0
    r['blend.source.dry']=0.
    assert table(tmp_path,[r])[key]['above']==1


def test_external_counts_regional_perimeter_and_labels_old_samples(tmp_path):
    r = row()
    r.update({"active.area": .7, "relax.area": .1, "owned.flux.qv": .5,
              "owned.flux.dry": 3., "owned.delta.qv": .5})
    for tag in ("transport", "prepared", "microphysics", "final"):
        r[tag+".dry"] += 3.
        r[tag+".qv"] += .5
    report = table(tmp_path, [r])
    for field in ("water", "dry"):
        assert report["atmosphere external", field]["residual"] == 0.
    assert ("mask 0 to 2 dynamics", "dry") in report
    assert ("mask 1 to 2 dynamics", "dry") in report
    r.update({"interior.area": .6, "specified.area": .3})
    report = table(tmp_path, [r])
    for cut in ("active", "relax", "interior", "specified"):
        assert (cut+" dynamics", "dry") in report
    r["owned.flux.qv"] = 0.
    assert table(tmp_path, [r])["atmosphere external", "water"]["residual"] == .5


def test_clamp_change_requires_negative_stock_and_counts_it_as_water(tmp_path):
    x = row()
    x.update({"negative.qc":.125, "negative.qv":0., "transport.qc":.875,
              "interior.negative.qc":.125, "interior.transport.qc":.875,
              "interior.prepared.qc":1., "interior.preadjust.qc":.8,
              "interior.transport.qv":1., "interior.prepared.qv":1.,
              "interior.preadjust.qv":1., "interior.negative.qv":0.})
    r = table(tmp_path,[x])
    assert r["transport clamp", "water"]["delta"] == .125
    assert r["interior boundary adjustment","qc"]["delta"] == pytest.approx(.075)
    assert r["interior clamp accounting","water"]["residual"] == 0.
    assert r["clamp accounting","water"]["residual"] == 0.
    x["negative.qc"] = 0.
    assert table(tmp_path,[x])["clamp accounting","water"]["above"] == 1


def test_zero_species_plan_does_not_hide_missing_observations(tmp_path):
    from hourly_budgets import load
    from check_prescribed_budget import records
    r = dict(event="step", step=185)
    for zone in ("owned", "specified"):
        r[zone+".target.dry"] = 1.
        r[zone+".stock.dry"] = 2.
    for tag in ("initial", "outer", "sources", "preadjust", "specified.transport"):
        r[tag+".qr"] = 0.
    path = tmp_path / "steps.jsonl"
    path.write_text(json.dumps(r))
    for read in (load, records):
        sample = read(path)[0]
        assert sample["specified.stock.qr"] == 0.
        assert sample["owned.flux.qr"] == 0.
    for changed in ("outer.qr", "sources.qr", "preadjust.qr", "owned.source.qr"):
        path.write_text(json.dumps({**r, changed: 1.e-45}))
        with pytest.raises(ValueError, match="qr"):
            records(path)
