from types import SimpleNamespace
import numpy as np
import pytest
from woof.hex.moving_seaice import SEAICE_FIELDS, complete_source_ice, prepare_restart_ice


def source(ice):
    return dict(seam=dict(arrays={'fields/xice':np.array([ice],np.float32),
        'fields/landmask':np.zeros((1,len(ice)),np.float32),
        'fields/lakemask':np.zeros((1,len(ice)),np.float32),
        'fields/tsk':np.full((1,len(ice)),280,np.float32)}))


def test_optional_classes_keep_real_stores_and_fill_only_ice_free_columns():
    polar,tropical=source([.5,0]),source([0,0])
    for key in SEAICE_FIELDS:
        polar['seam']['arrays'][key]=np.full((1,2),2,np.float32)
    payload=dict(backends=[polar,tropical])
    result=complete_source_ice(payload)
    assert result['backends'][0]['seam']['arrays'] is polar['seam']['arrays']
    out=result['backends'][1]['seam']['arrays']
    for key in SEAICE_FIELDS-{'fields/ice_skin'}:
        np.testing.assert_array_equal(out[key],0)
    np.testing.assert_array_equal(out['fields/ice_skin'],np.float32(273.15))
    assert not SEAICE_FIELDS & tropical['seam']['arrays'].keys()
    tropical['seam']['arrays']['fields/xice'][0,0]=.1
    with pytest.raises(ValueError,match='no carried'):
        complete_source_ice(payload)


def test_every_carrier_the_engine_creates_moves():
    """Recorded example: the engine's two newer carriers were missing from a copied list, so a roster member stopped."""
    from woof.ocean.seaice import STATE
    assert {'fields/'+name for name in STATE}<=SEAICE_FIELDS
    assert {'fields/ice_ocean_owed','fields/ice_ocean_coupled'}<=SEAICE_FIELDS


def test_unknown_and_partial_carriers_are_not_generalized():
    s=source([0])
    p=dict(backends=[s])
    assert complete_source_ice(p) is p
    s['seam']['arrays']['fields/ice_volume']=np.zeros((1,1),np.float32)
    with pytest.raises(ValueError,match='incomplete'):
        complete_source_ice(p)


def test_restore_allocates_exact_optional_manifest_without_overwriting_live_state():
    fields=dict(tsk=np.ones((1,3),np.float32),ice_volume=np.ones((1,3),np.float32)*7)
    seam=SimpleNamespace(_driver=SimpleNamespace(fields=fields),_cp=np)
    arrays={k:np.ones((1,3),np.float32) for k in SEAICE_FIELDS}
    prepare_restart_ice(seam,arrays)
    assert {'fields/'+k for k in fields if k!='tsk'}==SEAICE_FIELDS
    np.testing.assert_array_equal(fields['ice_volume'],7)
    arrays['fields/ice_skin']=np.zeros((1,2),np.float32)
    with pytest.raises(ValueError,match='invalid'):
        prepare_restart_ice(seam,arrays)


def test_remap_combines_ice_and_ice_free_classes_without_losing_stores():
    from copy import deepcopy
    from woof.hex.moving_physics import restore_remapped_backend
    from woof.hex.moving_remap import ConservativeMap
    from test_moving_patch import octants
    cells=octants();weights=ConservativeMap.build(cells,cells)
    mesh=SimpleNamespace(attrs={'sphere_radius':6371229.},
        arrays={k:cells.centers[:,i]*6371229. for i,k in enumerate(('xCell','yCell','zCell'))})
    sources=[source([.5,0,0,0]),source([0,0,0,0])]
    for s in sources:
        a=s['seam']['arrays']
        a.update({'fields/xland':np.full((1,4),2,np.float32),
                  'fields/isltyp':np.ones((1,4),np.int32),
                  'fields/ivgtyp':np.ones((1,4),np.int32)})
        s.update(identity={},adapter={})
        s['seam'].update(identity={'xice_threshold':.02},scalars=dict(
            elapsed_seconds=150.,carriers={},kf_history_time=None))
    for key in SEAICE_FIELDS:
        sources[0]['seam']['arrays'][key]=np.array([[1,0,0,0]],np.float32)
    layouts=[SimpleNamespace(cell_l2g=np.arange(i,i+4),n_owned_cells=4) for i in (0,4)]
    target=SimpleNamespace(cell_l2g=np.arange(8),n_owned_cells=8)
    fresh=deepcopy(sources[0])
    fresh['seam']['arrays']={k:np.concatenate([s['seam']['arrays'][k] for s in sources],axis=-1)
        for k in sources[1]['seam']['arrays']}
    saved=[]
    backend=SimpleNamespace(restart_state=lambda:deepcopy(fresh),restore_restart_state=saved.append)
    restore_remapped_backend(backend,dict(backends=sources,layouts=layouts,mesh=mesh,time_seconds=150.),
        weights,target,base_dt=18.75,rate=8,target_mesh=mesh)
    got=saved[0]['seam']['arrays']
    np.testing.assert_array_equal(got['fields/ice_volume'],[[1,0,0,0,0,0,0,0]])
    assert SEAICE_FIELDS <= got.keys()
    assert not SEAICE_FIELDS & sources[1]['seam']['arrays'].keys()


def test_coastline_transfer_conserves_ice_and_never_enables_glaciers():
    from scipy.sparse import csr_matrix
    from woof.hex.moving_seaice import remap_ocean_ice
    # Donor 0 overlaps only new glacier cell 0: nearest wet fallback is 1.
    # Donor 1 overlaps wet cells 1 and 2, and must retain its whole inventory.
    w=SimpleNamespace(overlap=csr_matrix([[1.,0,0],[0,.3,0],[0,.7,1.]]),
                      source_area=np.ones(3),target_area=np.array([1.,.3,1.7]))
    mesh=SimpleNamespace(attrs={'sphere_radius':6371229.},arrays={
        'xCell':np.array([1.,.99,0]),'yCell':np.array([0,.01,1.]),'zCell':np.zeros(3)})
    s=source([.8,.5,0])
    for key in SEAICE_FIELDS:s['seam']['arrays'][key]=np.zeros((1,3),np.float32)
    s['seam']['arrays']['fields/ice_volume']=np.array([[2.,1.,0]],np.float32)
    s['seam']['arrays']['fields/ice_snow_mass']=np.array([[30.,10.,0]],np.float32)
    s['seam']['arrays']['fields/ice_skin']=np.array([[260.,270.,273.15]],np.float32)
    s['seam']['arrays']['fields/ice_ocean_coupled']=np.array([[1.,1.,0]],np.float32)
    p=dict(backends=[s],layouts=[SimpleNamespace(cell_l2g=np.arange(3),n_owned_cells=3)],mesh=mesh)
    out,r=remap_ocean_ice(p,w,mesh,np.array([1,0,0]))
    np.testing.assert_array_equal(out['fields/ice_ocean_mask'],[[0,1,1]])
    np.testing.assert_array_equal(out['fields/ice_ocean_coupled'],[[0,1,1]])   # a 0/1 flag, not an overlap average
    assert out['fields/ice_volume'][0,0]==out['fields/ice_snow_mass'][0,0]==0
    for key in ('fields/ice_volume','fields/ice_snow_mass'):
        kept=r['inventories'][key]
        assert kept['without_a_place']>0 and abs(kept['relative_residual'])<1e-6
        np.testing.assert_allclose((out[key]*w.target_area).sum()+kept['without_a_place'],s['seam']['arrays'][key].sum(),rtol=1e-6)
    # Cell 1 takes 1.3 cells of old water on 0.3: the mean of the two, thinner than the thicker of them (2.5 m, 37.5 mm).
    np.testing.assert_allclose(out['fields/ice_thickness'][0,1],(2.+.3*1.)/(.8+.3*.5),rtol=1e-6)
    assert out['fields/ice_snow_mass'][0,1]/out['fields/xice'][0,1]<37.5 and out['fields/xice'][0,1]<.8
    np.testing.assert_allclose(out['fields/ice_thickness']*out['fields/xice'],out['fields/ice_volume'])
    np.testing.assert_allclose(out['fields/ice_snow_depth']*330*out['fields/xice'],out['fields/ice_snow_mass'],rtol=1e-7)
    assert r['nearest_wet_donors']==1 and r['concentration_capped_cells']==0 and r['crowded_cells']==1
    assert r['nearest_wet_donors_with_ice']==1
    assert r['nearest_wet_inventory_fractions']['fields/ice_volume']==pytest.approx(2/3)
    assert 0 < r['nearest_wet_distance_max_km'] < 100
    assert np.all(out['fields/xice']<=1)
    assert np.all((out['fields/ice_skin']>=260)&(out['fields/ice_skin']<=273.15))


def test_part_ice_cells_take_the_carried_ice_under_the_carried_share():
    """rrfs_v2_dev: a mean albedo mixed with the start's share, taken apart with the carried one, was ice above 1."""
    from scipy.sparse import csr_matrix
    from woof.hex.moving_seaice import remap_ocean_ice, settle_ice_surface
    w=SimpleNamespace(overlap=csr_matrix([[1.,0,0,0],[0,1.,1.,0],[0,0,0,1.]]),
                      source_area=np.ones(4),target_area=np.array([1.,2.,1.]))
    mesh=SimpleNamespace(attrs={'sphere_radius':6371229.},arrays={
        'xCell':np.array([1.,.9,.8,0]),'yCell':np.array([0,.1,.2,1.]),'zCell':np.zeros(4)})
    share=np.array([.2,.6,.3,0]);ice_albedo=np.array([.6,.7,.55,0]);skin=np.array([250.,260.,240.,0])
    mean=lambda ice,water:np.asarray([share*ice+(1-share)*water],np.float32)
    s=source(share);a=s['seam']['arrays']
    for key in SEAICE_FIELDS:a[key]=np.zeros((1,4),np.float32)
    a.update({'fields/ice_volume':np.asarray([share],np.float32),'fields/albedo':mean(ice_albedo,.08),
              'fields/emiss':mean(.95,.98),'fields/tsk_save':np.array([[250.,260.,240.,285.]],np.float32),
              'fields/tslb':np.broadcast_to(np.array([255.,265.,245.,285.],np.float32),(9,1,4)).copy()})
    own={};p=dict(backends=[s],layouts=[SimpleNamespace(cell_l2g=np.arange(4),n_owned_cells=4)],mesh=mesh)
    out,_=remap_ocean_ice(p,w,mesh,np.zeros(3),surface=own,threshold=.02)
    x=out['fields/xice'];np.testing.assert_allclose(x,[[.2,.45,0]],rtol=1e-6)
    # The new member's start had another share in cell 0, none in cell 1 and ice in cell 2, where none is carried.
    start=np.array([[.9,0,.5]]);fresh=(start*.55+(1-start)*.08).astype(np.float32)
    assert (fresh[0,0]-.8*.08)/.2 > 1                                                   # what RUC made of it before
    result={'fields/albedo':fresh.copy(),'fields/emiss':np.full((1,3),.98,np.float32),
            'fields/tsk':np.full((1,3),280.,np.float32),'fields/tsk_save':np.full((1,3),280.,np.float32),
            'fields/tsk_sea':np.full((1,3),280.,np.float32),'fields/tslb':np.full((9,1,3),280.,np.float32)}
    wet=np.ones((1,3),bool);sst=np.array([[272.,240.,274.]],np.float32)      # GFS: the ice skin under ice
    assert settle_ice_surface(result,own,x,wet,start>=.02,sst,.02)==2
    taken=(result['fields/albedo'].astype(float)-(1-x)*.08)[0,:2]/x[0,:2]               # ruc_runtime's own un-mixing
    np.testing.assert_allclose(taken,[.6,(.6*.7+.3*.55)/.9],rtol=1e-5)
    np.testing.assert_allclose(result['fields/tsk_save'][0],[250.,(.6*260+.3*240)/.9,280.],rtol=1e-6)
    np.testing.assert_allclose(result['fields/tslb'][4,0],[255.,(.6*265+.3*245)/.9,280.],rtol=1e-6)
    np.testing.assert_allclose(result['fields/tsk'][0,:2],[.2*250+.8*272,.45*(.6*260+.3*240)/.9+.55*271.4],rtol=1e-6)
    np.testing.assert_allclose(result['fields/tsk_sea'][0],[272.,271.4,280.],rtol=1e-6)
    assert result['fields/albedo'][0,2]==np.float32(.08) and result['fields/tsk'][0,2]==280.   # open water now
    assert result['fields/albedo'].dtype==np.float32


def test_ruc_with_part_ice_is_found_on_both_column_seams():
    """The engine seam seals its settings by number, the column-suite seam (rrfs_v2_dev on 0.7.8) its schemes by name."""
    from woof.hex.moving_physics import ruc_mixes_ice, runs_ruc, sea_ice_threshold
    engine=lambda land,ice:dict(physics=dict(sf_surface_physics=land,fractional_seaice=ice),surface=['xice'])
    suite=lambda land,ice:dict(xice_threshold=None,fractional_seaice=ice,selection=dict(land_surface_scheme=land))
    for identity in (engine(3,1),suite('ruc',1)):
        assert ruc_mixes_ice(identity) and runs_ruc(identity) and sea_ice_threshold(identity)==.02
    for identity in (engine(3,0),suite('ruc',0)):
        assert runs_ruc(identity) and not ruc_mixes_ice(identity)
    for identity in (engine(4,1),dict(xice_threshold=.02,fractional_seaice=None,selection=dict(land_surface_scheme='noahmp'))):
        assert not runs_ruc(identity) and not ruc_mixes_ice(identity)


def test_partitioned_restore_keeps_glacier_snow_separate_from_ocean_inventory():
    from copy import deepcopy
    from woof.hex.moving_physics import restore_remapped_backend
    from woof.hex.moving_remap import ConservativeMap
    from test_moving_patch import octants
    cells=octants();weights=ConservativeMap.build(cells,cells)
    mesh=SimpleNamespace(attrs={'sphere_radius':6371229.},
        arrays={k:cells.centers[:,i]*6371229. for i,k in enumerate(('xCell','yCell','zCell'))})
    old=source([0,.5,0,0,0,0,0,0]);a=old['seam']['arrays']
    a['fields/landmask'][0,0]=1
    a.update({'fields/xland':np.array([[1,1,2,2,2,2,2,2]],np.float32),
              'fields/isltyp':np.ones((1,8),np.int32),
              'fields/ivgtyp':np.array([[15,15,17,17,17,17,17,17]],np.int32),
              'fields/snow':np.array([[100,20,0,0,0,0,0,0]],np.float32),
              'fields/snowh':np.array([[1,.1,0,0,0,0,0,0]],np.float32)})
    for key in SEAICE_FIELDS:a[key]=np.zeros((1,8),np.float32)
    a['fields/ice_volume'][0,1]=1
    a['fields/ice_snow_mass'][0,1]=10
    a['fields/ice_skin'][:]=260
    old.update(identity={},adapter={});old['seam'].update(identity={'xice_threshold':.02},
        scalars=dict(elapsed_seconds=150.,carriers={},kf_history_time=None))
    p=dict(backends=[old],layouts=[SimpleNamespace(cell_l2g=np.arange(8),n_owned_cells=8)],
           mesh=mesh,time_seconds=150.)
    target_land=np.array([0,1,0,0,0,0,0,0],np.float32)
    cache={'target_landmask':target_land};outputs=[];moved=[]
    for ids in (np.arange(4),np.arange(4,8)):
        fresh=deepcopy(old)
        fresh['seam']['arrays']={k:v[...,ids].copy() for k,v in a.items() if k not in SEAICE_FIELDS}
        f=fresh['seam']['arrays'];f['fields/landmask']=target_land[None,ids]
        f['fields/xland']=np.where(f['fields/landmask']>0,1,2).astype(np.float32)
        f['fields/xice'][:]=0
        f['fields/ivgtyp']=np.where(f['fields/landmask']>0,15,17).astype(np.int32)
        f['fields/snow']=70*f['fields/landmask'];f['fields/snowh']=.7*f['fields/landmask']      # its own start
        backend=SimpleNamespace(restart_state=lambda:deepcopy(fresh),restore_restart_state=outputs.append)
        moved.append(restore_remapped_backend(backend,p,weights,SimpleNamespace(cell_l2g=ids,n_owned_cells=len(ids)),
            base_dt=18.75,rate=8,target_mesh=mesh,mapped_cache=cache)['sea_ice'])
    result={k:np.concatenate([o['seam']['arrays'][k] for o in outputs],axis=-1) for k in a}
    assert result['fields/snow'][0,1]==70 and result['fields/snowh'][0,1]==np.float32(.7)    # over old ocean ice
    assert result['fields/ice_ocean_mask'][0,1]==0
    assert result['fields/ice_volume'][0,1]==result['fields/ice_snow_mass'][0,1]==0
    kept=moved[0]['inventories']['fields/ice_volume']                       # its water cell is full of its own
    assert kept['without_a_place']>0
    np.testing.assert_allclose(np.sum(result['fields/ice_volume']*weights.target_area)+kept['without_a_place'],
                               np.sum(a['fields/ice_volume']*weights.source_area),rtol=1e-6)
    wet=target_land==0
    np.testing.assert_allclose(result['fields/snow'][...,wet]*result['fields/xice'][...,wet],
                               result['fields/ice_snow_mass'][...,wet])


def test_a_new_lake_keeps_the_ice_of_its_own_start_and_the_coast_no_more_than_its_donors():
    """rrfs_v2_dev over Labrador, GFS 15 Jan 2026: small lakes the old mesh did not hold lost their ice at the move, and
    the wet cell beside new land got 374.7 mm of snow on its ice from cells of 174 to 191."""
    from copy import deepcopy
    from woof.hex.moving_physics import restore_remapped_backend
    from woof.hex.moving_remap import ConservativeMap
    from test_moving_patch import octants
    cells=octants();weights=ConservativeMap.build(cells,cells)
    mesh=SimpleNamespace(attrs={'sphere_radius':6371229.},
        arrays={k:cells.centers[:,i]*6371229. for i,k in enumerate(('xCell','yCell','zCell'))})
    old=source([0,1,1,.6,0,0,0,0]);a=old['seam']['arrays']                # cell 0: land the new mesh holds as a lake
    a['fields/landmask'][0,0]=1
    a.update({'fields/xland':np.array([[1,1,1,1,2,2,2,2]],np.float32),'fields/isltyp':np.ones((1,8),np.int32),
              'fields/ivgtyp':np.array([[1,15,15,15,17,17,17,17]],np.int32),
              'fields/snow':np.array([[5,174,191,180,0,0,0,0]],np.float32),
              'fields/snowh':np.array([[.02,.5,.6,.55,0,0,0,0]],np.float32),
              'fields/sst':np.full((1,8),274,np.float32),'fields/tsk_sea':np.full((1,8),274,np.float32),
              'fields/tslb':np.full((3,1,8),262,np.float32)})
    for key in SEAICE_FIELDS:a[key]=np.zeros((1,8),np.float32)
    a['fields/ice_volume'][0]=[0,1.2,1.4,.6,0,0,0,0];a['fields/ice_snow_mass'][0]=[0,174,191,108,0,0,0,0]
    a['fields/ice_skin'][:]=250
    old.update(identity={},adapter={});old['seam'].update(identity={'xice_threshold':.02},
        scalars=dict(elapsed_seconds=150.,carriers={},kf_history_time=None))
    fresh=deepcopy(old);f=fresh['seam']['arrays']                                          # cell 1 is land there
    f['fields/landmask'][0]=[0,1,0,0,0,0,0,0]
    f['fields/xice'][0]=[.9,0,1,.6,0,0,0,0];f["fields/ivgtyp"][0,:2]=15,1
    f['fields/snow'][0,:2]=33,7;f['fields/snowh'][0,:2]=.1,.02;f['fields/tsk'][0,:2]=251,265
    f['fields/ice_volume'][0,0]=.45;f['fields/ice_thickness'][0,0]=.5;f['fields/ice_snow_mass'][0,0]=.9*33
    f['fields/ice_snow_depth'][0,0]=.1;f['fields/ice_skin'][0,0]=251;f['fields/sst'][0,0]=271.4
    f['fields/tsk_sea'][0,0]=271.4;f['fields/tslb'][:,0,0]=255
    given=deepcopy(f);saved=[]
    backend=SimpleNamespace(restart_state=lambda:deepcopy(fresh),restore_restart_state=saved.append)
    receipt=restore_remapped_backend(backend,dict(backends=[old],layouts=[SimpleNamespace(cell_l2g=np.arange(8),n_owned_cells=8)],
        mesh=mesh,time_seconds=150.),weights,SimpleNamespace(cell_l2g=np.arange(8),n_owned_cells=8),
        base_dt=18.75,rate=8,target_mesh=mesh)
    got=saved[0]['seam']['arrays']
    for key in ('xice','ice_volume','ice_thickness','ice_snow_mass','ice_snow_depth','ice_skin','snow','snowh','tsk',
                'sst','tsk_sea','tslb'):
        np.testing.assert_allclose(got['fields/'+key][...,0],given['fields/'+key][...,0],rtol=1e-6,err_msg=key)
    assert got['fields/xland'][0,0]==1 and receipt['ice_columns_from_the_start']==1
    x=got['fields/xice'][0];iced=(x>0)&(np.arange(8)>0)
    assert (got['fields/snow'][0][iced]<=191).all() and (got['fields/ice_snow_mass'][0][iced]/x[iced]<=191.001).all()
    assert (got['fields/ice_volume'][0][iced]/x[iced]<=1.4001).all() and receipt['sea_ice']['crowded_cells']==1
    assert receipt['sea_ice']['cells_without_old_water']==1


def _seed_without_area_source(gfs_v17):
    from scipy.sparse import csr_matrix
    w=SimpleNamespace(overlap=csr_matrix(np.eye(3)),source_area=np.ones(3),target_area=np.ones(3))
    mesh=SimpleNamespace(attrs={'sphere_radius':6371229.},arrays={
        'xCell':np.array([1.,0,0]),'yCell':np.array([0,1.,0]),'zCell':np.array([0,0,1.])})
    s=source([.5,0,0])
    for key in SEAICE_FIELDS:s['seam']['arrays'][key]=np.zeros((1,3),np.float32)
    # Column 0: ice the run holds. Column 1: the init's seed (0.2 m, snow 5) where the GFS start calls open water.
    s['seam']['arrays']['fields/ice_volume']=np.array([[1.,.2,0]],np.float32)
    s['seam']['arrays']['fields/ice_snow_mass']=np.array([[20.,5.,0]],np.float32)
    s['seam']['arrays']['fields/ice_skin']=np.array([[265.,272.,273.15]],np.float32)
    s['seam']['arrays']['fields/ice_thickness']=np.ones((1,3),np.float32)
    s['seam']['scalars']={'gfs_v17_host':{'arrays':{}}} if gfs_v17 else {}
    p=dict(backends=[s],layouts=[SimpleNamespace(cell_l2g=np.arange(3),n_owned_cells=3)],mesh=mesh)
    return p,w,mesh


def test_gfs_v17_seed_volume_without_ice_area_is_not_carried():
    """Recorded run (18 Dec 2026, gfs_v17 moving region, GFS 3 Dec 00Z): the first move stopped with "carried ice
    volume has no carried ice area": under gfs_v17 xice is the GFS host's concentration and the stores keep the init's
    seed, so 426 columns held seed volume and xice 0. Such a column's volume and snow are not carried; the rest is."""
    from woof.hex.moving_seaice import remap_ocean_ice
    p,w,mesh=_seed_without_area_source(gfs_v17=True)
    out,r=remap_ocean_ice(p,w,mesh,np.zeros(3))
    np.testing.assert_allclose(out['fields/ice_volume'],[[1.,0,0]])
    np.testing.assert_allclose(out['fields/ice_snow_mass'],[[20.,0,0]])
    np.testing.assert_allclose(out['fields/xice'],[[.5,0,0]])
    assert not np.any((out['fields/ice_volume']>0)&(out['fields/xice']<=0))
    assert r['gfs_v17_seed_without_ice_area']['columns']==1
    assert r['gfs_v17_seed_without_ice_area']['inventories']['fields/ice_volume']==pytest.approx(.2)
    assert r['gfs_v17_seed_without_ice_area']['inventories']['fields/ice_snow_mass']==pytest.approx(5.)
    assert r['inventories']['fields/ice_volume']['residual']==pytest.approx(0,abs=1e-6)
    # The old member's own arrays are not written.
    assert p['backends'][0]['seam']['arrays']['fields/ice_volume'][0,1]==np.float32(.2)


def test_other_suites_keep_the_volume_without_area_refusal():
    """Only gfs_v17's seed is dropped: a suite whose own ice model left volume without area still stops by name."""
    from woof.hex.moving_seaice import remap_ocean_ice
    p,w,mesh=_seed_without_area_source(gfs_v17=False)
    with pytest.raises(ValueError,match='carried ice volume has no carried ice area'):
        remap_ocean_ice(p,w,mesh,np.zeros(3))
