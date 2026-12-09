from copy import deepcopy
from woof.physics_registry import physics_registry, registry_physics_part_sources, registry_physics_parts

def selected(mp):
    return {'microphysics':mp,'pbl':'mynn'}

def legacy_registry(registry):
    old=deepcopy(registry)
    old['components']['microphysics']['options'].pop('lin-mp2')
    for policy in old['transitions'].values():
        policy['cross_options']=[r for r in policy['cross_options'] if 'lin-mp2' not in (r['parent_option_id'],r['child_option_id'])]
    old['components']['pbl']['options']['mynn']['extensions']['supplied_moisture_species']['flag_qs_true_microphysics_selectors'].remove(2)
    return old

def test_unused_additive_option_retains_established_transition_and_species_parts():
    current=physics_registry();old=legacy_registry(current)
    now=registry_physics_parts(current,options=selected('wsm6-mp6'))
    prior=registry_physics_parts(old,options=selected('wsm6-mp6'))
    assert now['transitions']==prior['transitions']
    assert now['components.pbl.options.mynn']==prior['components.pbl.options.mynn']

def test_selected_new_option_binds_its_full_transition_and_snow_contract():
    current=physics_registry()
    parts=registry_physics_part_sources(current,options=selected('lin-mp2'))
    # 110 rows less the 20 touching WSM7 (identity extension, not selected here).
    assert len(parts['transitions']['microphysics-one-way-v1']['cross_options'])==90
    assert 2 in parts['components.pbl.options.mynn']['extensions']['supplied_moisture_species']['flag_qs_true_microphysics_selectors']

def test_changed_established_edge_and_classification_are_not_ignored():
    current=physics_registry();changed=deepcopy(current)
    row=next(r for r in changed['transitions']['microphysics-one-way-v1']['cross_options'] if 'lin-mp2' not in (r['parent_option_id'],r['child_option_id']))
    row['required_child_settings']['moist']=False
    changed['components']['pbl']['options']['mynn']['extensions']['supplied_moisture_species']['flag_qs_true_microphysics_selectors'].remove(6)
    before=registry_physics_parts(current,options=selected('wsm6-mp6'));after=registry_physics_parts(changed,options=selected('wsm6-mp6'))
    assert before['transitions']!=after['transitions']
    assert before['components.pbl.options.mynn']!=after['components.pbl.options.mynn']

def test_whole_registry_keeps_every_declared_transition():
    # 110 rows through 2.9.12, plus the 22 SBU-YLin (mp13) one-way rows the 3.0
    # port added, plus the 50 WSM5 (mp4) and WSM6R (mp106) rows of 3.0.10;
    # every earlier row is unchanged (additive).
    assert len(registry_physics_part_sources(physics_registry())['transitions']['microphysics-one-way-v1']['cross_options'])==182


def test_wsm5_and_wsm6r_rows_bind_only_when_selected():
    # 3.0.10 added 50 rows touching mp4/mp106 as identity extensions, so a
    # preparation selecting neither keeps the transitions part it had.
    current = physics_registry(); old = deepcopy(current)
    for policy in old['transitions'].values():
        policy['cross_options'] = [
            r for r in policy['cross_options']
            if not {'wsm5-mp4', 'wsm6r-mp106'} & {r['parent_option_id'], r['child_option_id']}]
    for mp in ('thompson-mp8', 'wsm6-mp6', 'nssl2-mp18'):
        assert (registry_physics_parts(current, options=selected(mp))['transitions']
                == registry_physics_parts(old, options=selected(mp))['transitions'])
    parts = registry_physics_part_sources(current, options=selected('wsm6r-mp106'))
    rows = parts['transitions']['microphysics-one-way-v1']['cross_options']
    # Selected, WSM6R binds each of its 26 rows (13 partners, both directions) except those whose other end is
    # itself an unselected identity extension (WSM5, Lin, WSM7, SBU-YLin).
    others = {name for name, o in current['components']['microphysics']['options'].items()
              if o.get('physics_identity_extension', {}).get('transitions') and name != 'wsm6r-mp106'}
    full = current['transitions']['microphysics-one-way-v1']['cross_options']
    mine = [r for r in full if 'wsm6r-mp106' in (r['parent_option_id'], r['child_option_id'])]
    assert len(mine) == 26
    expected = sum(not others & {r['parent_option_id'], r['child_option_id']} for r in mine)
    assert sum('wsm6r-mp106' in (r['parent_option_id'], r['child_option_id']) for r in rows) == expected > 0


def test_wsm5_and_wsm6r_leave_every_part_of_an_unselected_preparation_bound():
    # mp 4 and mp 106 sat in MYNN's F_QS table before 3.0.10 made their
    # options identity extensions. Leaving them unselected must not strip
    # them from that table, or every 3.0.9 MYNN preparation stops resuming.
    current = physics_registry(); old = deepcopy(current)
    for policy in old['transitions'].values():
        policy['cross_options'] = [
            r for r in policy['cross_options']
            if not {'wsm5-mp4', 'wsm6r-mp106'} & {r['parent_option_id'], r['child_option_id']}]
    for name in ('wsm5-mp4', 'wsm6r-mp106'):
        old['components']['microphysics']['options'][name].pop('physics_identity_extension')
    for mp in ('thompson-mp8', 'wsm6-mp6', 'nssl2-mp18'):
        assert (registry_physics_parts(current, options=selected(mp))
                == registry_physics_parts(old, options=selected(mp)))


def test_flag_qs_scope_follows_each_extension_rows_declaration():
    # Which selectors leave MYNN's F_QS table for an unselected extension is
    # read from that extension's registry row, not from a list in code: WSM5
    # and WSM6R declare their entries established; Lin, WSM7 and SBU-YLin do
    # not, so theirs are scoped out.
    current = physics_registry()
    mp = current['components']['microphysics']['options']
    for name in ('wsm5-mp4', 'wsm6r-mp106'):
        assert mp[name]['physics_identity_extension'] == {
            'transitions': True, 'supplied_moisture_species': False}
    def flag_qs(registry):
        species = registry_physics_part_sources(registry, options=selected('thompson-mp8'))[
            'components.pbl.options.mynn']['extensions']['supplied_moisture_species']
        return set(species['flag_qs_true_microphysics_selectors']) | set(
            species['flag_qs_false_microphysics_selectors'])
    kept = flag_qs(current)
    assert {4, 106} <= kept and not {2, 13, 24} & kept
    # The same rows without the declaration are scoped out like Lin's.
    undeclared = deepcopy(current)
    for name in ('wsm5-mp4', 'wsm6r-mp106'):
        undeclared['components']['microphysics']['options'][name][
            'physics_identity_extension'] = {'transitions': True}
    assert not {4, 106} & flag_qs(undeclared)
    # And Lin's row declaring its entry established keeps mp 2 bound.
    declared = deepcopy(current)
    declared['components']['microphysics']['options']['lin-mp2'][
        'physics_identity_extension'] = {'transitions': True, 'supplied_moisture_species': False}
    assert 2 in flag_qs(declared)
