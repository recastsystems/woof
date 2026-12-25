"""Owned mass, density-coupled sources, land masking and same-input counterfactuals."""
from types import SimpleNamespace as NS
import numpy as np
from woof.hex.mpasphys.budget_v842 import Budget, budget_from_env, shadow_driver, _shadow


def case():
    area = np.array([1, 3, 9999], "f")
    atm = NS(mesh=NS(area_cell=area), vertical=NS(dzw=np.array([1., 2.])),
             state=NS(rho=np.array([[2, 2, 999], [4, 4, 999]], "f"),
                      scalars=np.ones((4, 2, 3), "f")))
    atm.state.scalars[0, :, 1] = 2
    fields = {("sfc_input", "xland"): np.array([1., 2., 1.]),
              ("sfc_input", "smois"): np.ones((2, 3)),
              ("sfc_input", "dzs"): np.array([.25, .75]),
              ("diag_physics", "canwat"): np.array([2, 1e6, 1e6])}
    session = NS(layout=NS(dimensions={"nCellsSolve": 2}), native=NS(_fields=fields),
                 field=lambda pool, name: fields[pool, name])
    return NS(cp=np, dycore=NS(atmosphere=atm), session=session, names=("qv", "ni", "qc", "qh"))


def test_no_double_density_no_halos_or_numbers():
    c = case()
    b = Budget(c, 2., None)
    state = c.dycore.atmosphere.state
    b.storage("a", state)
    b.storage("s", state, source=True)
    b.land("a")
    assert b.area == 4.
    assert b.row["a.dry"] == 10
    assert b.row["a.qv"] == 17.5
    assert b.row["a.qh"] == 10
    assert "a.ni" not in b.row
    assert b.row["s.qc"] == 6
    assert b.row["a.land_soil"] == 250.
    assert b.row["a.land_canwat"] == .5
    state.scalars[2, 0, 1] -= .5
    b.storage("b", state)
    missing = b.row["a.qc"] - b.row["b.qc"]
    assert missing == .75
    assert b.mean(np.array([0., 1., 999.])) == missing


def test_no_path_no_allocation(monkeypatch):
    monkeypatch.delenv("WOOF_HEX_EXPERIMENTAL_BUDGET", raising=False)
    assert budget_from_env(None, 1.) is None


def test_shadow_catches_changed_rain_and_signed_zero():
    b = Budget(case(), 1., None)
    fields = {"qv": np.zeros(3, "f")}
    p = dict(surface={"rainncv": np.zeros(3, "f"), "cloudncv": np.zeros(3, "f")},
             tables={}, dt_microp=1, has_reqc=True, has_reqi=True, has_reqs=True)

    def baseline(fields, surface, tables, **kwargs):
        assert kwargs["corrections"] == ("WB3", "WB8")
        fields["qv"][0] = -0.
        surface["rainncv"][2] = 1.

    token = _shadow.set(b)
    try:
        compare = shadow_driver(baseline, fields, p, "", ("WB1", "WB3", "WB8"))
        p["surface"]["cloudncv"].fill(2.)
        compare()
    finally:
        _shadow.reset(token)
    assert b.row["other_word_changes"] == 2
    assert not np.signbit(fields["qv"][0])
    assert p["surface"]["rainncv"].sum() == 0


def test_signed_edges_inverse_areas_lbc_and_missing_flux():
    c = case()
    m = c.dycore.atmosphere.mesh
    m.cells_on_edge = np.array([[0, 1], [1, 2], [2, 0]])
    m.dv_edge = np.array([1., 1., 1.])
    b = Budget(c, 2., None)
    s = c.dycore.atmosphere.state
    flux = np.zeros((2, 3))
    flux[1] = [4., 1., 3.]
    b.transport_start(s, s, flux, NS(bdy_mask_cell=np.array([2, 6, 7])))
    assert b.row['owned.flux.dry'] == 2.
    assert b.row['active.flux.dry'] == -1.
    q = np.ones((1, 2, 3))
    result = q.copy()
    result[0, 1, 0] -= .25
    result[0, 1, 1] += .25
    b.fct_faces(2, flux[None] / 2)
    b.fct_faces(2, flux[None] / 2)  # second half from the limited correction
    b.fct_stock(2, q, s.rho, result, s.rho)
    for cut, delta in [('owned', 1.), ('active', -.5)]:
        assert b.row[cut+'.delta.qc'] == delta
        assert b.row[cut+'.flux.qc'] == delta
    # Adding a face at a rank boundary breaks closure of the owned domain.
    b.fct_faces(2, np.array([[[0., 0., 0.], [0., 1., 0.]]]))
    assert b.row['owned.delta.qc'] - b.row['owned.flux.qc'] == .5


def test_native_schemes_match_source_assembly_and_disabled_species():
    c = case()
    c.session.config = NS(selectors=dict(pbl="bl_mynn", convection="cu_grell_freitas"))
    a = np.ones((2, 3), "f")
    c.session.native._fields.update({("tend_physics", "rqvblten"): a,
                                     ("tend_physics", "rqvcuten"): -a*.5,
                                     ("tend_physics", "rthratenlw"): a,
                                     ("tend_physics", "rqrcuten"): 100*a})
    b = Budget(c, 2., None)
    b.schemes(c.dycore.atmosphere.state, NS(exner=a*.5))
    assert b.row["pbl.qv"] + b.row["convection.qv"] == 10.
    assert b.row["lw.heat"] == 10045.
    assert "convection.qr" not in b.row


def test_source_lifetime_in_transport_pass(monkeypatch):
    """Exercise host launch order including the low-memory release of source."""
    from woof.hex import cuda_transport_v841 as transport
    from woof.hex.mpasphys.budget_v842 import _transport
    c = case()
    m = c.dycore.atmosphere.mesh
    m.cells_on_edge = np.array([[0, 1], [1, 2], [2, 0]])
    m.dv_edge = np.ones(3)
    b = Budget(c, 2., None)
    s = c.dycore.atmosphere.state
    b.transport_start(s, s, np.zeros((2, 3)), None)
    monkeypatch.setenv('WOOF_HEX_EXPERIMENTAL_BUDGET', 'test')
    monkeypatch.setattr(transport, '_launch', lambda *args: None)
    q = np.ones((1, 2, 3), 'f')
    token = _transport.set(b)
    try:
        transport._monotonic_species_pass(
            NS(empty=np.zeros, empty_like=np.zeros_like, float32=np.float32),
            q, q, q*.25, q.copy(), 1, nlev=2, ncells=3, nedges=3, max_edges=2,
            width=1, dt=2., config_coef_3rd_order=0.,
            coefficients=NS(adv_coefs=None, adv_coefs_3rd=None,
                            n_adv_cells_for_edge=None, adv_cells_for_edge=None),
            context=NS(inv_area_cell=None), velocity=None, vertical_velocity=None,
            fnm=None, fnp=None, rdnw=None, rho0=s.rho, target=s.rho, counts=None,
            edges=None, neighbors=None, cells_on_edge=None, signs=None, dv=None,
            element_fct=False, halo_exchange=None, config_apply_lbcs=False,
            bdy_mask_cell=None, bdy_mask_edge=None, kernel_cache=None, first=2)
    finally:
        _transport.reset(token)
    assert b.row["owned.source.qc"] == 1.5
    assert b.row["owned.delta.qc"] == 0.


def test_unpartitioned_mesh_without_solve_extent():
    c = case()
    c.session.layout.dimensions = {"nCells": 3}
    b = Budget(c, 1., None)
    assert b.n == 3 and b.area == 10003.
    c.session.layout.dimensions["nCellsSolve"] = 2
    assert Budget(c, 1., None).area == 4.


def test_coupled_heat_and_edge_momentum_do_not_hide_cancellation():
    c = case()
    a = c.dycore.atmosphere
    a.saved = NS(exner=np.ones((2, 3)), normal_velocity=np.array([[3., 2., 1000.]]*2))
    a.mesh.dc_edge = a.mesh.dv_edge = np.ones(3)
    b = Budget(c, 2., None)
    mass = np.ones((2, 3), "f")
    qv = np.zeros_like(mass)
    q = np.zeros((1, 2, 3), "f")
    q[0, :, :2] = .125
    theta = mass*4
    rates = {"rqvblten": mass*.125, "rthblten": mass*2, "rthratenlw": -mass}
    fields = {"tend_rtheta_physics": mass*1.5, "scalars_tend": q,
              "tend_ru_physics": mass*3}
    def examine():
        b.coupled(mass, mass, theta, qv, rates, fields, 0, 1., 2,
                  {"pbl": mass, "cu": mass*2})
    examine()
    r = b.row
    assert r["coupling.actual.heat"] == 6*1004.5
    assert r["coupling.actual.normal"] == 4.5
    assert r["coupling.actual.work"] == 11.25
    assert r["coupling.pbl.normal"] == 1.5
    assert r["coupling.abs_error.work"] == 0
    assert r["coupling.abs_error.heat"] == 0
    fields["tend_ru_physics"][0] += [1., -1., 1000.]
    fields["tend_rtheta_physics"][0] += [3., -1., 1000.]
    examine()
    for name in ("heat", "normal"):
        assert r["coupling.actual."+name] == r["coupling.expected."+name]
        assert r["coupling.abs_error."+name] > 0
    assert r["coupling.actual.work"] != r["coupling.expected.work"]


def test_noah_sea_ice_early_return_and_glacier_soil():
    c = case()
    c.session.config = NS(selectors={'land_surface':'sf_noah'})
    c.session.layout.configs = {'config_frac_seaice': True}
    fields = c.session.native._fields
    fields.update({
        ('sfc_input','xice'): np.array([.02,0.,0.], 'f'),
        ('sfc_input','ivgtyp'): np.array([2,15,2]),
        ('sfc_input','isice'): np.array(15),
        ('sfc_input','xland'): np.ones(3),
        ('diag_physics','qfx'): np.array([999.,2.,999.]),
        ('diag_physics','noahres'): np.array([999.,-1.,999.]),
        ('sfc_input','snow'): np.array([999.,4.,999.]),
    })
    b = Budget(c, 1., None)
    b.land('final')
    assert b.row['final.land_qfx'] == 1.5
    assert b.row['final.land_noahres'] == -.75
    assert b.row['final.land_soil'] == 0.
    assert b.row['final.land_glacier_soil'] == 750.
    assert b.row['final.land_snow'] == 3.
    assert b.row['final.land'] == .75
    c.session.layout.configs['config_frac_seaice'] = False
    b.land('next')
    assert b.row['next.land'] == 1.
    assert b.row['next.land_soil'] == 250.


def test_opposed_dry_sources_are_reduced_on_the_transport_cells():
    c = case()
    m = c.dycore.atmosphere.mesh
    m.cells_on_edge = np.array([[0, 1], [1, 2], [2, 0]])
    m.dv_edge = np.ones(3)
    b = Budget(c, 2., None)
    s = c.dycore.atmosphere.state
    # At level two, area times depth times dt gives 1 and 3.
    tendency = np.array([[0.,0.,1.e8], [3.,-1.,1.e8]])
    b.storage('sources',NS(rho=tendency,scalars=s.scalars),source=True)
    tendency.fill(0.)
    b.transport_start(s,s,np.zeros((2,3)),NS(bdy_mask_cell=np.array([2,6,7])))
    assert b.row['sources.dry'] == b.row['owned.source.dry'] == 0.
    assert b.row['active.source.dry'] == b.row['relax.source.dry'] == 3.
    assert b.row['active.stock.dry'] == 2.5


def test_native_regional_masks_include_all_relaxation_rows():
    c = case()
    m = c.dycore.atmosphere.mesh
    m.cells_on_edge = np.array([[0, 1], [1, 2], [2, 0]])
    m.dv_edge = np.ones(3)
    b = Budget(c, 2., None)
    for i in range(8):
        b.cuts(NS(bdy_mask_cell=np.array([i, 6, 0])))
        for name, expected in (('active', i <= 5), ('interior', i <= 1),
                               ('relax', 2 <= i <= 5), ('specified', i > 5)):
            rows, _, _, weight = b.masks[name]
            assert (0 in rows) == expected
            assert (1 in rows) == (name == 'specified')
            assert 2 not in rows
            assert weight == .25 * expected + .75 * (name == 'specified')


def test_post_transport_negative_stock_by_native_zone():
    c = case()
    m = c.dycore.atmosphere.mesh
    m.cells_on_edge = np.array([[0, 1], [1, 2], [2, 0]])
    m.dv_edge = np.ones(3)
    b = Budget(c, 2., None)
    b.cuts(NS(bdy_mask_cell=np.array([0, 4, 7])))
    state = c.dycore.atmosphere.state
    state.scalars[0, 1, :] = [-2., -3., -99.]
    b.storage('transport', state)
    assert b.row['negative.qv'] == 22.
    assert b.row['interior.negative.qv'] == 4.
    assert b.row['relax.negative.qv'] == 18.
    assert b.row['specified.negative.qv'] == 0.
    assert b.row['interior.transport.qv'] == -3.5
    assert b.row['relax.transport.qv'] == -15.
    assert b.row['transport.qv'] == -18.5
    assert state.scalars[0, 1, 1] == -3.


def test_inventory_preserves_input_subnormals():
    class FlushOnMultiply(np.ndarray):
        # Emulate an accelerator which flushes FP32 operands during
        # mixed-type multiplication, leaving already widened inputs intact.
        def __mul__(self, x):
            a = np.asarray(x)
            if a.dtype == np.float32:
                a = np.where(np.abs(a) < np.finfo("f").tiny, np.float32(0), a)
            return (np.asarray(self)*a).view(FlushOnMultiply)

    c = case()
    state = c.dycore.atmosphere.state
    b = Budget(c, 2., None)
    b.volume = b.volume.view(FlushOnMultiply)
    word = np.array([9], dtype="u4").view("f")[0]
    state.scalars[2] = word
    state.scalars[3] = -word
    b.storage("transport", state)
    assert b.row["transport.qc"] == 10.*float(word)
    assert b.row["negative.qh"] == 10.*float(word)
