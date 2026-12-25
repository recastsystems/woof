"""Price the full device state for a 735 x 696 x 49 child at 320 m.

The NSSL, Shin-Hong, Noah and RTE+RRTMGP configuration below held
12,260,538,880 bytes of device arrays before the tile sweep.
"""
from __future__ import annotations

from dataclasses import replace

import pytest

CHILD_TOML = '''
# derived by `woof downscale --point`: parent physics
# inherited verbatim from restart evidence, geometry
# rescaled by the refinement ratio.

[grid]
nx = 735
ny = 696
nz = 49
dx = 320.0
dy = 320.0
ztop = 20000.0

[run]
adaptation_domain = 1
aer_init_opt = 0
base_temp = 290.0
bl_mynn_closure = 2.6
bl_mynn_cloudmix = 1
bl_mynn_cloudpdf = 2
bl_mynn_edmf = 1
bl_mynn_edmf_mom = 1
bl_mynn_edmf_tke = 0
bl_mynn_mixlength = 1
bl_mynn_mixqt = 0
bl_mynn_mixscalars = 0
bl_mynn_output = 0
bl_mynn_tkeadvect = false
bl_pbl_physics = 11
bldt = 0.0
c_k = 0.15
c_s = 0.25
case = ""
clock_dt = 0.0
clos_choice = 0
cu_physics = 0
cudt_minutes = 5.0
damp_opt = 3
dampcoef = 0.2
diff_6th_factor = 0.12
diff_6th_opt = 2
diff_6th_slopeopt = 0
diff_6th_thresh = 0.1
diff_opt = 1
dt = 1.5789473684210527
dveg = 4
emdiv = 0.01
epssm = 0.2
etac = 0.2
flag_sm_adj = 0
grid_id = 2
h_sca_adv_order = 5
hill_halfwidth = 10000.0
hill_height = 100.0
hmix_k_diag = false
hybrid_opt = 2
hypsometric_opt = 2
icloud = 1
icloud_bl = 1
inflow_perturbation = false
inflow_perturbation_amplitude_scale = 1.0
inflow_perturbation_faces = "inflow"
inflow_perturbation_seed = 0
isfflx = 1
isftcflx = 0
ishallow = 0
iz0tlnd = 0
khdif = 0.0
km_opt = 4
km_opt_zero_acknowledgement = ""
kvdif = 0.0
map_proj = 1
max_step_increase_pct = 5
max_time_step = -1
max_time_step_den = 0
min_time_step = -1
min_time_step_den = 0
min_time_step_sound = 0
mix_full_fields = false
mix_isotropic = 0
mix_upper_bound = 0.1
moist = true
moist_adv_opt = 1
moist_cq = true
moist_mix6_off = false
morr_rimed_ice = 1
mosaic_cat = 3
mosaic_lu = 0
mosaic_soil = 0
mp28_aerosol_source = "auto"
mp_physics = 18
mp_tend_lim = 10.0
nest_microphysics_transition = "same-scheme-only"
nested = false
no_mp_heating = 0
noahmp_acc_dt = 0.0
noahmp_output = 1
nssl_2moment_on = -1
nssl_3moment = 0
nssl_ccn_on = -1
nssl_density_on = -1
nssl_hail_on = -1
ntiedtke_tiedtke_closure = false
num_soil_layers = 4
num_urban_hi = 15
nwp_diagnostics = 0
o3input = 2
open_x = false
open_y = false
opt_alb = 2
opt_btr = 1
opt_crop = 0
opt_crs = 1
opt_frz = 1
opt_gla = 1
opt_inf = 1
opt_infdv = 0
opt_irr = 0
opt_irrm = 0
opt_pedo = 1
opt_rad = 3
opt_rsf = 1
opt_run = 3
opt_sfc = 1
opt_snf = 1
opt_soil = 1
opt_stc = 1
opt_tbot = 2
opt_tdrn = 0
opt_thcnd = 1
output_interval_s = 60.0
p3_backend = "cuda"
p_surf = 100000.0
ra_lw_physics = -1
ra_physics = 4
ra_rrtmg_variant = "rte-rrtmgp"
ra_sw_physics = -1
radt = 1.0
radt_minutes = 12.0
rdlai2d = false
rdmaxalb = true
relax_timescale_s = 16.0
relax_w = true
relax_zone = 6
restart_interval_s = 600.0
run_seconds = 900.0
sase_additive_dissipation = true
sase_flux_diag = false
sase_moist_n2 = true
sase_stable_dissipation = false
seaice_albedo_default = 0.65
seaice_initial_thickness = 1.0
seaice_new_ice_thickness = 0.5
seaice_ocean_heat_flux = 2.0
seaice_prognostic = true
sf_sfclay_physics = 1
sf_surface_mosaic = 0
sf_surface_physics = 2
sf_urban_physics = 0
shinhong_version = "wrf_480"
smdiv = 0.1
soiltstep = 0.0
solar_generation = "wrf_480"
spec_bdy_width = 7
spec_exp = 0.0
spec_zone = 1
specified = true
spp_lsm = 0
starting_time_step = -1
starting_time_step_den = 0
step_to_output_time = true
surface_radiation_policy = "required"
swrad_scat = 1.0
target_cfl = 1.2
target_hcfl = 0.84
terrain_clock = "pinned"
terrain_opt = 1
time_step_sound = 4
tke_budget = 0
tke_drag_coefficient = 0.0
tke_heat_flux = 0.0
tke_upper_bound = 1000.0
top_lid = false
use_adaptive_time_step = false
use_mp_re = 1
use_theta_m = 1
use_wudapt_lcz = 0
usemonalb = false
w_damping = 1
wdm6_ccn_conc = 100000000.0
wdm6_hail_opt = 0
wif_climatology_path = ""
wif_input_opt = 0
wrf_rrtmg_compatibility = "wrf-rrtmg-4-4-to-rte-rrtmgp-v2"
wsm6_hail_opt = 0
ysu_topdown_pblmix = 1
zdamp = 5000.0

[tiles]
mode = "auto"

[static]
terrain = "own"
'''

GIB = 1024 ** 3
#: Measured with a zero plane of its own for each cumulus tendency; since 3d86c11e03d a domain without convection holds
#: one shared zero in place of these four (three mass planes and one of the wind, this child's shapes).
MEASURED_SNAPSHOT_BYTES = 12_260_538_880 - (3 * 100_265_760 + 100_402_176)


@pytest.fixture(scope="module")
def child_cfg(tmp_path_factory):
    from woof.offline_child import resolve_child_run_config
    path = tmp_path_factory.mktemp("child") / "child.toml"
    path.write_text(CHILD_TOML)
    return resolve_child_run_config(path)


def _card(free_gib=15.24):
    from woof import downscale_pricing as dp
    machine = dp.declared_machine(free_bytes=int(free_gib * GIB), name="declared 16 GB card")
    # The host's memory is declared with the card's: on a 16 GB machine (the public CPU job's) the host budget refused
    # these children before the card's did.
    return replace(machine, host_bytes=64 * GIB, host_source="declared")


def _auto():
    from woof.core import streaming
    return streaming.StreamingOptions.from_mapping({"mode": "auto"})


def test_snapshot_is_priced_within_two_percent_of_the_measured_one(child_cfg):
    from woof import downscale_pricing as dp
    from woof.core.preflight import estimate_experiment
    from woof.experiment import experiment_from_run_config
    exp = experiment_from_run_config(child_cfg, dp.PRICING_EPOCH)
    priced = dp.resident_snapshot_bytes(exp, estimate_experiment(exp))
    assert MEASURED_SNAPSHOT_BYTES <= priced <= 1.02 * MEASURED_SNAPSHOT_BYTES


def test_the_streamed_child_is_priced_with_its_snapshot_and_fits_the_budget(child_cfg):
    from woof import downscale_pricing as dp
    from woof.core import streaming
    machine = _card()
    pricing = dp.price_child(child_cfg, _auto(), machine=machine, basis=dp.DECLARED_BASIS)
    assert pricing.decision.stream
    assert pricing.options.resident_snapshot_bytes > MEASURED_SNAPSHOT_BYTES
    envelope = streaming.streamed_envelope(child_cfg, pricing.options, machine=machine,
                                           decision=pricing.decision,
                                           resident_estimate=pricing.estimate)
    terms = dict(envelope.terms)
    assert terms["fixed/resident_snapshot_bytes"] == pricing.options.resident_snapshot_bytes
    assert "snapshot" in terms["basis"]
    assert envelope.peak_vram_bytes <= pricing.budget_bytes


def test_the_old_choice_is_priced_above_the_card_only_beside_the_snapshot(child_cfg):
    """Stock auto chose 245 x 174 tiles with 2 buffers here; measured, with the snapshot kept beside them it needs
    more than the 16.6 GB card.  Once the snapshot is given back (the host-store road) the same layout fits."""
    from woof import downscale_pricing as dp
    from woof.core import streaming
    machine = _card()
    pinned = streaming.StreamingOptions.from_mapping(
        {"mode": "on", "tile_nx": 245, "tile_ny": 174, "nbuffers": 2})
    pricing = dp.price_child(child_cfg, pinned, machine=machine, basis=dp.DECLARED_BASIS)
    assert pricing.options.snapshot_released
    envelope = streaming.streamed_envelope(child_cfg, pricing.options, machine=machine,
                                           decision=pricing.decision,
                                           resident_estimate=pricing.estimate)
    assert dict(envelope.terms)["window"].startswith("277x206")
    assert envelope.peak_vram_bytes < 16.6e9
    kept = streaming.streamed_envelope(
        child_cfg, replace(pricing.options, snapshot_released=False), machine=machine,
        decision=pricing.decision, resident_estimate=pricing.estimate)
    assert kept.peak_vram_bytes > 16.6e9


def test_a_child_that_cannot_fit_is_refused_with_the_largest_that_does(child_cfg):
    from woof import downscale_pricing as dp
    from tilestream.autoplan import CannotPlan
    big = replace(child_cfg, nx=900, ny=840)
    with pytest.raises(CannotPlan) as refused:
        dp.price_child(big, _auto(), machine=_card(), basis=dp.DECLARED_BASIS)
    nx, ny = refused.value.detail["largest_child"]
    assert 600 < nx < 900 and 560 < ny < 840
    assert f"--child-size {nx},{ny}" in str(refused.value)


def test_other_routes_carry_no_snapshot():
    from woof.core import streaming
    assert streaming.OFF.resident_snapshot_bytes == 0
    assert _auto().resident_snapshot_bytes == 0
    assert "resident_snapshot_bytes" not in streaming.StreamingOptions.from_mapping(
        {"mode": "auto"}).to_mapping()


def test_help_names_the_snapshot_price():
    import subprocess
    import sys
    from woof.downscale_pricing import CHILD_SNAPSHOT_HELP_PHRASE
    out = subprocess.run(
        [sys.executable, "-c", "from woof.cli import main; main([\"downscale\", \"--help\"])"],
        capture_output=True, text=True).stdout
    assert out.count(CHILD_SNAPSHOT_HELP_PHRASE) == 1
