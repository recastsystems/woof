"""RunConfig carries the fire namelist as appended keyword-only fields.

The breakage this prevents: the fire collector declared RunConfig as a
subclass of FireRunFields, which put 169 fire fields AHEAD of the 252
existing ones in dataclasses.fields(RunConfig) (the order every config
echo, freeze and checkpoint record walks) and let the two declarations
drift apart silently.
"""
import dataclasses

from woof.config import RunConfig
from woof.sfire_config import FireRunFields


def test_fire_fields_follow_every_existing_field_in_order():
    fields = dataclasses.fields(RunConfig)
    names = [f.name for f in fields]
    fire = [f.name for f in dataclasses.fields(FireRunFields)]
    # One block in declaration order, after every positional field.
    # Keyword-only fields appended later (the TC bundle ahead of it,
    # kf_edrates and the WRF 4.8.0 keys after it) do not move it. Two
    # keyword-only fields sit inside it, placed there by the 3.0.0 port
    # merge c35dbafafb (fog settling and the KF trigger); moving them now
    # would reorder every config echo, so they are named and no other may
    # join them.
    start = names.index(fire[0])
    end = names.index(fire[-1]) + 1
    inside = names[start:end]
    assert [name for name in inside if name in set(fire)] == fire
    assert [name for name in inside if name not in set(fire)] == [
        "grav_settling", "kfeta_trigger"]
    positional = [f.name for f in fields if not f.kw_only]
    assert start > names.index(positional[-1])
    assert all(f.kw_only for f in fields[start:])
    # The last positional field is the chem block's last; 253 positional
    # fields since the urban line appended surface_energy_diag (was 252),
    # 259 since the 2.8.8 line declared six more ahead of the chem block:
    # cycling (01402fcb1) and the five RRFS aer3/MYNN/TEMPO switches
    # (809cdc87b).
    # 305 at 2.9.0 (the solar, YSU, lightning and correct-mode lines added
    # positional fields without moving this count; the test failed there),
    # 309 since WRF's ocean mixed layer (sf_ocean_physics and its three
    # oml_* settings, beside the CLM lake). Those counts were of every field
    # ahead of the block while it was last; the positional API is the
    # guard: 299 positional fields at 009f5f0259, 302 since the three
    # correct-mode WB5 switches (wsm3/5/7_conservative_surface, 785951fcfe).
    assert len(positional) == 302
    assert positional[-1] == "aerosol_mp_coupling"


def test_fire_fields_match_their_declaration():
    ours = {f.name: f for f in dataclasses.fields(RunConfig)}
    for field in dataclasses.fields(FireRunFields):
        mine = ours[field.name]
        assert mine.kw_only, field.name
        assert str(mine.type) == getattr(field.type, "__name__", str(field.type)), field.name
        assert mine.default == field.default, field.name


def test_fire_fields_are_keyword_only_in_the_constructor():
    cfg = RunConfig(nx=10, ny=10, nz=10, dx=1000.0, dy=1000.0, ztop=10000.0,
                    dt=6.0, run_seconds=60.0, ifire=0)
    assert cfg.ifire == 0 and cfg.nx == 10
