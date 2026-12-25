"""A region that names no cards runs on the free ones that pay, and its refusal says how many hold it."""
from types import SimpleNamespace

from woof.hex import card_choice as cc

GIB = 1024**3


def test_the_regional_door_names_its_cards_and_refuses_before_a_download(monkeypatch):
    from woof.hex import regional_door as rd

    value = {"forecast_args": ["--physics-suite", "hrrrv5"], "paths": {"init": "/nowhere/init.nc", "vertical_spec": ""}}
    monkeypatch.setattr(rd, "_forecast_levels", lambda value: 59)
    monkeypatch.setattr("woof.hex.rank_processes.supported", lambda: (True, "linux"))
    memory = {card: (95 * GIB, 96 * GIB) for card in range(4)}
    monkeypatch.setattr(cc, "visible_memory", lambda: memory)
    monkeypatch.setattr("woof.hex.host_memory.would_take", lambda *a, **k: False)     # this machine's memory is not the case here
    plain = SimpleNamespace(samehost_devices=None)
    assert rd.region_cards(plain, value, 558_999)["devices"] == "0,1,2,3"
    assert rd.region_cards(SimpleNamespace(samehost_devices="0"), value, 558_999) is None
    held = dict(value, forecast_args=[*value["forecast_args"], "--fullstep-local-timestep"])
    assert rd.region_cards(plain, held, 558_999) is None
    # One 32 GB card and a region of 560,000 cells: said before anything is fetched, with the count that holds it.
    memory.clear()
    memory[0] = (31 * GIB, 32 * GIB)
    words = rd.early_card_refusal(rd.region_cards(plain, value, 558_999))
    assert words.startswith("This region is about 558,999 cells") and "cards like these hold it" in words
    assert "Nothing was built or downloaded." in words
    memory[0] = (95 * GIB, 96 * GIB)
    assert rd.early_card_refusal(rd.region_cards(plain, value, 300_000)) is None


def test_the_one_card_refusal_of_a_region_says_how_many_cards():
    from woof.hex.forecast_door import one_card_refusal

    words = one_card_refusal(mesh="cull", cells=558_999, levels=59, suite="hrrrv5", free=31 * GIB, total=32 * GIB,
                             required=95 * GIB, peak=86 * GIB, priced=lambda fraction: 95 * GIB, run_margin=0.1,
                             regional=True)
    assert "cards like this one: woof hex regional --devices 0,1," in words
