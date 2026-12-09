from types import SimpleNamespace

from woof.hex import ad_doors as doors


def test_existing_generated_row_can_select_live_mynn_for_a_full_hour():
    template = doors.load_table()["rows"]["hrrrv5-any"]
    previous = template["boundary_layer"]["routes"]["guarded"]
    saved = {
        "generated": {"from_row": "hrrrv5-any", "suite": "hrrrv5"},
        "boundary_layer": {"default": "guarded", "routes": {"guarded": previous}},
    }
    parsed = SimpleNamespace(boundary_layer="training-live", cloud_derivative=None)
    doors.boundary_layer_for_window(parsed, saved, 24, 150, "adjoint-test")
    assert parsed.boundary_layer == "training-live"
    (_, name, route), = doors.line_routes(saved, parsed)
    assert name == "training-live"
    assert route["window_env"] == previous["window_env"]
    assert doors.boundary_layer_route(saved, None) == ("guarded", previous, True)
    images = route["scheme_bundle"]["images"]
    assert set(images) == {f"p3/rel.{i}.cubin" for i in range(3)}
    for i in range(3):
        item = images[f"p3/rel.{i}.cubin"]
        assert item["path"] == f"latest/aux/bl-training-live/rel.{i}.cubin"
        assert item["arch"] == "sm_120"
