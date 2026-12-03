"""The stock-WRF go route binds checkpoint selection and retention."""
import argparse
import os
from datetime import datetime
from types import SimpleNamespace

from woof import go_cli


def test_native_go_forwards_checkpoint_controls(tmp_path, monkeypatch):
    """``--native-shared-gpu`` is normalized inside the door
    (wrfinput_go.validate_controls, d613165ee1), so the door is run for real
    and the forecast runner it calls is the one replaced."""
    from woof import wrfinput_go
    from woof import wrfinput_forecast
    from woof.resume import KEEP_CHECKPOINTS_ENV
    parser = argparse.ArgumentParser(); go_cli._add_go_arguments(parser)
    args = parser.parse_args(['--wrfinput', str(tmp_path), '--native-shared-gpu',
        '--checkpoint-at', 'end', '--keep-checkpoints', '2', '--products', 'none'])
    resolved = SimpleNamespace(experiment=SimpleNamespace(
        start_time=datetime(2026, 10, 2, 21)))
    monkeypatch.setattr(wrfinput_go, '_resolve_inputs',
                        lambda directory, received: resolved)
    seen = {}

    def run(directory, outdir, **kwargs):
        seen.update(kwargs, directory=directory,
                    keep=os.environ.get(KEEP_CHECKPOINTS_ENV))
        return 0
    monkeypatch.setattr(wrfinput_forecast, 'run_wrf_forecast', run)
    assert go_cli._go_wrfinput(args) == 0
    assert seen['directory'] == tmp_path
    assert seen['checkpoint_at'] == 'end'
    assert seen['allow_shared_gpu'] is True
    assert seen['exclusive_gpu'] is False
    assert seen['keep'] == '2'
    assert seen['render_products'] == 'none'
