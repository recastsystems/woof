"""Native SST verification: ``python -m woof.ocean.mixed_layer.verify REQUEST``.

The JSON request names forecast NetCDFs, OISST NetCDFs, NDBC standard-met
files and station positions. Rust decodes, matches and scores; Python only
resolves the installed bridges. See README.md for the request contract.
"""
import argparse
from pathlib import Path
from woof.obs.frontdoor import FrontDoor
from woof.netcdf_bridge import resolve_netcdf_bin

ABI = 'gpuwm-ocean-sst-verify-v1\tdaily-mean\tndbc-WTMP\tgreat-circle\tpaired-change'
DOOR = FrontDoor('rw_ocean_verify', 'GPUWM_RW_OCEAN_VERIFY',
                 'ocean SST verification', ABI)


def run_request(run: Path, oisst, buoys, output: Path | None) -> Path:
    """Write the request for a run folder: its outer domain's history is the forecast."""
    import json
    from woof.render_layout import history_frames
    rows = []
    for text in buoys:
        station, latitude, longitude, path = text.split(',', 3)
        rows.append({'id': station, 'latitude': float(latitude), 'longitude': float(longitude),
                     'path': str(Path(path).resolve())})
    request = {
        'forecast': [str(frame.path.resolve()) for frame in history_frames(run) if frame.grid == 'd01'],
        'oisst': [str(Path(path).resolve()) for path in oisst],
        'buoys': rows,
        'output': str((output or run / 'ocean-verification.json').resolve()),
    }
    path = run / 'ocean-verification-request.json'
    path.write_text(json.dumps(request, indent=2) + '\n', encoding='utf-8')
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(prog='woof verify sst', description=__doc__)
    parser.add_argument('request', type=Path,
                        help='the request JSON, or a run folder (its d01 history is the forecast)')
    parser.add_argument('--oisst', type=Path, nargs='+', default=[],
                        help='with a run folder: the OISST daily NetCDF files, in time order')
    parser.add_argument('--buoy', action='append', default=[], metavar='ID,LAT,LON,PATH',
                        help='with a run folder: one NDBC standard-met file and its station; repeat per buoy')
    parser.add_argument('--out', type=Path, default=None,
                        help='with a run folder: the scores JSON (default RUN/ocean-verification.json)')
    args = parser.parse_args(argv)
    if args.request.is_dir():
        args.request = run_request(args.request, args.oisst, args.buoy, args.out)
    binary = DOOR.require()
    ok, detail = DOOR.probe(binary)
    if not ok:
        raise RuntimeError(detail)
    record = DOOR.run('score', [str(args.request.resolve()), str(resolve_netcdf_bin())],
                      schema='gpuwm-ocean-sst-verification-v1', binary=binary)
    print(record['output'])


if __name__ == '__main__':
    main()
