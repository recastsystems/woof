"""The combined lake start: an ordered list of sources by region, lake by lake.

Breakage it prevents: ``auto`` took only the first automatic row that held
a lake cell, so a domain with the Great Lakes and inland lakes could start
from GLSEA or from the satellite, never both; a lake the satellite saw on
part of its surface started half from the satellite and half from a
forcing up to 6 K away (RRFS's Mille Lacs, 25 Nov 2026); and the daily
satellite file could only come from CoastWatch's ERDDAP, which was down
for hours on 25 and 26 Nov 2026.
"""
from datetime import datetime, timezone
import errno
import io
import socket
from types import SimpleNamespace
from urllib.error import HTTPError, URLError

import numpy as np
import pytest

import woof.ingest.lake_state as obs

NAN = np.nan
START = datetime(2026, 11, 25, 18, tzinfo=timezone.utc)


def _row(rid, **extra):
    return dict(id=rid, research_only=False, licence='free', licence_url='', citation=rid,
                max_age_hours=48, **extra)


def test_each_lake_takes_the_first_source_that_covers_it_and_a_partly_seen_lake_its_median():
    lakes = np.array([1] * 4 + [2] * 4 + [3] * 10 + [4])
    first = _row('glsea')                       # no lake_fill: the cells it covers, as alone
    second = _row('sat', lake_fill='median', lake_fill_min_coverage=0.25)
    w1 = np.full(19, NAN); w1[[0, 2, 3]] = (280., 281., 282.)
    i1 = np.full(19, NAN); i1[[0, 1, 3]] = 0.
    w2 = np.full(19, NAN); w2[:4] = 290.        # lake 1 is GLSEA's: ignored
    w2[[4, 6]] = (275., 277.)                   # lake 2: half seen -> the rest at its median, 276
    w2[8] = 300.                                # lake 3: 1 of 10 seen, under the quarter -> forcing
    values, counts = obs.combine_lake_values(
        [(first, dict(water_temperature=w1, ice_fraction=i1)), (second, dict(water_temperature=w2))], lakes)
    expected = np.full(19, NAN); expected[[0, 2, 3]] = (280., 281., 282.); expected[4:8] = (275., 276., 277., 276.)
    np.testing.assert_array_equal(values['water_temperature'], expected)
    np.testing.assert_array_equal(values['ice_fraction'][:4], i1[:4])
    assert np.isnan(values['ice_fraction'][4:]).all()   # the satellite gives no ice: the forcing's stays
    assert counts == [dict(source='glsea', set_cells=3, lakes=1, filled_cells=0, lakes_below_minimum=0),
                      dict(source='sat', set_cells=4, lakes=1, filled_cells=2, lakes_below_minimum=1)]


def test_lake_medians_even_and_odd_and_a_lake_with_nothing():
    inverse = np.array([0, 0, 0, 1, 1, 1, 1, 2])
    values = np.array([3., 1., 2., 4., 1., NAN, 2., NAN])
    np.testing.assert_array_equal(obs.lake_medians(values, inverse, 3)[:2], (2., 2.))
    assert np.isnan(obs.lake_medians(values, inverse, 3)[2])
    np.testing.assert_array_equal(obs.lake_medians(np.array([4., 1., 3., 2.]), np.zeros(4, int), 1), (2.5,))


def test_the_default_start_is_one_plain_row_and_labels_no_lakes():
    # Breakage it prevents: the shipped default changing before the one-line flip.
    rows = obs.source_rows()
    assert [r for r in rows if rows[r].get('automatic')] == ['glsea']
    assert rows['acspo-l3s-na']['automatic'] is False
    assert obs.asks_by_lake('auto') is False and obs.asks_by_lake('glsea') is False
    assert obs.asks_by_lake('observed') is True and obs.asks_by_lake('acspo-l3s-na') is True
    assert rows['observed']['sources'] == ['glsea', 'acspo-l3s-na']
    assert 'observed' in obs.lake_state_choices()


def _flipped(monkeypatch, served):
    """The table with the satellite copy automatic, and each row's reader stubbed to ``served``."""
    rows = obs.source_rows()
    flipped = {k: dict(v) for k, v in rows.items()}
    flipped['acspo-l3s-na']['automatic'] = True
    monkeypatch.setattr(obs, 'source_rows', lambda *a, **k: flipped)
    monkeypatch.setattr(obs, 'coordinate_coverage', lambda lat, lon, row: dict(covered=float(np.size(lat))))

    def load(row, source, valid_time, lat, lon, **kwargs):
        values = served.get(row['id'])
        if values is None:
            raise ValueError('acspo-l3s-na served no analysis within 48 h')
        return values, dict(source=row['id'], status='bound', errors=[], records=[dict(
            field='water_temperature', valid_time='2026-11-24T12:00:00+00:00', age_hours=30.)])
    monkeypatch.setattr(obs, '_load_row', load)
    return flipped


def test_flipped_auto_combines_glsea_then_the_satellite_and_says_what_each_set(monkeypatch):
    lakes = np.array([7, 7, 9, 9, 9, 5])
    _flipped(monkeypatch, {'glsea': dict(water_temperature=np.array([280., 281., NAN, NAN, NAN, NAN])),
                           'acspo-l3s-na': dict(water_temperature=np.array([290., 290., 279., NAN, 280., NAN]))})
    values, receipt = obs.load_state('auto', START, np.zeros(6), np.zeros(6), lakes=lakes)
    np.testing.assert_array_equal(values['water_temperature'][:5], (280., 281., 279., 279.5, 280.))
    assert np.isnan(values['water_temperature'][5])
    assert receipt['status'] == 'combined' and receipt['source'] == 'glsea+acspo-l3s-na'
    assert receipt['forcing_cells'] == 1 and receipt['lakes'] == 3
    line = obs.describe(receipt)
    assert line.startswith('lake state: auto, each lake from the first source that covers it, of 6 lake '
                           'cells in 3 lakes: glsea set 2 in 1 lakes from the analysis of 2026-11-24T12:00Z '
                           '(30 h before the start); acspo-l3s-na set 3 in 1 lakes (1 of them by their '
                           "lake's median)"), line
    assert line.endswith('forcing kept 1'), line


def test_a_source_that_is_not_served_warns_and_its_lakes_keep_the_forcing(monkeypatch):
    _flipped(monkeypatch, {'glsea': dict(water_temperature=np.array([280., NAN]))})
    values, receipt = obs.load_state('auto', START, np.zeros(2), np.zeros(2), lakes=np.array([1, 2]))
    assert receipt['status'] == 'combined' and receipt['forcing_cells'] == 1
    line = obs.describe(receipt)
    assert line.startswith('WARNING lake state: auto') and 'served no analysis' in line, line


def test_the_observed_row_reads_its_sources_at_their_own_addresses(tmp_path):
    text, sentence = obs.select_lake_state('lake_state_source = "auto"\n', 'observed')
    assert 'lake_state_source = "observed"' in text and 'glsea, acspo-l3s-na' in sentence
    with pytest.raises(ValueError, match='its own address'):
        obs.select_lake_state('lake_state_source = "auto"\n', 'observed', tmp_path / 'x.nc')
    line = obs.plan_sentence(SimpleNamespace(lake_state_source='observed', lake_state_path=''))
    assert line.startswith('lake state: observed') and 'in this order, glsea' in line and '25%' in line


def _netcdf_bytes(path):
    path.write_bytes(b'CDF\x01' + bytes(60))


def test_a_folder_copy_without_the_day_moves_to_the_day_before_at_once(monkeypatch, tmp_path):
    folder = tmp_path / 'copy'; folder.mkdir()
    _netcdf_bytes(folder / 'na-20261124.nc')
    slept = []
    monkeypatch.setattr(obs.time, 'sleep', slept.append)
    row = _row('copy', analysis_hour=12)
    field = dict(name='water_temperature', url=(folder.as_uri() + '/na-{ymd}.nc'))
    attempts = []
    (tmp_path / 'cache').mkdir()
    path, url = obs.acquire_field(row, field, START, {}, tmp_path / 'cache', attempts)
    assert url.endswith('na-20261124.nc') and slept == []
    assert [a['time'] for a in attempts] == ['2026-11-25T12:00:00Z', '2026-11-24T12:00:00Z']
    assert attempts[-1]['outcome'] == 'fetched'


def test_star_s_web_page_404_for_a_day_not_posted_is_a_missing_day(monkeypatch, tmp_path):
    asked, slept = [], []
    monkeypatch.setattr(obs.time, 'sleep', slept.append)

    def urlopen(url, timeout=None):
        asked.append(url)
        if url.startswith('file:'):
            raise URLError(FileNotFoundError(2, 'No such file or directory'))
        if '20261125' in url:
            raise HTTPError(url, 404, 'Not Found', {}, io.BytesIO(b'<!DOCTYPE html><html>STAR</html>'))
        return io.BytesIO(b'CDF\x01' + bytes(60))
    monkeypatch.setattr(obs, 'urlopen', urlopen)
    field = dict(name='water_temperature', url='file:///nonexistent/na-{ymd}.nc', mirrors=[dict(
        url='https://star.invalid/{year}/{doy}/{ymd}120000.nc', html_404_is_missing=True)])
    path, url = obs.acquire_field(_row('copy', analysis_hour=12), field, START, {}, tmp_path, [])
    assert url == 'https://star.invalid/2026/328/20261124120000.nc' and slept == []


def test_a_table_mirror_restates_axes_units_and_quality_for_its_file(monkeypatch, tmp_path):
    from woof.io.classic_product import ClassicProduct
    monkeypatch.setenv(obs.COPY_ROOT_ENV, 'file:///copy')
    valid = datetime(2026, 11, 24, 12, tzinfo=timezone.utc)
    path = tmp_path / 'star.nc'
    lat = np.array([46.27, 46.25, 46.23]); lon = np.array([-93.67, -93.65, -93.63])
    with ClassicProduct(path) as ds:
        for name, size in (('time', 1), ('lat', 3), ('lon', 3)):
            ds.createDimension(name, size)
        v = ds.createVariable('time', 'f8', ('time',)); v.units = 'seconds since 1970-01-01T00:00:00Z'
        v[:] = np.asarray([valid.timestamp()])
        v = ds.createVariable('lat', 'f8', ('lat',)); v.units = 'degrees_north'; v[:] = lat
        v = ds.createVariable('lon', 'f8', ('lon',)); v.units = 'degrees_east'; v[:] = lon
        v = ds.createVariable('sea_surface_temperature', 'f8', ('time', 'lat', 'lon')); v.units = 'kelvin'
        v[:] = np.full((1, 3, 3), 279.5)
        q = np.full((1, 3, 3), 5.); q[0, 0, :] = 3.   # the north row is not quality 5
        v = ds.createVariable('quality_level', 'f8', ('time', 'lat', 'lon')); v.units = '1'; v[:] = q
    row = obs.source_rows()['acspo-l3s-na']
    field = row['field'][0]
    mirror = obs.addresses(field)[1]                # STAR, before ERDDAP
    box = dict(south=20., north=72., west=-170., east=-50.)
    url = obs.format_address(mirror['url'], field, valid, box)
    form_row, form_field = obs.address_form(row, field, url, START, box)
    assert form_row['latitude'] == 'lat' and form_field['units'] == 'kelvin' and form_field['offset'] == 0.0
    values, _ = obs.decode_field(path, form_row, form_field, START, np.array([46.25, 46.27]),
                                 np.array([-93.65, -93.65]))
    assert values[0] == pytest.approx(279.5) and np.isnan(values[1])
    # The primary address is decoded in the row's own form.
    primary = obs.format_address(field['url'], field, valid, box)
    assert obs.address_form(row, field, primary, START, box) == (row, field)


def test_a_last_resort_mirror_is_asked_once(monkeypatch, tmp_path):
    # Breakage it prevents: CoastWatch down held every start 85 s on its retries (26 Nov 2026 06:20Z).
    asked, slept = [], []
    monkeypatch.setattr(obs.time, 'sleep', slept.append)

    def urlopen(url, timeout=None):
        asked.append(url)
        raise HTTPError(url, 502, 'Bad Gateway', {}, io.BytesIO(b''))
    monkeypatch.setattr(obs, 'urlopen', urlopen)
    field = dict(name='water_temperature', url='https://primary.invalid/{ymd}.nc',
                 mirrors=[dict(url='https://erddap.invalid/{ymd}.nc', tries=1)])
    with pytest.raises(obs.LakeAnalysisUnavailable, match='did not answer'):
        obs.acquire_field(_row('copy', analysis_hour=12), field, START, {}, tmp_path, [])
    assert [u.split('/')[2] for u in asked] == ['primary.invalid'] * 4 + ['erddap.invalid']
    assert obs.source_rows()['acspo-l3s-na']['field'][0]['mirrors'][1]['tries'] == 1


def test_the_site_copy_is_asked_only_where_its_folder_is_named(monkeypatch):
    # Breakage it prevents: the package's first address for the satellite row was one machine's folder.
    field = obs.source_rows()['acspo-l3s-na']['field'][0]
    monkeypatch.delenv(obs.COPY_ROOT_ENV, raising=False)
    public = [a['url'] for a in obs.addresses(field)]
    assert public and not any('copy_root' in u or u.startswith('file:') for u in public)
    assert public[0].startswith('https://www.star.nesdis.noaa.gov/')
    monkeypatch.setenv(obs.COPY_ROOT_ENV, 'file:///srv/acspo/')
    first = obs.addresses(field)[0]['url']
    assert obs.format_address(first, field, START, {}) == 'file:///srv/acspo/acspo-l3s-na-20261125.nc'


def test_two_threads_fetching_the_same_day_each_get_the_file(tmp_path, monkeypatch):
    """An ensemble starts its members' lake states on threads of one process. With a partial file named
    by the process id alone, two members fetching the same day shared it, and the second found it renamed
    away (FileNotFoundError) and started from an older analysis than its siblings (time-lagged, 28 Nov)."""
    import io
    import threading

    from woof.ingest import lake_state

    both_open = threading.Barrier(2)

    class Slow(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self, n=-1):
            block = super().read(n)
            if block:
                both_open.wait(timeout=10)
            return block

    monkeypatch.setattr(lake_state, "urlopen", lambda url, timeout=30: Slow(b"CDF" + b"\0" * 64))
    path = tmp_path / "day.nc"
    errors = []

    def fetch():
        try:
            lake_state._fetch("https://example.invalid/day.nc", path)
        except Exception as error:  # noqa: BLE001 - the test reports any
            errors.append(repr(error))

    workers = [threading.Thread(target=fetch) for _ in range(2)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(timeout=30)
    assert errors == []
    assert path.read_bytes().startswith(b"CDF")
    assert not list(tmp_path.glob("*.part"))


def test_a_publish_refused_once_as_windows_refuses_it_still_lands_the_day(tmp_path, monkeypatch):
    """THE BREAKAGE THIS PREVENTS: on Windows the second of two members moving the same day into place at once
    was refused (PermissionError 13, public ci 48102746724, cpu windows-2025) by Path.replace, and its lake
    state failed.  _fetch publishes through woof.filesystem_paths.replace_file_with_retry; the refusal is
    played here, once, on every platform."""
    import os

    from woof.ingest import lake_state

    class Body(io.BytesIO):
        def __exit__(self, *exc):
            return False

    real_replace = os.replace
    refused = []

    def replace(src, dst):
        if not refused:
            refused.append(dst)
            raise PermissionError(13, "Access is denied")
        return real_replace(src, dst)

    # On Windows replace_file_with_retry renames with POSIX semantics first and reaches os.replace only when that
    # rename is refused. On the hosted runner the first rename succeeded, so nothing was refused and this test
    # failed (public ci 48251380541, cpu windows-2025). It is refused here too, so the retry runs on every platform.
    from woof import filesystem_paths

    def refuse_posix_rename(source, destination):
        raise PermissionError(13, "Access is denied")

    monkeypatch.setattr(filesystem_paths, "_windows_posix_replace", refuse_posix_rename)

    monkeypatch.setattr(lake_state, "urlopen", lambda url, timeout=30: Body(b"CDF" + b"\0" * 64))
    monkeypatch.setattr(os, "replace", replace)
    path = tmp_path / "day.nc"
    lake_state._fetch("https://example.invalid/day.nc", path)
    assert refused and path.read_bytes().startswith(b"CDF")
    assert not list(tmp_path.glob("*.part"))


def test_a_read_that_times_out_resumes_where_it_stopped(tmp_path, monkeypatch):
    """NOAA STAR's ACSPO lake file is about 420 MB. Three reads timed out and each retry began again
    from byte 0 while the run held its card (1,110 s against 167 s, 28 Nov). A retry now asks for the
    rest with an HTTP range and appends when the server answers 206; a 200 answer starts over."""
    import io
    import socket

    from woof.ingest import lake_state

    whole = b"CDF" + bytes(range(256)) * 40
    cut = 3000
    asked = []

    class Answer(io.BytesIO):
        def __init__(self, data, status, fail_after=None):
            super().__init__(data)
            self.status, self.fail_after, self.sent = status, fail_after, 0

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self, n=-1):
            if self.fail_after is not None and self.sent >= self.fail_after:
                raise socket.timeout("timed out")
            block = super().read(min(n, 1000) if n and n > 0 else 1000)
            self.sent += len(block)
            return block

    def urlopen(request, timeout=30):
        rng = request.get_header("Range") if hasattr(request, "get_header") else None
        asked.append(rng)
        if rng is None:
            return Answer(whole, 200, fail_after=cut)
        start = int(rng.split("=")[1].rstrip("-"))
        return Answer(whole[start:], 206)

    monkeypatch.setattr(lake_state, "urlopen", urlopen)
    monkeypatch.setattr(lake_state, "FETCH_RETRY_DELAYS", (0.0, 0.0, 0.0))
    path = tmp_path / "day.nc"
    attempts = []
    assert lake_state._fetch_with_retries("https://example.invalid/day.nc", path, "t", attempts) == "fetched"
    assert path.read_bytes() == whole
    assert asked == [None, f"bytes={cut}-"]
    assert len(attempts) == 2 and attempts[-1]["outcome"] == "fetched"
    assert not list(tmp_path.glob("*.part"))


def _glsea_water():
    row = obs.source_rows()['glsea']
    return row, next(f for f in row['field'] if f.get('dataset') == 'GLSEA_ACSPO_GCS')


_BOX = dict(south=42., north=43., west=-81., east=-80.)


@pytest.mark.parametrize('reason', [
    ConnectionRefusedError(errno.ECONNREFUSED, 'Connection refused'),  # 111 on Linux, 10061 on Windows
    socket.gaierror(-3, 'Temporary failure in name resolution'),
    OSError(errno.ENETUNREACH, 'Network is unreachable'),
], ids=['refused', 'no-name', 'no-route'])
def test_an_address_this_machine_cannot_reach_is_asked_once_with_no_wait(monkeypatch, tmp_path, reason):
    """No route to the address: no wait changes it, so it is asked once.

    Breakage it prevents: offline (or behind a proxy that refuses), every
    start of a domain with Great Lakes cells slept the retry delays (85 s)
    before taking the forcing's lakes: `woof go` on a prepared 424 x 316
    default-suite domain took 131 s warm against 46 s with the analysis
    served (24 GB sm_89 card, 29 Nov 2026).
    """
    row, water = _glsea_water()
    asked, slept = [], []

    def urlopen(url, timeout=None):
        asked.append(url)
        raise URLError(reason)
    monkeypatch.setattr(obs, 'urlopen', urlopen)
    monkeypatch.setattr(obs.time, 'sleep', slept.append)
    with pytest.raises(obs.LakeAnalysisUnavailable, match='no connection could be opened.*lake_state_path'):
        obs.acquire_field(row, water, START, _BOX, tmp_path)
    assert slept == [] and len(asked) == len(obs.addresses(water))


def test_a_timed_out_request_still_waits_out_the_retries(monkeypatch, tmp_path):
    row, water = _glsea_water()
    asked, slept = [], []

    def urlopen(url, timeout=None):
        asked.append(url)
        raise URLError(socket.timeout('timed out'))
    monkeypatch.setattr(obs, 'urlopen', urlopen)
    monkeypatch.setattr(obs.time, 'sleep', slept.append)
    with pytest.raises(obs.LakeAnalysisUnavailable, match='did not answer after 4 tries'):
        obs.acquire_field(row, water, START, _BOX, tmp_path)
    assert slept == list(obs.FETCH_RETRY_DELAYS) and len(asked) == 4
