"""Item 146: a suite is planned over any number of machines, each row on one."""
import json

import pytest

from woof.nwpsuite import overlay
from woof.nwpsuite.cli import initialize
from woof.nwpsuite.planner import plan_suite


@pytest.fixture(autouse=True)
def shipped_tables_only(monkeypatch):
    monkeypatch.setattr(overlay, 'installed', lambda: ())


def _receipt(path, host, cards=8):
    data = dict(host=host, gpuwm_version='2.8.9', host_ram_bytes=768 * 2**30,
                devices=[dict(index=i, uuid=f'{host}-{i}',
                              name='NVIDIA RTX PRO 6000 Blackwell Server Edition',
                              memory_total_bytes=97887 * 1048576) for i in range(cards)])
    path.write_text(json.dumps(data))
    return str(path)


def test_three_boxes_are_planned_and_each_carries_work(tmp_path):
    boxes = ",".join(_receipt(tmp_path / f'{h}.json', h) for h in ('one', 'two', 'three'))
    suite = initialize('US', boxes)
    assert [b['id'] for b in suite['box']] == ['a', 'b', 'c']
    used = {row['box'] for row in suite['system'] if row.get('enabled', True)}
    assert used == {'a', 'b', 'c'}
    plan = plan_suite(suite)
    assert {box['id'] for box in plan['boxes']} == {'a', 'b', 'c'}
    for job in plan['jobs']:
        assert job['box'] in {'a', 'b', 'c'}


def test_a_row_lands_only_on_a_machine_with_its_cards(tmp_path):
    boxes = ",".join([_receipt(tmp_path / 'big1.json', 'big1'),
                      _receipt(tmp_path / 'big2.json', 'big2'),
                      _receipt(tmp_path / 'small.json', 'small', cards=2)])
    suite = initialize('US', boxes)
    cards = {b['id']: b['cards'] for b in suite['box']}
    for row in suite['system']:
        need = row.get('cards_per_member', 1) if row.get('members') else row.get('cards', 1)
        assert cards[row['box']] >= need, row['id']


def test_two_boxes_keep_the_template_placement(tmp_path):
    boxes = ",".join(_receipt(tmp_path / f'{h}.json', h) for h in ('one', 'two'))
    suite = initialize('US', boxes)
    placed = {row['id']: row['box'] for row in suite['system']}
    assert placed['cam-det'] == 'a' and placed['global-det'] == 'b'


def test_box_identifiers_do_not_run_out():
    from woof.nwpsuite.cli import box_identifier
    assert [box_identifier(i) for i in (0, 1, 25, 26, 27, 51, 52)] == \
        ['a', 'b', 'z', 'aa', 'ab', 'az', 'ba']
