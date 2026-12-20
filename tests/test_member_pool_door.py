"""`woof run --wrfinput DIR --analysis BUNDLE --member-pool` files one forecast as a one-member pooled ensemble.

THE BREAKAGE THIS PREVENTS (17 Dec 2026): an ensemble whose members each start from their own analysis bundle ran
each member as a plain `woof run --wrfinput ... --analysis ...` forecast, which files no member, so
`woof ensemble-products` had nothing to pool; and `--analysis` refused any member request, a one-member pool
included. Experimental and opt-in: without --member-pool nothing changes. Each refusal names what to do instead.
"""
from __future__ import annotations

import pytest

from woof import cli


def _args(argv):
    return cli.build_parser().parse_args(argv)


def test_without_the_flag_nothing_is_asked_of_the_run(tmp_path):
    args = _args(["run", "--wrfinput", str(tmp_path)])
    assert getattr(args, "member_pool", None) in (None, False)


def test_the_flag_parses_on_run(tmp_path):
    args = _args(["run", "--wrfinput", str(tmp_path), "--member-pool"])
    assert args.member_pool is True


def test_a_member_pool_without_wrfinput_is_refused_by_name(tmp_path):
    args = _args(["run", "--met-em", str(tmp_path), "--member-pool"])
    with pytest.raises(ValueError, match="--member-pool files a --wrfinput forecast as one member"):
        cli._dispatch_with_outputs(args)


def test_a_member_pool_is_one_member(tmp_path):
    args = _args(["run", "--wrfinput", str(tmp_path), "--member-pool", "--members", "2"])
    with pytest.raises(ValueError, match="--member-pool files one forecast as one member; drop --members"):
        cli._dispatch_with_outputs(args)


def test_the_request_is_one_pooled_member():
    from woof.ensemble.door import request_for_inputs
    request = request_for_inputs(override={"members": 1, "member_pool": True}, members=None, keep_member_files=None)
    assert request.members == 1 and request.member_pool is True and request.recipe is None
