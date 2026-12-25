"""A rolling checkpoint's record pickles, so a run on several cards can seal its checkpoint manifests.

THE BREAKAGE THIS PREVENTS: a run on several cards pickles its route, which holds the rolling checkpoint record, into
each checkpoint's manifest; the record held a lambda, and every rank-process forecast stopped at its first rolling
checkpoint ("Can't get local object 'Rolling.__init__.<locals>.<lambda>'")."""
import pickle

from woof.hex.rolling_checkpoint import Rolling


def test_the_record_pickles_with_its_own_note_and_with_a_callers(tmp_path, capsys):
    for note in (None, lambda line: None):
        back = pickle.loads(pickle.dumps(Rolling(tmp_path, note=note), protocol=5))
        assert back.folder == tmp_path and back.files == []
        back._skip("a test")
        assert "no rolling checkpoint this hour: a test" in capsys.readouterr().err
