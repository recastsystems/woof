"""A point forecast needs older history to split precipitation by type."""
from woof.live_columns import LiveColumns


def test_prefix_visible_only_to_column_diagnostics(tmp_path):
    def name(hour, domain="d01"):
        return f"wrfout_{domain}_2026-01-02_{hour:02d}_00_00"

    old, new = tmp_path / "old" / "wrfout", tmp_path / "new" / "wrfout"
    old.mkdir(parents=True)
    new.mkdir(parents=True)
    for h in (0, 2, 4, 6):
        (old / name(h)).write_text(f"old-{h}")
    (old / name(0, "d02")).touch()
    (old / (name(1) + ".tmp")).touch()
    seal = old.parent / "gpuwmrst_d01_2026-01-02_02_00_00__abc.npz"
    seal.touch()
    for h in (4, 6):
        (new / name(h)).write_text(f"new-{h}")
    seen = []

    def render(frame, out, **kwargs):
        seen.append([p.read_text() for p in sorted(frame.resolve().parent.glob("wrfout_*"))])
        return []

    columns = LiveColumns(tmp_path / "columns", writer=render)
    columns.restart = seal
    columns.frame_committed(domain=1, valid_time=None, path=new / name(6))
    columns.stop()
    assert seen == [["old-0", "old-2", "new-4", "new-6"]]
    assert sorted(p.name for p in new.iterdir()) == [name(4), name(6)]
    assert (old / name(6)).read_text() == "old-6"


def test_column_reader_can_finish_during_frame_hash(tmp_path):
    """Finishing a restart column must not change the published inode."""
    from woof.live_columns import _column_history
    from woof.output_identity import _hash_open_file, _revision

    previous = tmp_path / "old" / "wrfout"
    current = tmp_path / "new" / "wrfout"
    previous.mkdir(parents=True)
    current.mkdir(parents=True)
    seal = previous.parent / "gpuwmrst_d01_2026-01-02_02_00_00__abc.npz"
    seal.touch()
    prior = previous / "wrfout_d01_2026-01-02_02_00_00"
    prior.write_bytes(b"earlier")
    frame = current / "wrfout_d01_2026-01-02_03_00_00"
    frame.write_bytes(b"published")
    links = frame.stat().st_nlink
    with frame.open("rb") as handle:
        with _column_history(frame, seal) as view:
            assert view.read_bytes() == frame.read_bytes()
            assert (view.resolve().parent / prior.name).read_bytes() == prior.read_bytes()
            # The receipt worker can open the same file as the column reader.
            during = frame.stat().st_nlink
            before = _revision(handle)
        # The diagnostic worker has now removed its temporary view.
        _hash_open_file(frame, handle, before)
        assert during == links == frame.stat().st_nlink
