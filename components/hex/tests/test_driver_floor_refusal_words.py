"""The door's sentence for a run its admission passed and the driver's device-memory floor refused compares the floor
the driver applied. THE BREAKAGE IT PREVENTS: on 17 Dec 2026 a 610,089-cell mesh on two 32 GB cards was refused on
32,832,115,635 B, the door's own per-card sum, after another process took about 360 MiB of card 0; the sentence read
the whole-run single-card price from --required-free-bytes (36,749.5 MiB) and called the two gates a defect."""
from types import SimpleNamespace

from woof.hex.forecast_door import driver_floor_refusal

MIB = 2 ** 20
PER_CARD = 32_832_115_635            # 31,311.1 MiB: predicted 28,107.9 + margin 3,203.2
WHOLE_RUN = int(36_749.5 * MIB)      # the single-card price in --required-free-bytes
ERROR = MemoryError("full-physics x4 requires at least 32832115635 free device bytes; got 32452509696 free on the "
                    "card plus 0 already held by this process's pool, 32452509696 available")


def _admission():
    return SimpleNamespace(required_bytes=PER_CARD, free_bytes=int(31_458.4 * MIB))


def test_a_multi_card_refusal_names_the_card_that_lost_memory():
    words = driver_floor_refusal(ERROR, _admission(), ["--devices", "0,7", "--required-free-bytes", str(WHOLE_RUN)])
    assert words.startswith("the card's free device memory fell between the door's admission and the driver's floor")
    assert "31,311.1" in words and "disagree" not in words and "36,749.5" not in words


def test_a_one_card_refusal_reads_the_same():
    words = driver_floor_refusal(ERROR, _admission(), ["--required-free-bytes", str(PER_CARD)])
    assert words.startswith("the card's free device memory fell between")


def test_a_real_disagreement_is_still_reported():
    other = MemoryError("full-physics x4 requires at least 38534000000 free device bytes; got 1 free")
    words = driver_floor_refusal(other, _admission(), ["--required-free-bytes", str(PER_CARD)])
    assert "the two gates disagree" in words


def test_an_allocation_that_failed_inside_the_run_is_the_runs_own(tmp_path):
    """It was blamed on another program: the sentence above, for a run that itself held the card."""
    from woof.hex import out_of_memory
    from woof.hex.forecast_door import memory_words

    assert out_of_memory.find(ERROR) is None                      # the start-time floor keeps its own sentence
    assert memory_words(ValueError("bad namelist"), SimpleNamespace(out=tmp_path)) is None
    inner = MemoryError("Out of memory allocating 1,073,741,824 bytes (allocated so far: 30,000,000,000 bytes).")
    seam = RuntimeError("the physics seam is retired and the run stops at the last boundary")
    seam.__cause__ = inner
    (tmp_path / "history.2026-12-08_03.00.00.nc").touch()
    (tmp_path / "history.2026-12-08_00.00.00.nc").touch()
    for error in (inner, seam, RuntimeError("rank 1 stopped: OutOfMemoryError: Out of memory allocating 5 bytes")):
        words = memory_words(error, SimpleNamespace(out=tmp_path, lbc_dir=None, samehost_devices="0,1"))
        assert words.startswith("The forecast ran out of card memory while it ran")
        assert "valid at 2026-12-08 03:00 UTC" in words and "--devices 0,1,2,3" in words
        assert "Another process" not in words and "seam" not in words


def test_what_makes_it_fit_follows_the_run(tmp_path, monkeypatch):
    from woof.hex import out_of_memory

    found = out_of_memory.find(MemoryError("Out of memory allocating 8 bytes"))
    monkeypatch.setenv("GPUWM_FWD_SPEED", "1")
    words = out_of_memory.words(found, out=tmp_path, mpas_suites=True, regional=True,
                                use=lambda: (20 * 1024 * MIB, 3 * 1024 * MIB, 24 * 1024 * MIB))
    assert "GPUWM_FWD_SPEED=0" in words and "--radius-km" in words and "no history file yet" in words
    assert "held 20,480 MiB of the card's 24,576 MiB" in words and "nvidia-smi" in words
    host = out_of_memory.words(out_of_memory.find(MemoryError("Unable to allocate 3.1 GiB for an array")), out=tmp_path)
    assert host.startswith("The forecast ran out of this computer's memory")


def test_the_mpas_suites_say_it_too(tmp_path, monkeypatch):
    """The MPAS suite route let the error through as a bare traceback."""
    import inspect

    from woof.hex import forecast_door

    source = inspect.getsource(forecast_door)
    handler = source.split("    except (ValueError, OSError, RuntimeError, MemoryError) as error:\n", 1)[1].split("\n    started", 1)[0]
    assert "raise _refuse(memory_words(error, arguments, mpas_suites=True) or str(error)) from error" in handler
