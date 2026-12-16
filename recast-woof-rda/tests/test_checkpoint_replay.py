import pytest

from woof_rda.engines.fast.checkpoints import reverse_states


@pytest.mark.parametrize("steps,stride", [(0, 1), (7, 1), (7, 3), (7, 8), (300, 18)])
def test_reverse_states(steps, stride):
    visits = []

    def advance(x):
        visits.append(x)
        return 2*x + 1

    result = list(reverse_states(0, advance, steps, stride))
    assert result == [(i, 2**i - 1, 2**(i-1) - 1 if i else None)
                      for i in range(steps, -1, -1)]
    assert len(visits) == 2*steps - (steps + stride - 1)//stride


@pytest.mark.parametrize("stride", [0, -1, 1.5])
def test_invalid_stride(stride):
    with pytest.raises(ValueError, match="checkpoint_stride"):
        list(reverse_states(1, lambda s: s + 1, 2, stride))
