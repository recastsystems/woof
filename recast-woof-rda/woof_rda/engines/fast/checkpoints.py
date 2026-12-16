"""Checkpoint replay for a deterministic, out-of-place trajectory."""


def reverse_states(initial, advance, steps, stride=1):
    """Yield (step, state, predecessor) once per step, including step zero.

    With stride one, keep all states. At larger strides, replay the interior
    of one interval at a time. Reuse the original endpoints so observations
    on interval boundaries enter the reverse sweep exactly once.
    """
    if not isinstance(stride, int) or stride < 1:
        raise ValueError("checkpoint_stride must be a positive integer")
    saved = {0: initial}
    state = initial
    for step in range(1, steps + 1):
        state = advance(state)
        if step % stride == 0 or step == steps:
            saved[step] = state
    del state
    end = steps
    while end > 0:
        start = ((end - 1) // stride) * stride
        interval = [saved[start]]
        for _ in range(start + 1, end):
            interval.append(advance(interval[-1]))
        interval.append(saved.pop(end))
        for step in range(end, start, -1):
            yield step, interval[step - start], interval[step - start - 1]
        del interval
        end = start
    yield 0, initial, None
