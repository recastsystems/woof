"""Experimental: the adjoint training route through the native forecast (surface-flux and column-tendency
corrections trained against METAR 2 m temperature and dewpoint). Each module is a command:
``python -m woof.hex.torch_bridge.training.<module> --help``. The guide is docs/differentiable/training.md.
Nothing here runs unless asked; an ordinary forecast is unchanged."""
