# Vapor relaxation on a specified domain

`qv_relaxation_mass = "step_start"` in `[shared]` enables an experimental
change to the first Runge–Kutta stage. The default is `"standard"`. For WRF
inputs, `woof run --wrfinput INPUT --outdir OUTPUT --qv-relaxation-mass step_start`
selects the same.

The specified domain holds one vapor tendency for the whole step. With fast
numerics the acoustic update can change dry mass before vapor transport starts.
The standard capture uses that updated mass to couple the vapor mixing ratio.
The experimental capture uses the mixing ratio and dry mass saved together
at the start of the step. This prevents a change in dry mass alone from
creating a relaxation tendency against an initially matching boundary.
Strict numerics already use the saved pair.

The switch leaves the specified row, relaxation weights, other scalars and
online nest forcing unchanged. Both choices use the same prepared boundary
files. Keep the same choice when restarting a forecast. It does not remove a
straight rain band along a boundary: in a 3 km forecast the band stayed 209 km
long with either choice.
