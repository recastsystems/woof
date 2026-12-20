# Vapor relaxation on a specified domain

`woof run --wrfinput INPUT --outdir OUTPUT --qv-relaxation-mass step_start`
enables an experimental change to the first Runge–Kutta stage. An experiment
file can select the same behavior with `qv_relaxation_mass = "step_start"`
in `[shared]`. The default is `"standard"`.

The specified domain holds one vapor tendency for the whole step. With fast
numerics the acoustic update can change dry mass before vapor transport starts.
The standard capture uses that updated mass to couple the vapor mixing ratio.
The experimental capture uses the mixing ratio and dry mass saved together
at the start of the step. This prevents a change in dry mass alone from
creating a relaxation tendency against an initially matching boundary.
Strict numerics already use the saved pair.

The switch leaves the specified row, relaxation weights, other scalars and
online nest forcing unchanged. Both choices use the same prepared boundary
files. Keep the same choice when restarting a forecast. The selected value
appears in the translated experiment file when requested on the command line.
This option has no demonstrated skill advantage for straight rain bands.
