// gpuwm closed Thompson (gpuwm/core/thompson_closed.py): what falls works on the layers' own mass.
//
// THE BREAKAGE THIS PREVENTS.  Thompson works the air's density out again after every phase change, from the new
// temperature and vapour, and every fall uses the newest one.  The model keeps each layer's dry air through the call, so
// the ground got more or less water than the layers lost: a storm column that warms loses rain on the way down, one that
// cools gains some.  The gas constants differ as well (287.04 and 0.622 here, 287 and 461.6 in the model): 0.014 per cent
// of all rain, always to the same side.  The fall kernels take the density from pressure, temperature and vapour and use
// pressure for nothing else, so they are handed the pressure at which that expression gives the layer's own density.

// The dry air of each layer, from the state handed in and with the model's gas constants.
extern "C" __global__ void thompson_layer_air(
        const float* __restrict__ temperature, const float* __restrict__ pressure, const float* __restrict__ qv,
        float* __restrict__ layer_air, int size)
{
    const int idx = (int)((size_t)blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= size) return;
    layer_air[idx] = pressure[idx] / (287.0f * temperature[idx] * (1.0f + qv[idx] * (461.6f / 287.0f)));
}

// Before anything falls: the two densities that turn a mixing ratio into what a layer holds become the layer's own (the
// rain's keeps its zero, no rain, and its sign, rain rewritten by the evaporation), and layer_air becomes the pressure
// the fall kernels are handed.
extern "C" __global__ void thompson_fall_air(
        const float* __restrict__ temperature, const float* __restrict__ qv, float* __restrict__ layer_air,
        float* __restrict__ frozen_density, float* __restrict__ rain_density, int size)
{
    const int idx = (int)((size_t)blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= size) return;
    const float own = layer_air[idx], rain = rain_density[idx];
    frozen_density[idx] = own;
    if (rain != 0.0f) rain_density[idx] = rain < 0.0f ? -own : own;
    layer_air[idx] = own * (287.04f * temperature[idx] * (fmaxf(1.0e-10f, qv[idx]) + 0.622f)) * (1.0f / 0.622f);
}
