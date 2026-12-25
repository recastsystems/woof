// The heat the last step's rain and snow take from the sea's surface, W/m2, on top of the sensible heat flux.  WRF gives
// the skin none.  A drop arrives at the air's wet-bulb temperature: 54 W/m2 for 10 mm/h, 26 C, 80 % and a sea of 28 C.
// Snow and ice take their latent heat of melting.
extern "C" __global__ void sstskin_with_rain_heat(
    const float* xland, const float* hfx, const float* tsk, const float* air, const float* pressure, const float* qv,
    const float* fallen, const float* frozen, const float* convective, float* with_rain, float dt, int n)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    with_rain[i] = hfx[i];
    const float large = fmaxf(fallen[i], 0.f)/dt, solid = large*fminf(fmaxf(frozen[i], 0.f), 1.f);
    const float liquid = large - solid + (convective ? fmaxf(convective[i], 0.f) : 0.f);
    if (xland[i] < 1.5f || !(liquid + solid > 0.f)) return;
    const float ta = air[i], le = 2.501e6f - 2370.f*(ta - 273.15f);
    float bulb = ta;
    for (int k = 0; k < 4; ++k) {                    // cp (ta - bulb) = le (qsat(bulb) - qv), Newton's steps
        const float es = 611.2f*expf(17.67f*(bulb - 273.15f)/(bulb - 29.65f));
        const float qs = .622f*es/(pressure[i] - es);
        const float slope = qs*(17.67f*243.5f/((bulb - 29.65f)*(bulb - 29.65f)))*pressure[i]/(pressure[i] - es);
        bulb -= (le*(qs - qv[i]) - 1004.5f*(ta - bulb))/(le*slope + 1004.5f);
    }
    with_rain[i] += liquid*4190.f*(tsk[i] - bulb) + solid*3.34e5f;
}
