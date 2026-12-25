"""Fast CAM internal REAL32 image; strict CAM keeps the native REAL(R8) image.

Only production tiers (explicit longwave and shortwave selectors) use this
transform. The native argument ABI and saved-field byte offsets stay fixed.
The Rust reader packs REAL(R8) fields as REAL32 at those offsets. Workspace
bounds remain the conservative native bounds; the absorption arena uses the
active scalar width. Standalone oracle entry points keep their native image.
"""
import re


# The shortwave's delta-Eddington layer (module_ra_cam.F raddedmx) divides by
# 1 - (lm mu)**2.  The exact reflection and transmission stay finite where that
# passes through zero, but a REAL32 evaluation is off by about 1e-7 over the
# divisor, and a domain evaluates tens of millions of layers a call: the few
# that land within 1e-6 of it return any value at all.  Below this divisor the
# layer is evaluated in REAL(R8), as native CAM evaluates every layer.
RESONANT_DIVISOR = 1e-2

_LAYER_R8 = """
__device__ __noinline__ void cam_resonant_layer(float ws,float gs,float ts,float mu,
    float* rdir,float* rdif,float* tdir,float* tdif)
{
 double w=ws,g=gs,t=ts,m=mu,lm=sqrt(3.*(1.-w)*(1.-w*g)),d=1.-lm*lm*m*m;
 double alp=.75*w*m*((1.+g*(1.-w))/d),gam=.5*w*((3.*g*(1.-w)*m*m+1.)/d),ue=1.5*(1.-w*g)/lm;
 double ex=exp(-fmin(lm*t,25.)),ne=(ue+1.)*(ue+1.)/ex-(ue-1.)*(ue-1.)*ex,el=exp(-fmin(t/m,25.));
 double rf=(ue+1.)*(ue-1.)*(1./ex-ex)/ne,tf=ue*4./ne,apg=alp+gam,amg=alp-gam;
 *rdif=(float)rf;*tdif=(float)tf;
 *rdir=(float)(amg*(tf*el-1.)+apg*rf);*tdir=(float)(apg*tf+(amg*rf-(apg-1.))*el);
}
"""


def _resonant_layers(source):
    """Evaluate the near-zero-divisor layers of raddedmx in REAL(R8), all sky and clear sky."""
    start=source.rindex('__device__ int raddedmx_(')
    end=source.index('__device__ integer findvalue_(',start)
    body=source[start:end]
    for sky in ('','c'):
        clip=re.compile(r'\n[ \t]*d__1 = rdir'+sky+r'\[1 \+ \(i__ \+ k \* rdir'+sky+r'_dim2\) \* 1\];')
        found=list(clip.finditer(body))
        if len(found)!=1:raise ValueError('CAM delta-Eddington layer contract changed')
        out=','.join(f'&{name}{sky}[1 + (i__ + k * {name}{sky}_dim2) * 1]' for name in ('rdir','rdif','tdir','tdif'))
        call=(f'\n        if (fabsf(1.f - lm * lm * coszrs[i__] * coszrs[i__]) < {RESONANT_DIVISOR!r}f)'
              f' cam_resonant_layer(ws,gs,ts,coszrs[i__],{out});')
        body=body[:found[0].start()]+call+body[found[0].start():]
    return source[:start]+_LAYER_R8+body+source[end:]


def _native_cloud_bands(source):
    """Choose the cloud optics of a solar band with native WRF's comparisons.

    module_ra_cam.F declares wavmin and wavmax REAL(R8) and fills them from
    default-real literals (.700, .701, .702), then tests them against
    0.700_r8, 0.701_r8 and 0.702_r8.  A four-byte literal widened to eight
    bytes is not the eight-byte literal, so in a standard WRF build none of
    the three holds and bands 10 to 16 keep the optics of the band before
    them.  Compared in REAL32 all three hold: the fast image gave those bands
    the near-infrared optics, and cloud absorbed light that native WRF and
    the strict image let through.
    """
    start=source.rindex('__device__ int radcswmx_(')
    end=source.rindex('__device__ int raddedmx_(')
    body,count=re.subn(r'(state->cg_wav(?:min|max)__\[ns - 1\])(\s*(?:<=|==|>)\s*)(\.7|\.701|\.702|2\.38)f\b',
                       r'(double)\1\2\3',source[start:end])
    if count!=5:raise ValueError('CAM cloud optics band contract changed')
    return source[:start]+body+source[end:]


def _implicit_aerosol(source):
    # Native aer_trn assigns the entire seven-band tensor to one when
    # strat_volcanic is false. Supply that exact value at each read instead
    # of writing and reading seven quadratic arrays per column. Keep the
    # volcanic calculation and its tensor when that switch is enabled.
    marker='__device__ int aer_trn_(CamState* state, doublereal *aer_mpp__'
    cut=source.rindex(marker)
    prefix,count=re.subn(r'(?<!&)aer_trn_ttl__\[([^\]]+)\]',
                        r'(state->cg_strat_volcanic__?aer_trn_ttl__[\1]:1.f)',source[:cut])
    if count!=29:raise ValueError('CAM aerosol read contract changed')
    source=prefix+source[cut:]
    call='    aer_trn_(state, aer_mpp__, aer_trn_ttl__, pcols, pver, pverp);'
    if source.count(call)!=1:raise ValueError('CAM aerosol call contract changed')
    return source.replace(call,'    if (state->cg_strat_volcanic__) '+call.strip())


def _last_table_cell(source):
    """Weigh the water-vapour table by the cell that was taken, so the table's last entry can be reached.

    module_ra_cam.F ends each axis one part in 10 million before its last entry (max_lp_h2o = -0.0000001, max_tp_h2o =
    349.999999, max_rh_h2o = 1.19999999), so that a clamped value falls in the last cell with a weight next to one.  In
    REAL32 those ends round onto the entry itself: the cell stayed the last one and the weight, the value minus its floor,
    became zero, which is the entry before.  Layers near the ground at more than 1013 hPa, where the pressure axis ends,
    took the absorption of water vapour at 0.46 atmospheres: up to 0.05 of 0.3, and 0.5 W/m2 at the ground.

    WRF has the same fault on every axis but the pressure's.  Its ends are four-byte literals: 1.19999999 is 1.2 there, and a
    path at 120 % of saturation or more takes the entry for 100 %.  Warm moist air over a skin 25 to 45 K colder gets there
    in its lowest half layer, 0.9 W/m2 at the ground at most on built columns.  Strict and exact runs keep that.
    """
    source,count=re.subn(r'\bw(tp|te|rh|u|p|uc) = dvar - cam_floor__\(&dvar\);',r'w\1 = dvar - (i\1 - 1);',source)
    if count!=34:raise ValueError('CAM water vapour table contract changed')
    return source


def _cloud_edge_found(source):
    """Find the level a cloud's edge radiates from although its share of black-body light is one and a rounding.

    radclwmx looks for the level that gives the flux at a cloud's edge a share between 0 and 1.  Next to an opaque cloud the
    share is 1.  In REAL32 it came out up to 3e-7 above, the search went on to the wrong level, and one column of 300 sent
    0.1 to 0.3 W/m2 too much or too little to space.
    """
    asked='emx0 >= 0.f && emx0 <= 1.f'
    if source.count(asked)!=4:raise ValueError('CAM cloud edge contract changed')
    return source.replace(asked,'emx0 >= -1e-6f && emx0 <= 1.000001f')


def fast_source(source):
    source=re.sub(r'\bdouble\b','float',source)
    source=source.replace('(8/sizeof(T))','(4/sizeof(T))')
    # Gases are the sole binary64 driver operand; the external ABI stays fixed.
    source=re.sub(r'float\* gases(?=[,)])','double* gases',source)
    # Native uses this threshold only to distinguish zero cloud fraction.
    # Its positive REAL32 equivalent must not round to zero.
    source=re.sub(r'\b1e-80\b','0x1p-149f',source)
    tokens=re.compile(r'//[^\n]*|/\*[\s\S]*?\*/|"(?:\\.|[^"\\])*"|\b0[xX][0-9a-fA-F]+(?:\.[0-9a-fA-F]*)?[pP][+-]?\d+[fFlL]?|(?<![\w.])(?:\d+\.\d*|\.\d+|\d+[eE][+-]?\d+)(?:[eE][+-]?\d+)?[fFlL]?')
    def literal(m):
        t=m.group()
        if t.startswith(('/', '"', '0x', '0X')) or t[-1:] in 'fFlL':return t
        return t+'f'
    source=tokens.sub(literal,source)
    for a,b in [('exp','expf'),('log','logf'),('pow','powf'),('sqrt','sqrtf'),('log10','log10f'),('floor','floorf'),('trunc','truncf'),('frexp','frexpf'),('round','roundf'),('cos','cosf'),('sin','sinf')]:
        source=re.sub(r'\b'+a+r'\b',b,source)
    # Native routines fill private scratch before using its defined words.
    # Keep flux-accumulator clears; avoid blanket strided stores to every
    # private array on each nested call. Strict retains its original clears.
    source=source.replace('for(unsigned long long i=0;i<n;++i)out[i]=T{};','')
    source=_implicit_aerosol(source)
    # Absorption workers only read a small part of their parent's header.
    # A private header lets the compiler discard unused members instead of
    # writing the entire header to global scratch for every level worker.
    header='CamState* state=(CamState*)(workspace+thread*CAM_ABS_WORK_BYTES);\n*state=*(const CamState*)(parents+column*CAM_WORK_BYTES);'
    if source.count(header)!=1:raise ValueError('CAM absorption header contract changed')
    source=source.replace(header,'CamState private_state=*(const CamState*)(parents+column*CAM_WORK_BYTES);\nCamState* state=&private_state;')
    # Standalone oracle entry points need not inflate the fast runtime image.
    for name in ('cam_emissivity','cam_lw','cam_sw','cam_log10_probe','cam_log10_variants'):
        match=re.search(r'extern "C" __global__[^\n]*? void '+name+r'\(',source)
        if not match:continue
        start=match.start();at=source.index('{',match.end())+1;depth=1
        while depth:
            depth+=(source[at]=='{')-(source[at]=='}');at+=1
        source=source[:start]+source[at:]
    return _native_cloud_bands(_resonant_layers(_cloud_edge_found(_last_table_cell(source))))

