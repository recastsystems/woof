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
    return _native_cloud_bands(_resonant_layers(source))

