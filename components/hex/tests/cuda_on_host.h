// The CUDA names a column kernel uses, for a host compiler: the kernel's own text runs one column at a time.
// hostcol(i) selects column i (blockIdx.x with one thread per block).
#include <cmath>
#include <cstring>
#include <cstdint>
#include <cstddef>
#include <algorithm>
#define __global__
#define __device__
#define __host__
#define __constant__
#define __shared__
#define __forceinline__ inline
#define __noinline__ __attribute__((noinline))
struct hd3{int x=0,y=0,z=0;};
static hd3 blockIdx,threadIdx,blockDim{1,1,1},gridDim{1,1,1};
extern "C" void hostcol(int i){blockIdx.x=i;}
static inline double __longlong_as_double(long long v){double r;memcpy(&r,&v,8);return r;}
static inline long long __double_as_longlong(double v){long long r;memcpy(&r,&v,8);return r;}
static inline float __int_as_float(int v){float r;memcpy(&r,&v,4);return r;}
static inline int __float_as_int(float v){int r;memcpy(&r,&v,4);return r;}
static inline float __uint_as_float(unsigned v){float r;memcpy(&r,&v,4);return r;}
static inline unsigned __float_as_uint(float v){unsigned r;memcpy(&r,&v,4);return r;}
static inline float rcbrtf(float x){return 1.f/cbrtf(x);}
extern "C" inline float rsqrtf(float x) noexcept{return 1.f/sqrtf(x);}
extern "C" inline double rsqrt(double x) noexcept{return 1./sqrt(x);}
static inline double rcbrt(double x){return 1./cbrt(x);}
static inline float __fadd_rn(float a,float b){return a+b;}
static inline float __fsub_rn(float a,float b){return a-b;}
static inline float __fmul_rn(float a,float b){return a*b;}
static inline float __fdiv_rn(float a,float b){return a/b;}
static inline double __dadd_rn(double a,double b){return a+b;}
static inline double __dsub_rn(double a,double b){return a-b;}
static inline double __dmul_rn(double a,double b){return a*b;}
static inline double __ddiv_rn(double a,double b){return a/b;}
static inline float __fsqrt_rn(float a){return sqrtf(a);}
static inline double __dsqrt_rn(double a){return sqrt(a);}
static inline int __clz(unsigned x){return x?__builtin_clz(x):32;}
static inline int __clzll(unsigned long long x){return x?__builtin_clzll(x):64;}
using std::isnan; using std::isinf; using std::isfinite; using std::signbit;
static inline double __fma_rn(double a,double b,double c){return std::fma(a,b,c);}
static inline float __fmaf_rn(float a,float b,float c){return std::fmaf(a,b,c);}
static inline float __double2float_rn(double a){return (float)a;}
static inline unsigned long long __umul64hi(unsigned long long a,unsigned long long b){return (unsigned long long)(((unsigned __int128)a*b)>>64);}
static inline long long __double2ll_rn(double a){return llrint(a);}
template<class T> static inline T __ldg(const T* p){return *p;}
#define __log2f log2f
#define __sinf sinf
#define __cosf cosf
#define __expf expf
#define __logf logf
#define __powf powf
#define __atanf atanf
#define __exp2f exp2f
#define __log10f log10f
#define __tanf tanf
