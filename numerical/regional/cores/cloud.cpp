// Smooth interpolation to translating regional centers and its exact mass-weighted adjoint.
// u and back are three component-major cubic grids. x/v/a are arrays of 3-vectors.
#include <cmath>
#include <algorithm>
#ifdef _WIN32
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C"
#endif
struct Stencil { int index[4]; double w[4]; };
inline Stencil bs(double x, int n) {
    const double r=x*(n/6.283185307179586476925286766559);
    const int j=(int)std::floor(r);
    const double d=r-j, c=1.-d;
    const int m=(j%n+n)%n;
    return {{(m+n-1)%n,m,(m+1)%n,(m+2)%n},
        {c*c*c/6.,(4.-6.*d*d+3.*d*d*d)/6.,(4.-6.*c*c+3.*c*c*c)/6.,d*d*d/6.}};
}
EXPORT void exchange(int n, int M, const double* u, const double* x, const double* v,
    const double* mass, const double* rate, double* back, double* acc, double* seen,
    double* out) {
    const int n3=n*n*n;
    std::fill(back,back+3*n3,0.);
    double heat=0.,fluid=0.,cloud=0.,work=0.;
    for(int p=0;p<M;++p) {
        const Stencil a=bs(x[3*p],n), b=bs(x[3*p+1],n), c=bs(x[3*p+2],n);
        double value[3]={};int loc[64];double weight[64];
        int q=0;
        for(int i=0;i<4;i++) for(int j=0;j<4;j++) {
            const int z=n*(a.index[i]*n+b.index[j]);
            const double xy=a.w[i]*b.w[j];
            for(int k=0;k<4;k++) {
                const int idx=z+c.index[k];
                const double w=xy*c.w[k];
                for(int d=0;d<3;d++)value[d]+=w*u[idx+d*n3];
                loc[q]=idx;weight[q++]=w;
            }
        }
        double g[3];
        for(int d=0;d<3;d++) {
            const double vp=v[3*p+d];
            const double gap=value[d]-vp;
            const double force=mass[p]*rate[p]*gap;
            seen[3*p+d]=value[d];
            acc[3*p+d]=rate[p]*gap;
            g[d]=-force*n3; // normalized fluid volume
            heat+=force*gap;fluid-=force*value[d];cloud+=force*vp;
            work+=mass[p]*rate[p]*value[d]*value[d];
        }
        if(rate[p]!=0.) for(int q0=0;q0<64;q0++) {
            for(int d=0;d<3;d++) back[loc[q0]+d*n3]+=weight[q0]*g[d];
        }
    }
    out[0]=heat;out[1]=fluid;out[2]=cloud;out[3]=work;
}
