// Periodic evaluation of Fourier fields with oversampled centered quintic splines.
// Coefficients are deconvolved on retained modes. The gradient differentiates this interpolant.
struct Weights {int p[6];double w[6],d[6];};
__device__ Weights kernelweights(double t,int n){
    t*=n/6.283185307179586476925286766559;
    int a=(int)floor(t);
    Weights z;
    for(int i=0;i<6;i++) {
        int p=a+i-2;
        z.p[i]=(p%n+n)%n;
        double x=t-p;
        double u=3-fabs(x);
        double v=fmax(0.,u-1.),w=fmax(0.,u-2.);
        double u4=u*u*u*u,v4=v*v*v*v,w4=w*w*w*w;
        z.w[i]=(u*u4-6*v*v4+15*w*w4)/120.;
        z.d[i]=(x>0.?-1.:1.)*(u4-6*v4+15*w4)/24.*n/6.2831853071795864769;
    }
    return z;
}
extern "C" __global__ void probe(int n,int m,int only,const double* field,const double* pos,
      double* u,double* acc,double* lap){
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=m)return;
    const int S=n*n*n;
    Weights a=kernelweights(pos[3*i],n),b=kernelweights(pos[3*i+1],n),c=kernelweights(pos[3*i+2],n);
    for(int l=0;l<3;l++){
        double v=0.,r=0.,z=0.,x1=0.,x2=0.,x3=0.;
        for(int p=0;p<6;p++) for(int q=0;q<6;q++){
            int xy=n*(n*a.p[p]+b.p[q]);double ab=a.w[p]*b.w[q];
            double d1=a.d[p]*b.w[q],d2=a.w[p]*b.d[q];
            for(int j=0;j<6;j++){
                int k=xy+c.p[j]+l*S;
                double w=ab*c.w[j],f=field[k];
                v+=w*f;
                if(!only){
                    x1+=c.w[j]*d1*f;x2+=c.w[j]*d2*f;x3+=ab*c.d[j]*f;
                    r+=w*field[k+3*S];z+=w*field[k+6*S];
                }
            }
        }
        u[3*i+l]=v;
        if(!only){
            acc[12*i+4*l]=r;acc[12*i+4*l+1]=x1;
            acc[12*i+4*l+2]=x2;acc[12*i+4*l+3]=x3;
            lap[3*i+l]=z;
        }
    }
}
