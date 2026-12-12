// Double-precision dealiased Fourier Galerkin flow. Arrays have shape (C,n,n,n/2+1).
// The forward transform is volume normalized, the inverse is unnormalized.
#define IDX (blockIdx.x*blockDim.x+threadIdx.x)
#ifdef TGV_PARITY
#define NXY(n) ((n)/2)
#else
#define NXY(n) (n)
#endif
typedef double2 Z;
__device__ inline Z sum(Z a,Z b){return make_double2(a.x+b.x,a.y+b.y);}
__device__ inline Z scale(double a,Z b){return make_double2(a*b.x,a*b.y);}
__device__ inline Z mi(Z a){return make_double2(-a.y,a.x);}
__device__ inline double dotr(Z a,Z b){return a.x*b.x+a.y*b.y;}
__device__ inline void index3(int n,int i,int &x,int &y,int &z){
  z=i%(n/2+1); i/=n/2+1; y=i%NXY(n); x=i/NXY(n);
#ifdef TGV_PARITY
  x=(2*x+z)%n; y=(2*y+z)%n;
#endif
  if(x>n/2) x-=n; if(y>n/2) y-=n;
}
extern "C" __global__ void prepare(int n,const Z *u,Z *fft){
  int i=IDX,m=NXY(n)*NXY(n)*(n/2+1);
  if(i>=m)return;
  int x,y,z; index3(n,i,x,y,z);
  Z a=u[i],b=u[m+i],c=u[2*m+i];
  fft[i]=a;fft[m+i]=b;fft[2*m+i]=c;
  fft[3*m+i]=mi(sum(scale(y,c),scale(-z,b)));
  fft[4*m+i]=mi(sum(scale(z,a),scale(-x,c)));
  fft[5*m+i]=mi(sum(scale(x,b),scale(-y,a)));
}
extern "C" __global__ void cross3(int m,const double *v,double *r){
  int i=IDX;if(i>=m)return;
  double a=v[i],b=v[m+i],c=v[2*m+i],d=v[3*m+i],e=v[4*m+i],f=v[5*m+i];
  r[i]=b*f-c*e;r[m+i]=c*d-a*f;r[2*m+i]=a*e-b*d;
}
// raw is the unnormalized Fourier transform of u x omega. mode 0 free, 1 fixed cos(n_f*y), 2 power-matched.
extern "C" __global__ void evolve(int n,int nf,int mode,double power,double spin,
     double nu,double dt,int stage,const Z *raw,const Z *u,Z *main,Z *target,Z *acc,double *integ,double *port){
  int i=IDX,m=NXY(n)*NXY(n)*(n/2+1);
  if(i>=m)return;
  int x,y,z; index3(n,i,x,y,z);int k2=x*x+y*y+z*z;
  const double weight=(stage==1||stage==2) ? dt/3. : dt/6.;
  const double advance=(stage==2) ? dt : dt/2.;
  if(3*abs(x)>=n || 3*abs(y)>=n || 3*z>=n || k2==0){
      if(stage==3) {main[i]=main[m+i]=main[2*m+i]=make_double2(0.,0.);}
      else {target[i]=target[m+i]=target[2*m+i]=make_double2(0.,0.);}
      return;
  }
  Z a=raw[i],b=raw[i+m],c=raw[i+2*m];
  Z phi=scale(-1./k2,sum(sum(scale(x,a),scale(y,b)),scale(z,c)));
  const double norm=1./(NXY(n)*NXY(n)*n);
  Z adv[3]={scale(norm,sum(a,scale(x,phi))),scale(norm,sum(b,scale(y,phi))),scale(norm,sum(c,scale(z,phi)))};
  bool p1=x==0&&abs(y)==nf&&z==0,p2=y==0&&abs(x)==nf&&z==0;
  double forces[3]={0.,0.,0.};
#ifndef TGV_PARITY
  if((p1 || p2)&&mode){
    double v1=2.*u[nf*(n/2+1)].x,v2=2.*u[2*m+nf*n*(n/2+1)].x;
    double r2=v1*v1+v2*v2;
    double f1=mode==1 ? 1. : 2.*power*v1/r2-spin*v2;
    double f2=mode==1 ? 0. : 2.*power*v2/r2+spin*v1;
    if(p1)forces[0]=f1/2.; if(p2)forces[2]=f2/2.;
    if(p1&&y>0){
      double work=(v1*f1+v2*f2)*.5;
      port[0]+=weight*work;port[1]=fmin(port[1],r2);port[2]=fmax(port[2],fabs(work-power));
      port[3]+=weight*(f1*f1+f2*f2)*.5;
    }
  }
#endif
  double tr=0.,d=0.;
  for(int j=0;j<3;j++){
    int t=i+m*j; Z now=u[t];
    tr+=dotr(now,adv[j]); d+=dotr(now,now);
    Z k=sum(adv[j],scale(-nu*k2,now)); k.x+=forces[j];
    Z total=scale(weight,k); if(stage) total=sum(total,acc[t]);
    if(stage==3) main[t]=sum(main[t],total);
    else { acc[t]=total; target[t]=sum(main[t],scale(advance,k)); }
  }
  integ[i]+=weight*tr;
  integ[m+i]+=weight*nu*k2*d;
}
