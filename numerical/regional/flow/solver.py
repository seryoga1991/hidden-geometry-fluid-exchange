"""Reference NumPy and accelerated double-precision periodic 3D Navier--Stokes solvers."""
from pathlib import Path
import os, numpy as np
from functools import lru_cache

HERE=Path(__file__).resolve().parent
AX=(-3,-2,-1)
def fft(a):
    return np.fft.rfftn(a,axes=AX,norm='forward')
def real(u):
    return np.fft.irfftn(u,s=(u.shape[-2],)*3,axes=AX,norm='forward')
def dot(a,b):
    return np.einsum('i...,i...->...',a,b)
def cross(u,v):
    return np.cross(u,v,axis=0)
def curl(k,u):
    return 1j*cross(k,u)
def resize(u,n):
    """Trigonometric truncation/padding. Even sizes; no retained Nyquist plane."""
    old=u.shape[-2]
    m=min(n,old)//2
    new=np.zeros(u.shape[:-3]+(n,n,n//2+1),complex)
    for a in (slice(0,m),slice(-m+1,None)):
        for b in (slice(0,m),slice(-m+1,None)): new[...,a,b,:m]=u[...,a,b,:m]
    return new
def density(u):
    return np.sum(u.real**2+u.imag**2,axis=0)

@lru_cache(maxsize=3)
def geometry(n):
    assert n%2==0 and n>=8
    f=np.fft.fftfreq(n,1/n)
    f=np.rint(f).astype(np.int32)
    k=np.stack(np.meshgrid(f,f,np.arange(n//2+1,dtype=np.int32),indexing='ij'))
    k2=dot(k,k)
    keep=(np.max(abs(k),axis=0)*3<n)&(k2>0)
    weights=np.full(n//2+1,2.);weights[[0,-1]]=1.
    return k,k2,keep,weights
def project(k,k2,keep,a):
    return (a-k*np.divide(dot(k,a),k2,out=np.zeros_like(a[0]),where=k2!=0))*keep
def restart(name,n):
    k,k2,keep,_=geometry(n)
    if name in ('27','94'):
        label='coarse' if name=='27' else 'seed94'
        f=HERE.parents[1]/f'fluid41_kolm_{label}.npz'
        with np.load(f) as a: u=a['final'].copy()
        u[0,0,(4,-4),0]+=1.25
        return resize(u,n)*keep
    g=np.arange(n)*2*np.pi/n
    x,y,z=g[:,None,None],g[None,:,None],g[None,None,:]
    u=np.zeros((3,n,n,n))
    if name in ('tgv','tgv_shift'):
        u[0]=np.sin(x)*np.cos(y)*np.cos(z)
        u[1]=-np.cos(x)*np.sin(y)*np.cos(z)
        if name=='tgv_shift':
            u[2]=.02*np.cos(2*x)*np.sin(y)
    elif name=='ports':
        # Chapter 48 translated by (+pi/2,+pi/2,0), to express both sine ports as cosines.
        u[0]=np.cos(y);u[1]=.8*np.sin(z);u[2]=.4*np.cos(x)+.6*np.cos(y)*np.sin(x)
    elif name=='shear':
        u[0]=np.cos(4*y)
    elif name.startswith('iso'):
        # Restarts with the same low-mode spectrum in expectation for every N.
        rng=np.random.default_rng(int(name[3:])); q=24
        l,l2,m,w=geometry(q)
        uk=project(l,l2,m,fft(rng.normal(size=(3,q,q,q))))
        uk*=np.sqrt(l2)*np.exp(-l2/8)*(l2<=36)
        return resize(uk/np.sqrt((density(uk)*w).sum()),n)*keep
    else: raise ValueError(name)
    return fft(u)*keep

def rhs(u,nu,mode,nf,power,spin):
    """Independent projected dynamics with NumPy. Nonlinear transfer is positive into a mode."""
    k,k2,keep,_=geometry(u.shape[-2])
    adv=project(k,k2,keep,fft(cross(real(u),real(curl(k,u)))))
    a,b=2*u[0,0,nf,0].real,2*u[2,nf,0,0].real;r2=a*a+b*b
    force=np.zeros_like(u)
    if mode==2:
        if r2<1.e-10: raise FloatingPointError('singular power port')
        f1,f2=2*power*a/r2-spin*b,2*power*b/r2+spin*a
    else: f1,f2=float(mode),0.
    force[0,0,(nf,-nf),0]=f1/2
    force[2,(nf,-nf),0,0]=f2/2
    work=(a*f1+b*f2)/2
    port=np.array([work,r2,abs(work-power),(f1*f1+f2*f2)/2]) if mode else np.array([0.,1e60,0.,0.])
    return adv-nu*k2*u+force,adv,force,port

class CPU:
    def __init__(self,u,nu,mode=2,nf=4,power=.24):
        self.nu,self.mode,self.nf,self.power=nu,mode,nf,power
        self.u=u.copy()
        self.it=np.zeros((2,)+u.shape[1:]);self.port=np.array([0.,1.e60,0.,0.])
    def advance(self,dt,spins,observe=None):
        k,k2,_,_=geometry(self.u.shape[-2]); u=self.u
        total=np.zeros_like(u)
        for stage,fac in enumerate([1,2,2,1]):
            spin=spins[(0,1,1,2)[stage]]
            v,adv,f,port=rhs(u,self.nu,self.mode,self.nf,self.power,spin)
            if observe is not None:observe(stage,u,adv+f)
            w=dt*fac/6
            self.it[0]+=w*dot(u.conj(),adv).real
            self.it[1]+=w*self.nu*k2*density(u)
            self.port[[0,3]]+=w*port[[0,3]]
            self.port[1]=min(self.port[1],port[1])
            self.port[2]=max(self.port[2],port[2])
            total+=w*v
            if stage<3: u=self.u+dt*(.5 if stage<2 else 1.)*v
        self.u+=total
    def state(self): return self.u.copy()
    def totals(self,reset=True):
        a,b=self.it.copy(),self.port.copy()
        if reset:self.it.fill(0);self.port[:]=[0.,1.e60,0.,0.]
        return a,b

_dll=None
def gpu_backend():
    global _dll
    if os.name=='nt' and 'CUDA_PATH' in os.environ and not _dll:
        _dll=os.add_dll_directory(str(Path(os.environ['CUDA_PATH'])/'bin'))
    import cupy as cp
    return cp

class GPU:
    """Raw kernels only fuse local arithmetic. cuFFT handles all transforms."""
    def __init__(self,u,nu,mode=2,nf=4,power=.24):
        cp=self.cp=gpu_backend()
        module=cp.RawModule(code=(HERE/'solver.cu').read_text(encoding='ascii'))
        self.prepare,self.cross3,self.evolve=(module.get_function(s) for s in ('prepare','cross3','evolve'))
        self.u=cp.asarray(u,order='C')
        self.temps=[cp.empty_like(self.u) for i in range(2)]
        self.acc=cp.empty_like(self.u)
        self.it=cp.zeros((2,)+u.shape[1:],dtype=cp.float64)
        self.init_port=cp.array([0.,1.e60,0.,0.]);self.port=self.init_port.copy()
        self.n=n=u.shape[1];m=u[0].size
        assert n%2==0 and 3*nf<n
        self.nu,self.mode,self.nf,self.power=nu,mode,nf,power
        self.product=cp.empty((3,n,n,n),dtype=cp.float64)
        self.pre=cp.empty((6,)+u.shape[1:],dtype=cp.complex128)
        self.grid=((m+255)//256,);self.block=(256,);self.grid3=((n**3+255)//256,)
    def advance(self,dt,spins,observe=None):
        n=self.n;cp=self.cp
        u=self.u
        for stage in range(4):
            self.prepare(self.grid,self.block,(np.int32(n),u,self.pre))
            v=cp.fft.irfftn(self.pre,s=(n,n,n),axes=AX,norm='forward')
            self.cross3(self.grid3,self.block,(np.int32(n**3),v,self.product))
            raw=cp.fft.rfftn(self.product,axes=AX)
            if observe is not None:observe(stage,u,raw)
            target=self.temps[stage%2]
            spin=spins[(0,1,1,2)[stage]]
            self.evolve(self.grid,self.block,(np.int32(n),np.int32(self.nf),np.int32(self.mode),
                np.float64(self.power),np.float64(spin),np.float64(self.nu),np.float64(dt),np.int32(stage),
                raw,u,self.u,target,self.acc,self.it,self.port))
            u=target
    def state(self):return self.u.get()
    def totals(self,reset=True):
        a,b=self.it.get(),self.port.get()
        if reset:self.it.fill(0.);self.port[:]=self.init_port
        return a,b

def verify(accel=True):
    import time
    from math import exp
    reports=[]
    for case,n,nf,mode,dt,nu,spin in [('tgv',24,4,0,.01,.025,0),('ports',24,1,2,.005,.025,.65),
                                     ('27',48,4,1,.005,.025,0),('94',48,4,2,.005,.0125,-.88),
                                     ('iso5',32,4,0,.00625,.02,0)]:
        u=restart(case,n);p=.1 if nf==1 else .24
        r=CPU(u,nu,mode,nf,p)
        g=GPU(u,nu,mode,nf,p) if accel else CPU(u,nu,mode,nf,p)
        for j in range(5):
            for sim in (r,g):sim.advance(dt,[spin,spin+.001*j,spin+.002*j])
        diff=np.max(abs(g.state()-r.state()))
        assert diff<1e-12
        for a,b in zip(g.totals(),r.totals()):
            np.testing.assert_allclose(a,b,rtol=1e-12,atol=1e-13)
        reports.append([case,n,float(diff)])
    print('reference comparisons',reports,flush=True)
    for sign,integral in [(1,.0176964),(-1,.0138056)]:
        u=restart('ports',24);solver=(GPU if accel else CPU)(u,.025,2,1,.1)
        for i in range(40): solver.advance(.005,[sign*.65]*3)
        k,k2,m,w=geometry(24);a,b=solver.totals()
        res=-(w*a[0]*(k2<=1)).sum()
        assert abs(b[0]-.02)<1e-12 and b[2]<1e-14 and abs(res-integral)<1e-7
        print('chapter 48 signed integral',sign,res,flush=True)
    for n in ((48,64,96,128) if accel else (24,)):
        u=restart('shear',n)
        s=(GPU if accel else CPU)(u,.025,0)
        s.advance(.005,[0.]*3);s.state()
        t=time.perf_counter();count=10
        for j in range(count):s.advance(.005,[0.]*3)
        target=u*exp(-16*.025*.005*(count+1))
        err=np.max(abs(s.state()-target))
        assert err<1.e-12
        print('exact shear',n,err,'sec/step',(time.perf_counter()-t)/count,flush=True)
        del s
        if accel: gpu_backend().get_default_memory_pool().free_all_blocks()
if __name__=='__main__':
    import sys
    verify('--cpu' not in sys.argv)
