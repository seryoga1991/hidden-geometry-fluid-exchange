"""Cubic B-spline interpolation, adjoint deposition and continuous-flow controls."""
from pathlib import Path
import numpy as np
from functools import lru_cache
import sys,ctypes as C,os,subprocess,hashlib,shutil
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'flow'))
from solver import geometry,fft,real,resize
@lru_cache(maxsize=1)
def native():
    cache=HERE/'build';cache.mkdir(exist_ok=True)
    source=HERE/'cloud.cpp'
    name='cloud_'+hashlib.sha256(source.read_bytes()).hexdigest()[:10]
    binary=cache/(name+('.dll' if os.name=='nt' else '.so'))
    if not binary.exists():
        if os.name=='nt':
            args=['cl','/nologo','/std:c++17','/EHsc','/LD','/O2',str(source),'/Fe'+binary.name]
            if shutil.which('cl'):subprocess.run(args,cwd=cache,check=True)
            else:
                vs=Path(os.environ['ProgramFiles(x86)'])/'Microsoft Visual Studio'
                init=list(vs.glob('*/BuildTools/VC/Auxiliary/Build/vcvars64.bat'))
                if not init:raise RuntimeError('Run in an MSVC x64 developer prompt.')
                bat=cache/'compile.cmd'
                bat.write_text('@echo off\ncall "'+str(init[-1])+'"\nif errorlevel 1 exit /b 1\n'+
                               subprocess.list2cmdline(args)+'\n',encoding='utf8')
                subprocess.run(['cmd','/d','/c',bat.name],cwd=cache,check=True)
        else:
            subprocess.run(['c++','-std=c++17','-O3','-fPIC','-shared',str(source),'-o',str(binary)],check=True)
    lib=C.CDLL(str(binary))
    f=lib.exchange
    f.argtypes=[C.c_int,C.c_int]+[C.c_void_p]*9;f.restype=None
    return f
def coupling(u,x,v,mass,rate):
    n=u.shape[-1];m=len(x)
    assert u.shape==(3,n,n,n) and x.shape==v.shape==(m,3) and mass.shape==rate.shape==(m,)
    arrays=[np.require(t,dtype=np.float64,requirements=['C','A']) for t in (u,x,v,mass,rate)]
    back=np.empty_like(arrays[0]);a=np.empty_like(arrays[1]);seen=np.empty_like(a);s=np.empty(4)
    native()(n,m,*[z.ctypes.data for z in arrays+[back,a,seen,s]])
    return back,a,seen,s
def sites(num,loading,law,mod=.0,shift=.5):
    q=(np.arange(num)+shift)*(2*np.pi/num)
    x=np.stack(np.meshgrid(q,q,q,indexing='ij'),axis=-1).reshape(-1,3)
    # Product cosine integrated over each volume. Even coarse masses have exact dyadic marginals.
    m=loading*(1.+mod*np.sinc(1./num)**3*np.prod(np.cos(x),axis=-1))/num**3
    assert np.min(m)>0 and abs(m.sum()-loading)<1e-12
    rates={'transparent':(0.,),'uniform':(1.,),'slower':(.5,),'faster':(2.,),'half':(0.,2.),
           'split':(.5,1.5),'broad':(.125,1.875),'partial':(0.,1.)}[law]
    r=np.repeat(rates,len(x))
    return np.tile(x,(len(rates),1)),np.tile(m/len(rates),len(rates)),r
def filter_multiplier(n,sigma):
    k,k2,keep,w=geometry(n)
    return np.exp(-sigma*sigma*k2/2)/np.prod(np.sinc(k/n)**4,axis=0)
def verify():
    rng=np.random.default_rng(108)
    for n in (12,24,48):
        x=rng.random((193,3))*31.-12;v=rng.normal(size=x.shape);m=rng.random(len(x))/len(x);r=rng.random(len(x))
        u=rng.normal(size=(3,n,n,n))
        back,a,b,stat=coupling(u,x,v,m,r)
        assert np.max(abs(back.mean(axis=(1,2,3))+(m[:,None]*a).sum(axis=0)))<1e-13
        assert abs(stat[:3].sum())<1.e-13 and abs((u*back).sum()/n**3-stat[1])<1e-13
        assert np.max(abs(coupling(1+0*u,x,v,m,r)[2]-1.))<1e-13
        q=np.arange(n)*2*np.pi/n;w=np.zeros_like(u);w[0]=np.cos(2*q[None,:,None])
        filtered=real(fft(w)*filter_multiplier(n,.22))
        err=np.max(abs(coupling(filtered,x,v,m,r)[2][:,0]-np.exp(-2*.22**2)*np.cos(2*x[:,1])))
        assert err<.004*(12./n)**4
        print('adjoint mass and energy passed, n',n,'single mode max discrepancy',err,flush=True)
if __name__=='__main__':verify()
