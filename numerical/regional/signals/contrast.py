"""Passive two-port heat at matching accessible mass. Spectral, temporal, path tests."""
from pathlib import Path
import numpy as np
from scipy import linalg,integrate,special,optimize,fft
from functools import lru_cache
import sys,csv,json
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'cores'))
from loop_linear import cover
DATA=HERE/'data'
DATA.mkdir(exist_ok=True)
def write(name,data):
    with (DATA/(name+'.csv')).open('w',newline='') as f:
        out=csv.DictWriter(f,fieldnames=data[0]);out.writeheader();out.writerows(data)
def record(name,d):
    (DATA/(name+'.json')).write_text(json.dumps(d,indent=2,default=lambda a:a.item() if np.ndim(a)==0 else a.tolist()))
def matrix(q=1,N=8,p=.75,M=.25,c=.5,D=1.):
    m=M/N
    signs=[1]*N;signs[-1]=3-2*q
    H=D*N*N*cover(signs)
    H[0,0]+=c*p/m
    H[N,N]+=c*(1-p)/m
    return H,m
@lru_cache(maxsize=144)
def modes(q=1,N=8,p=.75,M=.25,c=.5,D=1.):
    H,m=matrix(q,N,p,M,c,D)
    r,V=linalg.eigh(H);w=m*V.sum(axis=0)**2
    assert min(r)>0 and 0<p<1
    assert abs(sum(w)-2*M)<1e-10 and abs(r@w-c)<1e-9
    return r,w
def survival(t,q=1,**kwargs):
    r,w=modes(q,**kwargs)
    return np.exp(-np.asarray(t)[...,None]*r)@w
def admittance(s,q=1,**kw):
    r,w=modes(q,**kw);z=np.asarray(s)[...,None]
    return (r*z/(z+r))@w
def B(t,**kw):return survival(t,1,**kw)-survival(t,2,**kw)
def Z(**kw):return sum(sign*(w@np.log(r)) for sign,(r,w) in ((-1,modes(1,**kw)),(1,modes(2,**kw))))
def theta(t,**kw):
    """Integral of B(a) from 0 to t on dlog a, normalized to 1."""
    t=np.asarray(t)
    h=sum(sign*(special.exp1(t[...,None]*r)@w) for sign,(r,w) in ((1,modes(1,**kw)),(-1,modes(2,**kw))))
    return 1-h/Z(**kw)
def predicted(s,p=.75,N=8,D=1.,M=.25,c=.5):
    """Independent two-by-two identity for the admittance contrast."""
    s=np.asarray(s,dtype=np.complex128)
    R=D*N*N
    d=2*N*np.arcsinh(np.sqrt(s/R)/2);x=N/(M*np.sqrt(s*(s+4*R)))
    a=x/np.tanh(.5*d);delta=x/np.sinh(d);b=x/np.tanh(d)
    l=1./(c*p);r=1./(c*(1-p))
    # Avoid cancellation of the two diverging zero modes at low frequency.
    return (delta/(a+l))*((l-r)/(a+r))*((l-r)/(x*x+b*(l+r)+l*r))
def fgn(H,q=1,**kw):
    r,w=modes(q,**kw)
    return .5*special.gamma(2*H+1)*(w@r**(1-2*H))
def fgncontrast(H,**kw):
    def f(t):
        s=np.exp(t)
        return np.exp(-2.*H*t)*predicted(s,**kw).real
    I=integrate.quad(f,-190.,28.,epsabs=2.e-12,epsrel=1e-10)[0]
    return special.gamma(2*H+1)*np.sin(2*np.pi*H)*I/(2*np.pi)
def autocorr(delta):
    """Mean over trajectories, sum over time and vector coordinates. No centering."""
    assert delta.ndim==3
    n=delta.shape[1];m=fft.next_fast_len(2*n,real=True)
    spec=fft.rfft(delta,n=m,axis=1,workers=2)
    return fft.irfft(np.sum(abs(spec)**2,axis=(0,2))/len(delta),n=m)[:n]
def correlations(delta):
    """One row per trajectory."""
    n=delta.shape[1];m=fft.next_fast_len(2*n,real=True)
    spec=fft.rfft(delta,n=m,axis=1,workers=2)
    return fft.irfft(np.sum(abs(spec)**2,axis=2),n=m,axis=1,workers=2)[:,:n]
def psi(x):
    v=np.asarray(x)
    return np.where(abs(v)<.001,.5-v/6+v**2/24-v**3/120+v**4/720,(v+np.expm1(-v))/v**2)
def costmatrix(n,adt,q,linear=False,**kw):
    """Rows are the rates a*dt. Columns multiply sum_t increment(t)*increment(t+lag)."""
    r,w=modes(q,**kw)
    x=np.asarray(adt).reshape(-1,1)*r
    if not linear:
        k=np.exp(-np.asarray(adt).reshape(-1,1,1)*np.arange(n)[None,:,None]*r)@w;k[:,0]*=.5
    else:
        f=(-np.expm1(-x)/x)**2
        k=np.empty((len(x),n));k[:,0]=psi(x)@w
        k[:,1:]=np.sum(np.exp(-x[:,None,:]*np.arange(n-1)[None,:,None])*(w*f)[:,None,:],axis=2)
    return k
def direct(delta,adt,q=1,linear=False,**kw):
    """Drive the original nodes on each interval. Integrate every edge and contact
    loss by a block matrix exponential including exact constant slope if requested.
    The terminal slip is allowed to relax completely.
    """
    H,m=matrix(q,**kw)
    b=len(H);z=np.zeros((b+1,b+1))
    z[:b,:b]=-H*adt
    if linear:z[:b,-1]=1.
    P=linalg.expm(z)
    # Loss integral by direct positive quadrature on the interval.
    x,w=np.polynomial.legendre.leggauss(48)
    Q=np.zeros_like(z)
    for t,wt in zip(.5*(1+x),.5*w):
        p=linalg.expm(t*z)[:b]
        Q+=wt*m*adt*p.T@H@p
    slip=np.zeros((b,delta.shape[-1]))
    cost=0.
    for d in delta:
        if not linear:slip+=d
        state=np.vstack([slip,d])
        cost+=np.sum(state*(Q@state))
        slip=(P@state)[:b]
    return cost+.5*m*np.sum(slip**2)
def numeric():
    out=[]
    s=np.geomspace(1e-4,10000,240)
    for N in [3,4,8,16,32,64]:
        for p in [.2,.5,.75,.9]:
            kw=dict(N=N,p=p)
            Bv=B(s,**kw)
            ad=admittance(s,2,**kw)-admittance(s,1,**kw)
            d=np.max(abs(ad-predicted(s,**kw)))
            assert min(Bv)>-1e-9 and min(ad)>-1e-10 and d<1.e-10
            Zq=integrate.quad(lambda u:float(B(np.exp(u),**kw)),-25.,10.,epsabs=1e-11)[0]
            assert abs(Zq-Z(**kw))<2.e-9
            out.append(dict(N=N,p=p,minimum=min(Bv),maximum=max(Bv),peak=s[np.argmax(Bv)],
                        Z=Z(**kw),integral=Zq,admittance_error=d))
    write('operators',out)
    rows=[]
    for H in [.1,.2,1./3,.4,.45,.49,.5,.51,.55,.6,2./3,.75,.8,.9]:
        v=fgn(H,2)-fgn(H,1);y=fgncontrast(H)
        rows.append(dict(H=H,exponent=2*H,even=fgn(H,1),odd=fgn(H,2),difference=v,integral=y,ratio=v/fgn(H,1)))
        assert abs(v-y)<1.e-10
        print('H',round(H,4),'odd-even',round(v,8),round(y,8),'relative %',round(v/fgn(H,1)*100,2),flush=True)
    write('roughness',rows)
    # Independent quadrature on a trajectory with a nonzero endpoint drift.
    rng=np.random.default_rng(726438)
    delta=rng.normal(size=(27,3));C=autocorr(delta[None])
    result=[]
    for linear in (False,True):
        for adt in (.003,.1,.4):
            for q in (1,2):
                v=float((costmatrix(len(C),[adt],q,linear)@C)[0])
                y=direct(delta,adt,q,linear)
                assert abs(v-y)<1.e-9
                result.append(dict(linear=int(linear),step=adt,q=q,direct=y,spectral=v,difference=y-v))
    write('direct_test',result)
    rate=np.linspace(-23,23,2001);corr={}
    for linear in [0,1]:
        k=costmatrix(len(C),np.exp(rate),2,linear)-costmatrix(len(C),np.exp(rate),1,linear)
        ref=Z()/2*((1-linear)*C[0]-np.sum(np.sum(delta,axis=0)**2))
        val=integrate.simpson(k@C,x=rate)
        assert abs(val-ref)<2e-8
        corr['linear' if linear else 'step']=dict(measured=val,expected=ref,err=val-ref)
    corr['Z']=Z();corr['max_B']=float(-optimize.minimize_scalar(lambda t:-B(t),bounds=(0,20),method='bounded').fun)
    record('exact_checks',corr);print(corr,flush=True)
if __name__=='__main__':numeric()
