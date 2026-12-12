"""Two sides of an internal diffusing strip, coupled to one velocity port.
An exact Eulerian shear subspace makes a comparison to the full nonlinear code possible.
"""
import numpy as np
from scipy.linalg import eigh
from scipy.special import ive
import mpmath as mp
from math import factorial
from pathlib import Path
import csv,sys,time,json
OUT=Path(__file__).resolve().parent/'loop_data';OUT.mkdir(exist_ok=True)
def write(name,data):
    with (OUT/(name+'.csv')).open('w',newline='') as f:
        out=csv.DictWriter(f,fieldnames=data[0]);out.writeheader();out.writerows(data)
def record(name,d):
    (OUT/(name+'.json')).write_text(json.dumps(d,indent=2))
def cyclic(n):
    a=np.eye(n)
    return 2*a-np.roll(a,1,axis=0)-np.roll(a,-1,axis=0)
def cover(signs):
    """Graph from actual local swaps, not a prescribed circumference."""
    n=len(signs);L=np.zeros((2*n,2*n))
    for j in range(n):
        for b in (0,1):
            u=b*n+j;v=(b^(int(signs[j])<0))*n+((j+1)%n)
            L[u,u]+=1.;L[v,v]+=1.;L[u,v]-=1.;L[v,u]-=1.
    return L

def shear_matrix(n,q,M=.25,c=.5,D=1.,nu=.0125,j=1.,signs=None):
    """Mass-normalized velocity vector: U, sqrt(M/n) times each internal velocity."""
    L=cyclic(n*q) if signs is None else cover(signs)
    m=M/n
    A=np.zeros((1+len(L),)*2)
    A[0,0]=nu
    A[1:,1:]=D*n**2*L
    b=np.zeros(len(A));b[0]=j;b[1]=-m**(-.5)
    A+=c*np.outer(b,b)
    return A
def shear(n,q,T,M=.25,c=.5,D=1.,nu=.0125,j=1.,signs=None,follow=False):
    a=shear_matrix(n,q,M,c,D,nu,j,signs)
    lam,U=eigh(a)
    A=U[0]*U[0]
    if follow:A=U[0]*(U[0]+j*np.sqrt(M/n)*np.sum(U[1:],axis=0))
    return np.exp(-np.outer(T,lam))@A
def kernel(t,N=0):
    """Difference of return kernels in units with M=D=1. Positive evaluation."""
    if N>0:
        ell=np.arange(1,int(18*np.sqrt(t))+8,2)
        return 2*N*np.sum(ive(ell*N,2*N*N*t))
    if t<.24:
        ell=np.arange(1,11,2)
        return np.sum(np.exp(-ell*ell/(4*t)))/np.sqrt(np.pi*t)
    j=np.arange(1,32)
    return .5+np.sum((-1.)**j*np.exp(-np.pi**2*t*j*j))
def transform(s,N=0,D=1,M=.25):
    if N==0:
        x=mp.sqrt(s/D);b=1/(2*M*mp.sqrt(D*s))
    else:
        a=D*N*N
        x=2*N*mp.asinh(mp.sqrt(s/a)/2);b=N/(M*mp.sqrt(s*(s+4*a)))
    return b*mp.coth(.5*x),b*mp.coth(x),b*mp.csch(x)
def delta(s,N=0,D=1,M=.25,c=.5,nu=.0125,j=1.):
    a,b,d=transform(s,N,D,M)
    return c*c*j*j*d/(((s+nu)*(1+c*a)+c*j*j)*((s+nu)*(1+c*b)+c*j*j))
def difference(t,N=0,precision=36,method='talbot',**kwargs):
    with mp.workdps(precision):
        return float(mp.invertlaplace(lambda s:delta(s,N=N,**kwargs),t,method=method))
def discrete():
    T=np.array([.025,.05,.1,.25,.5,1.,2.,4.,8.,12.])
    ref=np.array([difference(t) for t in T])
    out=[]
    for n in [4,8,16,32,64,128,256]:
        a=shear(n,1,T);b=shear(n,2,T)
        for t,x,y,e in zip(T,a,b,ref):
            w=difference(t,n) if t in [.1,1.] else None
            if w is not None:assert abs((x-y)-w)<3.e-10
            out.append(dict(n=n,t=t,even=x,odd=y,delta=x-y,continuum=e,error=x-y-e,
                         resolvent=w,return_diff=kernel(t,n),return_limit=kernel(t)))
        print('loop',n,'diff',*(a-b)[[2,5,7]],'error',max(abs(a-b-ref)),flush=True)
    write('linear',out)
    rng=np.random.default_rng(81519)
    tests=[]
    for n in [3,4,8,16]:
        for q in (1,2):
            ref=shear(n,q,T)
            errors=[];deriv=[]
            for _ in range(13):
                sign=rng.choice([-1,1],size=n)
                sign[0]*=np.prod(sign)*(3-2*q)
                errors.append(max(abs(shear(n,q,T,signs=sign)-ref)))
                L=cover(sign)
                assert np.sum(np.linalg.eigvalsh(L)<1.e-10)==3-q
                # (adjacency^n) at the root counts the first two inequivalent returns.
                H=2*np.eye(2*n,dtype=np.int64)-L.astype(np.int64)
                deriv.append([int(np.linalg.matrix_power(H,i)[0,0]) for i in range(n+1)])
            assert max(errors)<1.e-10
            if q==1:previous=deriv[0]
            else:assert np.array_equal(np.subtract(previous,deriv[0]),[0]*n+[2])
            tests.append(dict(n=n,components=3-q,samples=len(errors),error=max(errors),first_returns=deriv[0][-1]))
    write('gauge',tests)
def asymptotic():
    D=1.;M=.25;A=1/(4*D);c=.5;j=1.
    data=[]
    for n in [3,4,6,8,12]:
        for t in [.004,.002,.001,.0005,.00025,.000125,.0000625,.00003125,.000015625]:
            pred=2*n*c*c*j*j/M*(D*n*n)**n*t**(n+2)/factorial(n+2)
            v=difference(t,n,precision=54)
            data.append(dict(n=n,t=t,expected=pred,actual=v,ratio=v/pred))
        print('power',n,data[-1]['ratio'],flush=True)
    write('finite_power',data)
    data=[]
    for x in [4,8,12,16,24,32,48,64,80,100,128,160,192]:
        t=A/x
        pred=j*j*c*c/(M*np.sqrt(np.pi*D)*A*A)*t**3.5*np.exp(-x)
        v=difference(t,0,precision=60+x//2)
        assert v>0
        test=difference(t,0,precision=64+x//2,method='dehoog') if x in (4,32,100) else None
        if test is not None:assert abs(test/v-1)<1e-10
        data.append(dict(t=t,x=x,expected=pred,actual=v,ratio=v/pred,log_rate=-t*np.log(v),
            corrected=-t*np.log(v/(pred*np.exp(x))),crosscheck=test))
        print('flat',x,v,v/pred,data[-1]['corrected'],flush=True)
    write('flat',data)
def series(beta=.5,b=4,n=12):
    val=[]
    with mp.workdps(45):
        for m in range(n+1):
            s=beta+2j*mp.pi*m/mp.log(b)
            c=(1-b**(-beta))/mp.log(b)*2*mp.power(4,s)/mp.sqrt(mp.pi)*mp.gamma(s+.5)*(1-mp.power(2,-2*s-1))*mp.zeta(2*s+1)
            val.append((complex(s),complex(c)))
    return val
def family(t,beta=.5,b=4,count=140):
    return sum((1-b**(-beta))*b**(-beta*j)*kernel(b**j*t) for j in range(count))
def periodic(t,h=-2,beta=.5,b=4,coeffs=None):
    p=series(beta,b) if coeffs is None else coeffs
    z=0.
    for i,(s,c) in enumerate(p):
        for k in range(1,h+3):c/=s+k
        z+=c*np.exp(1j*s.imag*np.log(t))*(2 if i else 1)
    return z.real
def hierarchy(s,levels=60,beta=.5,b=4,c=.5,M=.25,nu=.0125,j=1.,cut=0):
    # Return the transform of the observable difference directly.
    # Large D_j/s entries can safely be replaced by the two rigid masses.
    y0=y1=d=0
    for i in range(levels):
        v=b**i
        if v>abs(s)*1.e24 and not cut:
            u0=1/(M*s);u1=.5*u0
            w=b**(-beta*i)-b**(-beta*levels)
            d+=w*c*c*u1/((1+c*u0)*(1+c*u1))
            y0+=w*c/(1+c*u0);y1+=w*c/(1+c*u1)
            break
        lo,hi,diff=transform(s,cut,v,M)
        w=(1-b**(-beta))*b**(-beta*i)
        d+=w*c*c*diff/((1+c*lo)*(1+c*hi))
        y0+=w*c/(1+c*lo);y1+=w*c/(1+c*hi)
    return j*j*d/((s+nu+j*j*y0)*(s+nu+j*j*y1))
def family_test():
    coeff=series()
    data=[]
    for theta in np.arange(64)/64:
        t=4.**(theta-18)
        S=family(t);P=periodic(t,coeffs=coeff)
        assert abs(S/t**.5-P)<1e-11
        data.append(dict(theta=theta,t=t,scaled=S/t**.5,pred=P,alpha=periodic(t,h=0,coeffs=coeff),
                         beta=periodic(t,h=1,coeffs=coeff)))
    write('harmonics',data)
    print('harmonics',coeff[:2],*[max(x[k] for x in data)-min(x[k] for x in data) for k in ('scaled','alpha','beta')],flush=True)
    raw=[]
    for J in [2,4,6,8,10,12,14,16,18,24,30]:
        t=4.**(-J)
        raw.append(dict(t=t,k=J,**{'levels'+str(L):family(t,count=L)/t**.5 for L in (4,8,12,16,20,24,32,48,100)}))
    write('truncation',raw)
def family_exact():
    coeff=series()
    rows=[]
    for power in [2,4,6,8,10,12,16]:
        for theta in ([0.,.125,.25,.375,.5,.625,.75,.875] if power in (8,16) else [0.]):
            t=4.**(theta-power)
            rate=periodic(t,h=0,coeffs=coeff)
            with mp.workdps(26):
                val=float(mp.invertlaplace(lambda s:hierarchy(s,levels=96),t,method='talbot'))
                alt=float(mp.invertlaplace(lambda s:hierarchy(s,levels=104),t,method='dehoog')) if power in (6,16) and theta==0. else None
            if alt is not None:assert abs(val/alt-1)<1.e-10
            rows.append(dict(power=power,theta=theta,t=t,actual=val,scaled=val/t**2.5,
                         predicted=rate*t**2.5,expected_scaled=rate,ratio=val/t**2.5/rate,check=alt))
            write('multiscale',rows)
            print('multiscale',power,theta,rows[-1]['scaled'],rate,rows[-1]['ratio'],flush=True)
if __name__=='__main__':
    for job in sys.argv[1:] or ['discrete','asymptotic','family','solution']:
        {'discrete':discrete,'asymptotic':asymptotic,'family':family_test,'solution':family_exact}[job]()
