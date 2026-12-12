"""Mobile two-sided diffusion loops exchanging momentum with a periodic 3D fluid.
Exact internal evolution during a midpoint port step. No explicit stability limit
from increasing the number of bodies on a loop. The other dynamics use RK4.
"""
import numpy as np
from scipy.linalg import eigh
from loop_linear import cover,cyclic,write,OUT,shear
from bridge import pairing,obs,initial,sample,SEEDS,sites,filter_multiplier,coupling
from mobile import irfft,rfft,project,curl,cross,dot,density
import json,time,sys

class Reservoir:
    def __init__(self,N,q,dt,M,c,D,kind):
        # q=1 no swap, q=2 one swap. The graph is built independently each time.
        self.kind=kind
        if kind in ('cycle','both','late') or kind.startswith('split'):
            signs=[1]*N;signs[-1]=3-2*q
            if kind=='late':signs[1]*=-1;signs[-1]*=-1
            L=cover(signs);m=M/N
            fraction=(float(kind[5:])/100 if kind.startswith('split') else .5 if kind=='both' else 1.)
            assert 0<=fraction<=1
            ports=[(0,fraction*c),(N,(1-fraction)*c)]
        elif kind=='rigid':
            L=np.zeros((3-q,3-q));m=M*q;ports=[(0,c)]
        elif kind=='collapse':
            # mass matched to the responsive part only, used for a fixed-center control
            L=cyclic(N*q);m=M/N;ports=[(0,c)]
        else:raise ValueError(kind)
        H=D*N*N*L
        for i,kappa in ports:H[i,i]+=kappa/m
        lam,R=eigh(H)
        assert np.min(lam)>-1.e-9
        lam=np.maximum(lam,0.)
        E=-np.expm1(-lam*dt)
        IminusP=(R*E)@R.T
        self.n=len(lam)
        self.r=m*IminusP.sum(axis=0)
        self.p=np.eye(self.n)-IminusP
        self.a=self.r.sum()
        self.m=m
        assert self.a>0 and self.a<=c*dt+1.e-10
        x=dt*(lam[:,None]+lam[None,:])
        psi=dt*np.divide(-np.expm1(-x),x,where=x!=0,out=np.ones_like(x))
        self.heat=R@(psi*sum(kappa*np.outer(R[i],R[i]) for i,kappa in ports))@R.T
    def advance(self,u,x,V,filt,k,k2,mask):
        b=len(x)
        Y=V.reshape(self.n,-1)
        w0=(self.r@Y/self.a).reshape(b,3)
        mass=np.full(b,self.a/b)
        rate=np.ones(b)
        uu=u
        for count in range(18):
            back,unused,seen,stat=coupling(irfft(uu*filt),x,w0,mass,rate)
            z=project(k,k2,mask,rfft(back)*filt)
            test=u+.5*z
            if np.max(abs(test-uu))<2.e-15:break
            uu=test
        else:raise RuntimeError('port fixed point did not converge')
        Y0=Y-seen.reshape(1,-1)
        A=self.p@Y0
        Qc=np.einsum('ij,ij->',Y0,self.heat@Y0)/b
        Q=0.5*self.m*(np.sum(Y0**2)-np.sum(A**2))/b
        out=A+seen.reshape(1,-1)
        Qd=Q-Qc
        assert Qc>=-1.e-10 and Qd>=-1.e-10
        return u+z,out.reshape(V.shape),Qc,Qd,count+1

def init(seed,n):
    if seed=='shear':
        u=np.zeros((3,n,n,n//2+1),complex)
        u[0,0,(1,-1),0]=.5
        return u,np.zeros_like(u)
    return initial(seed,n)
def simulate(tag,seed='27',q=1,h=0,N=8,n=48,b=16,dt=.02,T=2.,D=1.,M=.25,c=.5,nu=.0125,
             sigma=.22,kind='cycle',power=0.,fixed=False):
    cfg=locals().copy()
    spec=OUT/(tag+'.json')
    if spec.exists():
        a=json.loads(spec.read_text());assert cfg==a['config'],tag
        return
    then=time.time()
    k,k2,mask,w=obs(n)
    filt=filter_multiplier(n,sigma)
    R=Reservoir(N,q,dt/2,M,c,D,kind)
    u,f=init(seed,n)
    x,_,_=sites(b,2*M,'uniform')
    V=np.tile((h*sample(u,x,filt))[None,:,:],(R.n,1,1))
    v0=V[0].copy()
    hi=k2>36
    u0=.5*pairing(u,u)
    high0=.5*pairing(u*hi,u)
    total=u0+.5*R.m*np.sum(V*V)/len(x)
    mom=u[:,0,0,0].real+R.m*V.sum(axis=0).mean(axis=0)
    def fluid(z):
        W=irfft(z)
        adv=project(k,k2,mask,rfft(cross(W,irfft(curl(k,z)))))
        if power>0:
            s=2*z[0,0,4,0].real;l=2*z[2,4,0,0].real;den=s*s+l*l
            assert den>1.e-8
            f[0,0,(4,-4),0]=power*s/den;f[2,(4,-4),0,0]=power*l/den
        tr=w*dot(z.conj(),adv).real
        diss=nu*w*k2*density(z)
        ww=w*dot(z.conj(),f).real
        return adv+f-nu*k2*z,np.array([tr[hi].sum(),diss.sum(),diss[hi].sum(),ww.sum(),ww[hi].sum(),np.sum(abs(f)**2*w),np.max(abs(W))])
    steps=round(T/dt)
    assert abs(T-steps*dt)<1e-10
    ledger=np.zeros(7)
    Ch=Dh=Rh=Rhi=0.
    traces=[];iters=0;cfl=0.
    def contact(u,V):
        nonlocal Ch,Dh,Rh,Rhi,iters
        out,V1,C,B,num=R.advance(u,x,V,filt,k,k2,mask)
        Ch+=C;Dh+=B
        delta=w*(density(out)-density(u))*.5
        Rh+=np.sum(delta);Rhi+=np.sum(delta[hi])
        iters=max(iters,num)
        return out,V1
    def log(j):
        a,bv=fluid(u)
        ef=.5*pairing(u,u);eh=.5*pairing(u*hi,u);eb=.5*R.m*np.sum(V**2)/len(x)
        p=u[:,0,0,0].real+R.m*V.sum(axis=0).mean(axis=0)
        traces.append(dict(t=dt*j,F=bv[0],D=bv[1],W=bv[3],I=ledger[0],visc=ledger[1],high_visc=ledger[2],
             work=ledger[3],high_work=ledger[4],drive2=ledger[5],contact=Ch,internal=Dh,heat=Ch+Dh,
             reaction=Rh,high_reaction=Rhi,E=ef,Ehigh=eh,Eloop=eb,momentum=np.linalg.norm(p-mom),
             balance=ef+eb-total+ledger[1]+Ch+Dh-ledger[3],fluid_balance=ef-u0+ledger[1]-ledger[3]-Rh,
             high_balance=eh-high0+ledger[2]-ledger[4]-Rhi-ledger[0],amp=2*u[0,0,1,0].real,
             extra_energy=np.sum(w*density(u))-.5*(2*u[0,0,1,0].real)**2,cfl=cfl))
    period=max(1,round(.1/dt))
    log(0)
    for it in range(steps):
        u,V=contact(u,V)
        if not fixed:x+=dt*V.mean(axis=0)
        f1,o1=fluid(u);f2,o2=fluid(u+.5*dt*f1);f3,o3=fluid(u+.5*dt*f2);f4,o4=fluid(u+dt*f3)
        u+=dt/6*(f1+2*f2+2*f3+f4)
        ledger+=dt/6*(o1+2*o2+2*o3+o4)
        cfl=max(cfl,max(o1[-1],o2[-1],o3[-1],o4[-1],np.max(abs(V)))*dt*n/(2*np.pi))
        u,V=contact(u,V)
        if (it+1)%period==0 or it+1==steps:log(it+1)
    write(tag,traces)
    errors={s:max(abs(o[s]) for o in traces) for s in ('momentum','balance','fluid_balance','high_balance')}
    if seed=='shear':
        j=np.exp(-sigma*sigma/2)
        ref=shear(N,q,[r['t'] for r in traces],M=M,c=c,D=D,nu=nu,j=j,follow=bool(h))
        errors['shear']=max(abs(ref-np.array([r['amp'] for r in traces])))
        errors['leakage']=max(abs(r['extra_energy']) for r in traces)
    values=dict(config=cfg,errors=errors,steps=steps,elapsed=time.time()-then,iterations=iters,cfl=cfl)
    spec.write_text(json.dumps(values,indent=2))
    print(tag,'I',round(ledger[0],6),'Q',round(Ch+Dh,6),'err','%.2g'%errors['balance'],
           'iter',iters,'sec',round(values['elapsed'],2),'shear',errors.get('shear','-'),flush=True)

def checks():
    for q in (1,2):
        for h in [0,1]:
            for n,b,dt in [(12,12,.04),(12,12,.02),(12,12,.01),(24,24,.01)]:
                simulate(f'c_q{q}_h{h}_n{n}_b{b}_{round(dt*1000)}',seed='shear',q=q,h=h,n=n,b=b,N=8,dt=dt,T=1.,sigma=.22)
        for tag,kind,fixed in [('both','both',False),('basic','cycle',False),('late','late',False),('fixed','cycle',True),('collapse','collapse',True)]:
            simulate(f'test_{tag}_{q}',n=24,b=12,N=6,q=q,kind=kind,fixed=fixed,T=.4)
def base(job):
    for seed in SEEDS:
        for h in (0,1):
            for q in (1,2):
                run=dict(seed=seed,q=q,h=h)
                if job=='base':simulate(f'flow_{seed}_{h}_{q}',**run)
                if job=='power':simulate(f'power_{seed}_{h}_{q}',power=.24,**run)
                if job=='rigid':simulate(f'rigid_{seed}_{h}_{q}',kind='rigid',**run)
                if seed not in SEEDS[:2]:continue
                if job=='resolution':
                    for label,par in [('N4',dict(N=4)),('N16',dict(N=16)),('N32',dict(N=32)),('dt',dict(dt=.01)),('b',dict(b=24)),
                            ('n',dict(n=64)),('all',dict(n=64,b=24,dt=.01,N=16))]:
                        simulate(f'grid{label}_{seed}_{h}_{q}',**par,**run)
                if job=='controls':
                    for label,par in [('Dslow',dict(D=.1)),('Dfast',dict(D=10.)),('Dvery',dict(D=100.)),('both',dict(kind='both')),
                            ('less',dict(c=.25)),('more',dict(c=1.0))]:
                        simulate(f'ctl{label}_{seed}_{h}_{q}',**par,**run)
if __name__=='__main__':
    for job in sys.argv[1:] or ['checks','base','power','resolution','controls','rigid']:
        if job=='checks':checks()
        else:base(job)
