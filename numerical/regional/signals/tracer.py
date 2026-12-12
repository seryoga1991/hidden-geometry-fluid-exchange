"""Forward SDE in an incompressible carrier, with backward velocity compensation.
Eulerian dynamics use the project's independent CPU-tested dealiased CUDA solver.
Trajectories start from the invariant spatial volume. No time extrapolation of a field.
"""
from pathlib import Path
import numpy as np
from scipy import fft
import time,sys,gc,json
from contrast import DATA,record
sys.path.insert(0,str(DATA.parents[1]/'flow'))
from solver import gpu_backend,GPU,restart,geometry,density,resize,AX,rhs
from inputs import snapshot,SEEDS

class Sampler:
    def __init__(self,n,m,force):
        cp=self.cp=gpu_backend()
        self.n=n;self.m=m
        kn,k2,keep,w=geometry(n)
        self.k=cp.asarray(kn,dtype=cp.float64)
        self.k2=cp.asarray(k2,dtype=cp.float64)
        self.keep=cp.asarray(keep)
        self.inv=cp.asarray(1./np.maximum(k2,1.))
        self.factor=cp.asarray(1./np.prod(np.sinc(kn/m)**6,axis=0))
        self.f=cp.zeros_like(self.k,dtype=cp.complex128)
        self.f[0,0,(4,-4),0]=.5*force
        self.spectral=cp.zeros((9,m,m,m//2+1),dtype=cp.complex128)
        self.probe=cp.RawKernel((Path(__file__).parent/'probes.cu').read_text(encoding='ascii'),'probe')
    def fields(self,u,raw):
        cp=self.cp;n=self.n;m=self.m
        adv=(raw-self.k*(cp.sum(raw*self.k,axis=0)*self.inv))*self.keep/n**3
        combine=cp.concatenate((u,adv+self.f,-self.k2*u))*self.factor
        M=n//2
        for a in [slice(0,M),slice(1-M,None)]:
            for b in [slice(0,M),slice(1-M,None)]:self.spectral[:,a,b,:M]=combine[:,a,b,:M]
        return cp.fft.irfftn(self.spectral,s=(m,)*3,axes=AX,norm='forward')
    def sample(self,G,x,only=False):
        cp=self.cp;b=len(x);m=self.m
        x=cp.ascontiguousarray(x,dtype=cp.float64)
        w=cp.empty_like(x)
        acc=cp.empty((b,3,4),dtype=cp.float64);lap=cp.empty_like(x)
        self.probe(((b+127)//128,),(128,),(np.int32(m),np.int32(b),np.int32(only),G,x,w,acc,lap))
        if only:return w
        return w,acc[:,:,0]+cp.sum(acc[:,:,1:]*w[:,None,:],axis=2),lap

def state(src,n):
    if src.startswith('w'):return resize(snapshot('kol_'+src[1:],16),n)*geometry(n)[2]
    return restart(src,n)
def initial_rhs(sim,u):
    n=sim.n;cp=sim.cp
    sim.prepare(sim.grid,sim.block,(np.int32(n),u,sim.pre))
    v=cp.fft.irfftn(sim.pre,s=(n,n,n),axes=AX,norm='forward')
    sim.cross3(sim.grid3,sim.block,(np.int32(n**3),v,sim.product))
    return cp.fft.rfftn(sim.product,axes=AX)
def verify():
    cp=gpu_backend()
    results=[]
    for src,n in [('shear',24),('tgv',24),('w27',80)]:
        u=state(src,n);sim=GPU(u,.0125,1)
        rng=np.random.default_rng(8153)
        x=rng.uniform(-6.,12.,size=(24,3))
        k,k2,keep,w=geometry(n)
        nu=.0125;du=rhs(u,nu,1,4,.24,0.)[0]+nu*k2*u
        q=k[:,keep].T
        phases=np.exp(1j*x@q.T)*np.broadcast_to(w,k2.shape)[keep]
        value=(phases@u[:,keep].T).real
        lap=(phases@(-k2*u)[:,keep].T).real
        acc=(phases@du[:,keep].T).real
        for j in range(3):acc+=value[:,j,None]*(phases@(1j*k[j]*u)[:,keep].T).real
        for m in ((n,2*n,4*n) if n==24 else (96,120,160)):
            test=Sampler(n,m,1)
            G=test.fields(sim.u,initial_rhs(sim,sim.u))
            out=test.sample(G,cp.asarray(x))
            e=[np.sqrt(np.mean((a.get()-b)**2))/np.sqrt(np.mean(b**2)) for a,b in zip(out,(value,acc,lap))]
            results.append(dict(src=src,n=n,m=m,u=e[0],impulse=e[1],lap=e[2]))
            print(src,n,m,e,flush=True)
            del G,test,out
            clear()
        del sim
        clear()
    record('probe_check',results)

def lagblocks(dv,back,blocks,strides):
    """Mean sum over the time axis, grouped by block, observable, vector component and lag.
    Observable order raw, compensated, impulse. Two marginal energies and one cross term.
    """
    t,p,dim=dv.shape
    assert p%blocks==0 and back.shape==dv.shape
    out={}
    for stride in strides:
        if t%stride:continue
        n=t//stride;L=fft.next_fast_len(2*n,real=True)
        a=np.zeros((blocks,3,dim,n))
        for b in range(blocks):
            index=slice(b*(p//blocks),(b+1)*(p//blocks))
            raw=dv[:,index].reshape(n,stride,-1,dim).sum(axis=1)
            force=back[:,index].reshape(n,stride,-1,dim).sum(axis=1)
            for i,z in enumerate([raw,raw-force,force]):
                sp=fft.rfft(z,n=L,axis=0,workers=1)
                a[b,i]=fft.irfft(np.mean(abs(sp)**2,axis=1),n=L,axis=0)[:n].T
        out['c'+str(stride)]=a
    return out
def run(tag,src='w27',nu=.0125,n=80,m=120,dt=.005,T=1.,force=1,paths=8192,blocks=16,
        factors=(0.,1.,2.),normal_seed=58475,base=.0025):
    cfg=json.loads(json.dumps(locals()))
    info=DATA/('tracer_'+tag+'.json')
    pack=info.with_suffix('.npz')
    if info.exists() and pack.exists():
        assert json.loads(info.read_text())['config']==cfg,tag
        return
    cp=gpu_backend();start=time.time()
    stride=round(dt/base);ns=round(T/dt)
    assert abs(stride*base-dt)+abs(dt*ns-T)<1e-10
    u0=state(src,n)
    sim=GPU(u0,nu,force)
    sm=Sampler(n,m,force)
    kg,k2,keep,w=geometry(n)
    rng=np.random.default_rng(normal_seed)
    nbranch=len(factors);total=paths*nbranch
    init=rng.random((paths,3))*2*np.pi
    x=cp.asarray(np.tile(init,(nbranch,1)))
    kap=cp.asarray(np.repeat(nu*np.array(factors),paths)[:,None])
    sd=cp.sqrt(2*kap*base)
    inc=np.empty((ns,total,3));work=np.empty_like(inc)
    metrics=[];prior=None
    for j in range(ns+1):
        def observe(stage,u,raw):
            nonlocal x,prior
            if stage!=0:return
            g=sm.fields(u,raw)
            if j:
                # The same fine Brownian path is coarsened in matched time trials.
                noise=cp.asarray(rng.standard_normal((stride,paths,3)).sum(axis=0))
                step=sd*cp.tile(noise,(nbranch,1))
                pred=x+dt*prior[0]+step
                estimate=sm.sample(g,pred,True)
                x+=step+dt*.5*(prior[0]+estimate)
            V,F,lap=sm.sample(g,x)
            back=F+(nu-kap)*lap
            if j:
                inc[j-1]=(V-prior[0]).get()
                work[j-1]=(.5*dt*(prior[1]+back)).get()
            prior=(V,back)
        if j<ns:
            sim.advance(dt,[0.,0.,0.],observe)
        else:
            observe(0,sim.u,initial_rhs(sim,sim.u))
    u=sim.state();hist,wk=sim.totals()
    e0=.5*np.sum(w*density(u0));e1=.5*np.sum(w*density(u))
    D=np.sum(w*hist[1]);work_done=wk[0]
    # Check that the solver uses the same convention for the integrated forcing.
    assert abs(e1-e0+D-work_done)<1.e-5,(e0,e1,D,work_done)
    loc=cp.asnumpy(x)
    data={};summary=[]
    for j,fac in enumerate(factors):
        ids=slice(paths*j,paths*(j+1))
        blocks1=lagblocks(inc[:,ids],work[:,ids],blocks,[1,2,4,8,16])
        for key,z in blocks1.items():data[f'g{j}_{key}']=z
        z=blocks1['c1'].sum(axis=2)
        energy=.5*z[:,:2,0]+z[:,:2,1:].sum(axis=-1)
        exact=fac*D
        u1=np.mean(np.exp(1j*loc[ids]),axis=0)
        summary.append(dict(factor=fac,exact=exact,raw=energy[:,0].mean(),compensated=energy[:,1].mean(),
                 stderr=energy[:,1].std(ddof=1)/np.sqrt(blocks),bracket=z[:,0,0].mean()/2,
                 comp_bracket=z[:,1,0].mean()/2,uniform1=max(abs(u1))))
    np.savez_compressed(pack,**data)
    values=dict(config=cfg,summary=summary,runtime=time.time()-start,E0=e0,E1=e1,viscous=D,work=work_done,
                ledger=e1-e0+D-work_done)
    info.write_text(json.dumps(values,indent=2))
    print(tag,round(values['runtime'],2),'D',round(D,7),'comp/expected',[(round(r['compensated'],7),round(r['exact'],7)) for r in summary],flush=True)

def clear():
    cp=gpu_backend();gc.collect()
    cp.fft.config.get_plan_cache().clear()
    cp.get_default_memory_pool().free_all_blocks()
def main(job):
    if job=='verify':verify();return
    if job=='test':
        for src in ['shear','tgv']:
            for dt in [.02,.01,.005]:
                run(src+str(round(dt*1e3)),src=src,force=0,n=32,m=64,dt=dt,paths=8192)
                clear()
    elif job in ('window','fine','ref','visc','long','path'):
        seeds=SEEDS if job=='window' else SEEDS[:2]
        for j,seed in enumerate(seeds):
            cfg=dict(src='w'+seed,normal_seed=58475+j)
            if job=='window':
                run('w'+seed,**cfg)
            elif job=='fine':
                for label,opt in [('time',dict(dt=.0025)),('space',dict(m=160)),('both',dict(n=96,m=160,dt=.0025))]:
                    run('w'+seed+'_'+label,**cfg,**opt)
                    clear()
            elif job=='ref':
                for label,opt in [('grid',dict(n=64,m=96)),('coarse',dict(dt=.01))]:
                    run('w'+seed+'_'+label,**cfg,**opt)
                    clear()
            elif job=='long':
                run('long'+seed,T=4.,dt=.01,paths=4096,**cfg)
            elif job=='path':
                run('more'+seed,paths=32768,blocks=32,factors=(1.,),src='w'+seed,normal_seed=87312+j)
            else:
                for l,(nu,n,m) in enumerate([(.025,48,80),(.0125,64,96),(.00625,80,120),(.003125,96,144)]):
                    run('nu'+seed+'_'+str(l),src=seed,nu=nu,n=n,m=m,normal_seed=58475+j)
                    clear()
            clear()
    else:raise ValueError(job)
if __name__=='__main__':
    for job in sys.argv[1:] or ['verify','test']:main(job)
