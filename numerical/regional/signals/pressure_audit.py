"""Independent Eulerian calculation of the first finite-sampling correction.
Evaluate the entire convective product spectrum (including modes outside Galerkin support).
"""
from tracer import *
from contrast import write
from scipy.integrate import simpson
class Auditor:
    def __init__(self,n,nu,force):
        cp=self.cp=gpu_backend()
        K=(n-1)//3
        m=self.m=int(np.ceil((4*K+1)/8))*8
        self.n=n;self.nu=nu;self.force=force;self.K=K
        x=cp.fft.fftfreq(m,1./m).round().astype(cp.float64)
        self.k=cp.stack(cp.meshgrid(x,x,cp.arange(m//2+1,dtype=cp.float64),indexing='ij'))
        self.k2=cp.sum(self.k**2,axis=0)
        self.w=cp.ones(m//2+1,dtype=cp.float64)*2;self.w[0]=1;self.w[-1]=1
        self.retain=cp.max(abs(self.k),axis=0)<=K
        self.tmp=cp.zeros((3,m,m,m//2+1),dtype=cp.complex128)
    def calc(self,u):
        cp=self.cp;m=self.m;n=self.n
        for a in (slice(0,n//2),slice(1-n//2,None)):
            for b in (slice(0,n//2),slice(1-n//2,None)):
                self.tmp[:,a,b,:n//2]=u[:,a,b,:n//2]
        z=self.tmp
        def inv(a):return cp.fft.irfftn(a,s=(m,)*3,axes=AX,norm='forward')
        def ft(a):return cp.fft.rfftn(a,axes=AX,norm='forward')
        v=inv(z)
        omega=inv(1j*cp.cross(self.k,z,axis=0))
        v2=ft(.5*cp.sum(v*v,axis=0))
        b=1j*self.k*v2-ft(cp.cross(v,omega,axis=0))
        del v,omega,v2
        longitudinal=cp.abs(cp.sum(self.k*b,axis=0))**2/cp.maximum(self.k2,1.)
        total=cp.sum(cp.abs(b)**2,axis=0)
        E=cp.sum(cp.abs(z)**2,axis=0)
        pressure=cp.sum(self.w*longitudinal)
        visc=cp.sum(self.w*E*self.k2*self.nu)
        lap=cp.sum(self.w*E*(self.k2*self.nu)**2)
        high=cp.sum(self.w*(total-longitudinal)*(1-self.retain))
        port=self.force*z[0,0,4,0].real
        quad=cp.asarray(.5*self.force**2)
        cross=-32*self.nu*port
        return cp.asnumpy(cp.stack([pressure,high,port,quad,cross,visc,lap,pressure+high+quad+cross]))
def run_audit(tag,obs=.05):
    src=DATA/('tracer_'+tag+'.json')
    name=f'audit_{tag}'+('' if obs==.05 else '_fine')
    if (DATA/(name+'.json')).exists():return
    meta=json.loads(src.read_text());c=meta['config']
    n,nu,force,dt,T=(c[k] for k in ('n','nu','force','dt','T'))
    ns=round(T/dt);period=round(obs/dt)
    assert abs(period*dt-obs)<1e-10 and ns%period==0
    sim=GPU(state(c['src'],n),nu,force)
    ctrl=Auditor(n,nu,force)
    rows=[];st=time.time()
    keys=('pressure','residual','work','force2','viscous_cross','D','nu2_lap','G')
    for j in range(ns+1):
        if j%period==0:
            rows.append(dict(t=dt*j,**dict(zip(keys,ctrl.calc(sim.u)))))
        if j<ns:sim.advance(dt,[0.,0.,0.])
    write(name,rows)
    t=[r['t'] for r in rows]
    integrals={k:float(simpson([r[k] for r in rows],x=t)) for k in keys}
    int_D=meta['viscous']
    integrals['D_gap']=integrals['D']-int_D
    integrals['W_gap']=integrals['work']-meta['work']
    record(name,dict(interval=obs,m=ctrl.m,elapsed=time.time()-st,integrals=integrals))
    print(tag,obs,round(time.time()-st,2),*[round(integrals[k],7) for k in ('pressure','residual','G','D','D_gap','W_gap')],flush=True)

def main(job):
    if job=='window':series=['w'+s for s in SEEDS]
    elif job=='fine':series=['w27','w94']
    elif job=='early':series=['shear5','tgv5']
    elif job=='visc':series=[f'nu{s}_{j}' for s in ('27','94') for j in range(4)]
    elif job=='long':series=['long27','long94']
    else: raise ValueError(job)
    for t in series:
        run_audit(t,.025 if job=='fine' else .05)
        clear()
if __name__=='__main__':
    for job in sys.argv[1:] or ['early','window','fine']:main(job)
