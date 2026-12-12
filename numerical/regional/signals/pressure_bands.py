"""Decomposition of a vertical history into five passive scalar channels.
All components use the same solenoidal carrier, cutoff and stage evaluations.
"""
import csv,sys,gc,json,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
HERE=ROOT
sys.path.insert(0,str(ROOT.parent/'flow'))
from solver import geometry,real,fft,restart,CPU,GPU,gpu_backend,AX,resize,curl,project,cross
from inputs import SEEDS
DATA=ROOT/'data'
DATA.mkdir(exist_ok=True)
def init_velocity(name,n):
    if name.startswith('window_'):
        index,tag=name.split('_')[1:]
        path=HERE.parents[2]/'tmp'/'evolution_states'/('kol_'+tag)/(f'{int(index)*10:05}.npz')
        with np.load(path) as a:
            assert abs(float(a['t'])-int(index))<1e-10
            return resize(a['u'],n)*geometry(n)[2]
    if name.startswith('collide'):
        g=np.arange(n)*2*np.pi/n
        x,y,z=g[:,None,None],g[None,:,None],g[None,None,:]
        u=np.zeros((3,n,n,n))
        u[0]=np.sin(y)+.5*np.cos(z)
        u[1]=np.sin(x)*np.cos(z)+.25*np.cos(2*x+z)
        return fft(u)*geometry(n)[2]
    if name.startswith('shear2'):
        g=np.arange(n)*2*np.pi/n
        u=np.zeros((3,n,n,n));u[0]=2.44*np.sin(g[None,:,None])+np.sin(2*g[None,:,None])
        return fft(u)*geometry(n)[2]
    return restart(name,n)

def pad(u,size,xp):
    old=u.shape[-2]
    if old==size:return u
    m=min(old,size)//2
    new=xp.zeros(u.shape[:-3]+(size,size,size//2+1),dtype=u.dtype)
    for a in (slice(0,m),slice(-m+1,None)):
        for b in (slice(0,m),slice(-m+1,None)):new[...,a,b,:m]=u[...,a,b,:m]
    return new
def save(path,rows):
    with path.open('w',newline='') as f:
        out=csv.DictWriter(f,fieldnames=rows[0]);out.writeheader();out.writerows(rows)

def clear():
    cp=gpu_backend();gc.collect()
    cp.fft.config.get_plan_cache().clear();cp.get_default_memory_pool().free_all_blocks()
LABELS=['inc','p4','p8','ph','res']
class Ledger:
    def __init__(self,xp,u,nu,dt,mode,m,cut=None):
        self.xp=xp;self.nu=nu;self.dt=dt;self.mode=mode;self.i=2
        n=self.nf=u.shape[-2];self.m=m
        kmax=self.kmax=(n-1)//3
        assert m>4*kmax
        maxdim=kmax
        self.cut=(m-1-maxdim)//2 if cut is None else cut
        assert 2*self.cut+maxdim<m and self.cut>=kmax
        self.k,self.k2=[xp.asarray(v,dtype=xp.float64) for v in geometry(m)[:2]]
        norm=xp.max(xp.abs(self.k),axis=0)
        self.w=xp.asarray(geometry(m)[3],dtype=xp.float64)
        self.weight=self.k2*self.w*self.nu
        self.keep=norm<=self.cut
        self.pr=norm<=2*kmax
        self.hi=norm>kmax
        self.invk=1/xp.maximum(1.,self.k2)
        self.bands=xp.stack([(self.k2<=16),(self.k2>16)&(self.k2<=64),self.k2>64])
        self.state=xp.zeros((5,m,m,m//2+1),complex)
        self.state[0]=xp.asarray(resize(u[2],m))
        self.Q=xp.zeros((5,5),float)
        self.component=xp.zeros((),dtype=xp.float64)
        self.vweight=nu*xp.asarray(geometry(n)[1]*geometry(n)[3])
        self.upper=xp.zeros(2,dtype=float)
    def forward(self,y):
        return self.xp.fft.rfftn(y,axes=AX,norm='forward')
    def backward(self,y):
        return self.xp.fft.irfftn(y,s=(self.m,)*3,axes=AX,norm='forward')
    def sources(self,z,uu):
        xp=self.xp;k=self.k
        # Fp = i*k_i*E - (kk^T/|k|^2)(u x curl u)_i. Residual cancels
        # the transverse part of the unprojected rotation outside the fluid band.
        rot=self.backward(1j*xp.cross(k,z,axis=0))
        c=self.forward(xp.cross(uu,rot,axis=0));del rot
        pot=self.forward(.5*(uu[0]**2+uu[1]**2+uu[2]**2))
        long=(k[0]*c[0]+k[1]*c[1]+k[2]*c[2])*k[2]*self.invk
        press=(1j*k[2]*pot-long)*self.pr
        res=(long-c[2])*(self.pr & self.hi)
        return press,res
    def rate(self,x,u,extra,stage):
        xp=self.xp
        z=pad(u,self.m,xp);uu=self.backward(z)
        P,R=self.sources(z,uu)
        dy=xp.zeros_like(x)
        dy[1:4]=self.bands*P;dy[4]=R
        # The independent test of the omitted source uses the L2 norm of R.
        rate=xp.stack([xp.sqrt(xp.sum(self.w*xp.abs(R)**2)),xp.sqrt(xp.sum(self.w*xp.abs(P)**2))])
        del P,R,z
        adv=uu[0]*self.backward((1j*self.k[0])*x)
        for i in [1,2]:adv+=uu[i]*self.backward((1j*self.k[i])*x)
        dy-=self.forward(adv);del adv,uu
        dy*=self.keep;dy-=self.nu*self.k2*x
        z=x[:5].reshape((5,-1))
        g=(z.conj()@(x[:5]*self.weight).reshape((5,-1)).T).real
        fac=self.dt/(6. if stage in [0,3] else 3.)
        self.Q+=fac*g
        self.component+=fac*xp.sum(self.vweight*xp.abs(u[2])**2)
        self.upper+=fac*rate
        return dy
    def __call__(self,stage,u,extra):
        a=self.rate(self.state if stage==0 else self.pred,u,extra,stage)
        w=self.dt/6 if stage in (0,3) else self.dt/3
        if stage==0:self.full=w*a
        else:self.full+=w*a
        if stage==3:
            self.state+=self.full
            self.full=None;self.pred=None
        else:self.pred=self.state+(self.dt if stage==2 else self.dt/2)*a
    def heat(self):return float(self.component)
    def observe(self,engine,t,heat):
        xp=self.xp
        q=self.Q.copy() if xp is np else self.Q.get()
        top=self.upper.copy() if xp is np else self.upper.get()
        closure=float(xp.max(xp.abs(self.state[:5].sum(axis=0)-pad(engine.u[2],self.m,xp))))
        assert closure<1.e-10 and abs(heat-q.sum())<1.e-10 and np.linalg.eigvalsh(q).min()>-1.e-11
        row=dict(t=t,D=heat,gram=q.sum(),closure=closure,
                P=q[1:4,1:4].sum(),R=q[4,4],high=q[3,3],
                incoming=q[0,0],P_in=2*q[0,1:4].sum(),R_other=2*q[4,:4].sum(),
                P_high_low=2*q[3,1:3].sum(),high_net=q[3,:].sum(),
                without_res=q[:4,:4].sum(),R_bound=.5*top[0]**2,P_bound=.5*top[1]**2)
        for i,k in enumerate(LABELS):
            for j in range(i,5):row[k+'_'+LABELS[j]]=q[i,j]
        return row
def run(tag,initial='27',nu=.0125,n=80,m=120,dt=.01,T=1.,mode=1,period=.25,cpu=False,cut=None):
    spec=locals().copy()
    file=DATA/('pressure_'+tag)
    info=file.with_suffix('.json')
    if info.exists():
        spec0=json.loads(info.read_text())
        assert spec0['config']==spec
        return
    u=init_velocity(initial,n)
    engine=(CPU if cpu else GPU)(u,nu,mode,nf=4 if mode else 1)
    mk=Ledger(np if cpu else gpu_backend(),u,nu,dt,mode,m,cut)
    times=round(T/dt);obs=round(period/dt)
    assert abs(T-times*dt)<1e-11 and abs(period-obs*dt)<1e-11 and times%obs==0
    weight=geometry(n)[3];total=0.
    records=[]
    then=time.perf_counter()
    for j in range(times+1):
        if j:engine.advance(dt,[0.,0.,0.],mk)
        if j%obs:continue
        ledger,port=engine.totals()
        total+=(ledger[1]*weight).sum()
        # D_z is evaluated independently in the velocity RK stages below using a
        # second component-specific accumulator. Total heat above is for all three.
        q=mk.observe(engine,j*dt,mk.heat())
        q['all_loss']=total
        records.append(q)
    save(file.with_suffix('.csv'),records)
    elapsed=time.perf_counter()-then
    info.write_text(json.dumps(dict(config=spec,cut=mk.cut,seconds=elapsed),indent=2))
    print(tag,round(elapsed,1),*[round(float(q[k]),8) for k in ('D','P','R','incoming','high','P_in','closure')],flush=True)
def verify():
    from solver import rhs
    data=[]
    for n,m,name in [(12,24,'collide'),(16,30,'iso193'),(24,36,'27')]:
        u=init_velocity(name,n);u*=geometry(n)[2]
        a=Ledger(np,u,.0125,.01,1,m)
        k,k2,_,_=geometry(m)
        z=resize(u,m)
        P,R=a.sources(z,real(z))
        v=real(z)
        pressure=np.zeros_like(P)
        for i in range(3):
            for j in range(3):
                pressure+=k[i]*k[j]*fft(v[i]*v[j])
        pressure=1j*k[2]*pressure/np.maximum(k2,1)
        adv=fft(np.sum(v*real(1j*k*z[2]),axis=0))
        physical=resize(rhs(u,.0125,1,4,0.,0.)[1][2],m)
        e=np.max(abs(P-pressure))
        err=np.max(abs(P+R-adv-physical))
        assert e<1e-12 and err<1e-12
        data.append(dict(n=n,m=m,name=name,pressure=e,equation=err))
    save(DATA/'pressure_checks.csv',data);print(data,flush=True)

def execute(arg):
    if arg=='check':verify();return
    if arg=='one':
        run('windows_27',initial='window_16_27')
        clear()
    elif arg in ('visc','windows','visc_ref','window_ref'):
        if arg.startswith('visc'):
            for seed in SEEDS[:2]:
                for j,nu in enumerate([.025,.0125,.00625,.003125]):
                    n,m,dt=[(48,80,.01),(64,96,.01),(80,120,.01),(96,144,.005)][j]
                    if arg=='visc_ref':
                        n,m=[(64,96),(80,120),(96,144),(112,168)][j];dt=.005
                    tag=f'{arg}_{seed}_{j}'
                    run(tag,initial=seed,n=n,m=m,T=1.,dt=dt,period=.25,mode=1,nu=nu)
                    clear()
        else:
            for seed in SEEDS if arg=='windows' else SEEDS[:2]:
                m=120 if arg=='windows' else 144
                run(f'{arg}_{seed}',initial='window_16_'+seed,n=80,m=m,T=1.,dt=.01,
                    period=.25,mode=1,nu=.0125)
                clear()
    else:raise ValueError(arg)

if __name__=='__main__':
    for arg in sys.argv[1:] or ['check']:execute(arg)
