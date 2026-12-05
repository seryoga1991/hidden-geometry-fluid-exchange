"""Pressure-compensated independent backward pairs in decaying periodic ABC flow."""
import json
from pathlib import Path

import numpy as np


NU=.1
TIME=.5
FINE=64
STEPS=(8,16,32,64)
SEED=362701
PAIRS=32768


def velocity_and_source(y,t):
    sx,sy,sz=np.sin(y).transpose(2,0,1)
    cx,cy,cz=np.cos(y).transpose(2,0,1)
    a,b,c=sz+cy,sx+cz,sy+cx
    scale=np.exp(-NU*t)
    velocity=scale*np.stack((a,b,c),axis=-1)
    source=scale**2*np.stack((b*cx-c*sx,c*cy-a*sy,a*cz-b*sz),axis=-1)
    return velocity,source


def track(x,noise,steps):
    dt=TIME/steps
    y=np.repeat(x,2,axis=0)
    initial=velocity_and_source(y,TIME)[0]
    accum=np.zeros_like(y)
    increments=noise.reshape(steps,FINE//steps,*noise.shape[1:]).sum(axis=1)
    for i,dw in enumerate(increments):
        t=TIME-i*dt
        u0,g0=velocity_and_source(y,t)
        predictor=y-dt*u0+dw
        u1,_=velocity_and_source(predictor,t-dt)
        y+=dw-.5*dt*(u0+u1)
        _,g1=velocity_and_source(y,t-dt)
        accum+=.5*dt*(g0+g1)
    base=velocity_and_source(y,0.)[0]
    full=base+accum
    def pair(v):
        return .25*np.sum((v[0]-v[1])**2,axis=-1)
    actual=pair(full)
    bare=pair(base)
    def tested(v):
        return np.mean(np.sum((v-initial)*initial,axis=-1),axis=0)
    return np.stack((actual,bare,bare-actual,tested(full),tested(base)),axis=1)


def describe(a):
    return dict(mean=float(a.mean()),se=float(a.std(ddof=1)/np.sqrt(len(a))))


def main():
    rng=np.random.default_rng(SEED)
    batch=512
    samples={n:[] for n in STEPS}
    for _ in range(PAIRS//batch):
        x=rng.uniform(-np.pi,np.pi,(1,batch,3))
        dw=rng.normal(0,np.sqrt(2*NU*TIME/FINE),(FINE,2,batch,3))
        for n in STEPS:
            samples[n].append(track(x,dw,n))
    samples={n:np.concatenate(rows) for n,rows in samples.items()}
    names=('compensated','without_pressure','paired_difference','moment_compensated','moment_bare')
    runs={n:{key:describe(a[:,j]) for j,key in enumerate(names)} for n,a in samples.items()}
    for n in STEPS:
        runs[n]['compensated_minus_finest']=describe(samples[n][:,0]-samples[FINE][:,0])
    exact=1.5*(1-np.exp(-2*NU*TIME))
    assert abs(runs[FINE]['compensated']['mean']-exact)<4*runs[FINE]['compensated']['se']
    out=dict(seed=SEED,pairs=PAIRS,nu=NU,T=TIME,exact_space_mean_integrated_loss=exact,runs=runs)
    Path(__file__).with_name('abc_pair.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf8')
    print('exact',exact)
    for n in STEPS:
        print(n,runs[n])


if __name__=='__main__':
    main()
