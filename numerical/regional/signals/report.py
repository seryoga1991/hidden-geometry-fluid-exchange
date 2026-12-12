"""Aggregate independent path blocks. Coarse path records sum fine velocity and force increments.
The comparison to a simulation at coarser dt is independent of this thinning operation.
"""
from contrast import *
import re
from math import sqrt
from functools import lru_cache
RATES=2.**np.arange(-6.,15.01,.25)
@lru_cache(maxsize=24)
def weights(n,dt):
    # Avoid a large tensor with mode, scale and lag axes.
    return np.stack([costmatrix(n,RATES*dt,q)/.5 for q in (1,2)])
def error(x,axis=0):return np.std(x,axis=axis,ddof=1)/np.sqrt(x.shape[axis])
def trial(tag):
    a=DATA/('tracer_'+tag+'.json')
    meta=json.loads(a.read_text())
    c=meta['config']
    curves=[];details=[];lags=[]
    ref=meta['viscous']
    with np.load(a.with_suffix('.npz')) as file:
        for j,g in enumerate(c['factors']):
            for stride in [1,2,4,8,16]:
                key=f'g{j}_c{stride}'
                if key not in file: continue
                C=file[key]
                dt=c['dt']*stride
                for view in (['all','vertical'] if stride==1 and g==1 else ['all']):
                    z=C.sum(axis=2) if view=='all' else C[:,:,2,:]
                    # Reference D is the full spatial loss. The vertical-only observation has
                    # its own compensated endpoint estimate, not the three-component D.
                    x=z[:,0];y=z[:,1];f=z[:,2]
                    raw=np.stack((x,y,f,x-y-f),axis=1)
                    base=dict(tag=tag,kappa=g,stride=stride,view=view,dt=dt,nu=c['nu'],N=c['n'],npaths=c['paths'],
                        D=ref,raw_work=meta['work'],ledger=meta['ledger'])
                    # Compute a rate scan on the primary record and all thinnings.
                    w=weights(z.shape[-1],round(dt,12))
                    for i,typ in enumerate(['raw','comp','force','cross']):
                        r=raw[:,i,:]
                        end=.5*r[:,0]+r[:,1:].sum(axis=-1);rv=.5*r[:,0]
                        v=w@r.T
                        E=v[0].mean(axis=-1);O=v[1].mean(axis=-1)
                        q=v[1]-v[0];dq=q.mean(axis=-1);se=error(q,1)
                        ix=np.argmin(dq);iy=np.argmax(dq)
                        z0=end.mean()
                        heat=(rv-end)*Z()*.5
                        # Analytic integral, per 0.5 combined mass. Compare numerical partial integration.
                        integ=integrate.simpson(dq,x=np.log(RATES))*.5
                        details.append(dict(**base,variable=typ,endpoint=z0,endpoint_se=error(end),quadratic=rv.mean(),quadratic_se=error(rv),
                              min_rate=RATES[ix],min_response=dq[ix],min_err=se[ix],max_rate=RATES[iy],max_response=dq[iy],max_err=se[iy],
                              logarea=heat.mean(),scanned=integ,recovered=z0+integ/Z(),common64=E[np.argmin(abs(RATES-64))],
                              common1024=E[np.argmin(abs(RATES-1024))]))
                        if stride==1 and view=='all':
                            for k,rate in enumerate(RATES):
                                curves.append(dict(tag=tag,kappa=g,variable=typ,rate=rate,D=ref,even=E[k],odd=O[k],difference=dq[k],se=se[k]))
                            if g==1 and len(r.T)<801:
                                for k in range(min(25,len(r.T))):
                                    lags.append(dict(tag=tag,variable=typ,k=k,lag=dt*k,C=r[:,k].mean(),error=error(r[:,k])))
    return details,curves,lags

def aggregate(rows):
    a=[r for r in rows if re.fullmatch(r'w(27|94|mix10[1-8])',r['tag'])]
    out=[]
    for g in [0.,1.,2.]:
        for typ in ['raw','comp','force','cross']:
            z=[r for r in a if r['kappa']==g and r['variable']==typ]
            if not z:continue
            for rate in RATES:
                c=[r for r in z if r['rate']==rate]
                f=lambda k:np.array([r[k]/r['D'] for r in c])
                b=f('difference')
                out.append(dict(factor=g,variable=typ,rate=rate,n=len(b),even=f('even').mean(),
                     odd=f('odd').mean(),change=b.mean(),low=b.min(),high=b.max(),pos=np.sum(b>0.),
                     mcse=np.linalg.norm(f('se'))/len(b),spread=b.std(ddof=1)))
    write('cohort_curves',out)
    for g in [0.,1.,2.]:
        for typ in ['raw','comp','force','cross']:
            z=[r for r in out if r['factor']==g and r['variable']==typ]
            if not z:continue
            l=min(z,key=lambda r:r['change']);h=max(z,key=lambda r:r['change'])
            print(g,typ,'even at ends',round(z[0]['even'],5),round(z[-1]['even'],5),'range',*[round(q,7) for q in (l['change'],h['change'])],'at',l['rate'],h['rate'],flush=True)
def main():
    data=[];curves=[];lag=[]
    for file in sorted(DATA.glob('tracer_*.json')):
        d,r,x=trial(file.stem[7:])
        data.extend(d);curves.extend(r);lag.extend(x)
    write('path_summary',data);write('path_curve',curves);write('path_lags',lag);aggregate(curves)
if __name__=='__main__':main()
