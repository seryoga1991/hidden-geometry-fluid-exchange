"""Two consecutive water-tank files. Postprocess recorded traces with passive probes.
The output units are virtual dissipated energy per reference loading, not measured heat.
"""
from contrast import *
from tracks import windows
import time,sys
PEAK=optimize.minimize_scalar(lambda t:-B(t),bounds=(0,12.),method='bounded').x
LAGS=2.**np.arange(-1.,8.01,.125)
@lru_cache(maxsize=32)
def templates(n,step):
    v=PEAK*step/LAGS
    return np.stack([costmatrix(n,v,q,linear) for linear in (False,True) for q in (1,2)])
def analysis(idx,count,step,mode,delta):
    n=delta.shape[1];m=len(delta)
    c=correlations(delta);z=c.mean(axis=0)
    end=np.mean(np.sum(np.sum(delta,axis=1)**2,axis=1))
    assert abs(end-(z[0]+2*z[1:].sum()))<1e-12
    base=dict(file=idx,frames=count,stride=step,kind=mode,count=m)
    perm=np.r_[z[0],(n-np.arange(1,n))*(end-z[0])/(n*(n-1))]
    matrices=templates(n,step)
    even,odd,el,ol=matrices@z
    M=matrices[1]-matrices[0]
    dq=odd-even
    assert np.max(abs(M[:,0]))<1e-13
    expect=M@perm
    blind=ol-el
    rows=[]
    for i,lag in enumerate(LAGS):
        r=dict(**base,lag_frames=lag,sec=.002*lag,rate=PEAK*500/lag,even=even[i],odd=odd[i],difference=dq[i],
            relative=dq[i]/even[i],linear_even=el[i],linear_odd=ol[i],linear_difference=blind[i],linear_relative=blind[i]/el[i],
            shuffle=expect[i],excess=dq[i]-expect[i],shuffle_relative=expect[i]/(matrices[0,i]@perm))
        rows.append(r)
    # Choose the negative peak for the first file only and retain complete curves.
    k=np.argmin(dq);a=np.argmax(dq)
    ind=c@M[k]
    # The Frullani check uses an independent log-grid integration for each group.
    x=np.arange(-22.,21.001,.1)
    scale=np.array([B(np.exp(t)*np.arange(1,n))@z[1:] for t in x])
    val=-integrate.simpson(scale,x=x)
    target=Z()*.5*(z[0]-end)
    assert abs(val-target)<1.e-10
    summary=dict(**base,energy_jump=z[0],endpoint=end,ratio=end/z[0],C1=z[1]/z[0],
              min_lag=LAGS[k],min=dq[k],min_relative=dq[k]/even[k],
              max_lag=LAGS[a],maximum=dq[a],max_relative=dq[a]/even[a],
              negative_share=np.mean(ind<0),positive_share=np.mean(ind>0),median_at_min=np.median(ind),
              linear_at_min=blind[k],permuted_at_min=expect[k],expected_integral=target,numeric_integral=val,error=abs(val-target))
    lags=[dict(**base,lag=step*j,lag_s=.002*step*j,corr=x,per_lag=x/(n-j),normalized=x/z[0]) for j,x in enumerate(z)]
    return rows,summary,lags
def main(idx):
    rows=[];summary=[];lags=[];increments=[];start=time.time()
    for count in (16,32,64,128):
        raw=windows(idx,count)
        if not len(raw):continue
        v=raw[:,:,5:8]
        for j in range(1,count+1):
            d=v[:,j:]-v[:,:-j]
            y=np.sum(d*d,axis=2).mean(axis=1)
            increments.append(dict(file=idx,frames=count,lag=j,lag_s=j*.002,count=len(v),S2=y.mean(),median=np.median(y)))
        for step in (1,2,4,8):
            if count//step<4:continue
            delta=np.diff(v[:,::step],axis=1)
            r,s,l=analysis(idx,count,step,'record',delta)
            rows.extend(r);summary.append(s);lags.extend(l)
            if step==1:
                print(idx,count,s['count'],'endpoint/variation',round(s['ratio'],4),'argmin',s['min_lag'],'min/even',
                      round(s['min_relative'],5),'max/even',round(s['max_relative'],5),'fraction',round(s['negative_share'],4),flush=True)
        if count>=32:
            # One prescribed permutation and sign sample per record plus the exact ensemble means.
            rng=np.random.default_rng(81451+count*13+idx)
            d=np.diff(v,axis=1)
            cases=dict(perm=d[np.arange(len(v))[:,None],np.argsort(rng.random(d.shape[:2]),axis=1)],
                      sign=d*rng.choice([-1.,1.],size=(*d.shape[:2],1)))
            # An alternative based on the tabulated positions. It is not independent of tracking.
            pos=raw[:,:,2:5]
            cases['finite_difference']=np.diff((pos[:,2:]-pos[:,:-2])/.004,axis=1)
            for tag,delta in cases.items():
                r,s,l=analysis(idx,count,1,tag,delta);rows.extend(r);summary.append(s);lags.extend(l)
        del raw
    for label,rep in [('curves',rows),('summary',summary),('lags',lags),('increments',increments)]:write(f'lab{idx}_'+label,rep)
    print('done',idx,round(time.time()-start,1),flush=True)
def comparison():
    import csv
    out=[]
    curves=[]
    for i in [1,2]:
        with (DATA/f'lab{i}_curves.csv').open() as f:curves.append(list(csv.DictReader(f)))
    for n in (16,32,64,128):
        def match(i,kind='record',step=1):
            return [r for r in curves[i-1] if r['kind']==kind and int(r['frames'])==n and int(r['stride'])==step]
        best=min(match(1),key=lambda x:float(x['difference']))
        for i in (1,2):
            for kind,step in [('record',1),('record',2),('record',4),('record',8),('perm',1),('sign',1),('finite_difference',1)]:
                z=match(i,kind,step)
                for x in z:
                    if x['lag_frames']==best['lag_frames']:out.append(x)
            first=lambda key:np.array([float(x[key]) for x in match(i)])
            if i==2:
                for key in ['difference','linear_difference']:
                    a=np.array([float(x[key]) for x in match(1)])
                    print(n,key,'corr',np.corrcoef(a,first(key))[0,1])
    write('lab_comparison',out)
if __name__=='__main__':
    for job in sys.argv[1:] or ['1','2','compare']:
        if job=='compare':comparison()
        else:main(int(job))
