"""Falsification check for filtering artifacts in the reported tracks.
All polynomial operations use millimetres and frames in this file.
"""
from lab import *
from tracks import open_lab,segments
from fetch_lab import SCRATCH
from scipy.signal import savgol_coeffs as sg
from scipy.linalg import convolution_matrix as conv

def score(a,d,ext):
    x=1000*a[:,:,2:5]
    y=2*a[:,:,5:8] if d==1 else ext
    results=[]
    # Only small time covariance matrices are needed to score every candidate.
    t=np.concatenate((x,y),axis=1).transpose(1,0,2).reshape(2*a.shape[1],-1)
    t[:a.shape[1]]-=t[:a.shape[1]].mean(axis=0)
    G=(t@t.T)/t.shape[1]
    for w in range(4,26):
        for p in range(max(d,1),min(w,8)):
            S=sg(w,p,deriv=0);D=sg(w,p,deriv=d)
            L=np.hstack((conv(D,a.shape[1],'valid'),-conv(S,a.shape[1],'valid')))
            err=np.sqrt(max(0.,np.einsum('ij,ij->',L@G,L)/len(L)))
            rounding=.001/np.sqrt(12)*np.sqrt(D@D+S@S)
            results.append(dict(width=w,order=p,residual=err,round_est=rounding,normalized=err/rounding,
                               worst_possible=.0005*(sum(abs(D))+sum(abs(S)))))
    return sorted(results,key=lambda r:r['residual'])
def rerate(y,mode,w,i,amp,tracks,extra=0.):
    y=y[:,(y.shape[1]-65)//2:(y.shape[1]-65)//2+65]
    delta=np.diff(y,axis=1)
    c=autocorr(delta)
    # Scan over physical lags, including the two original features.
    tau=np.geomspace(.20,64.,257)
    q=costmatrix(64,PEAK/tau,1)@c;z=costmatrix(64,PEAK/tau,2)@c-q
    low=int(np.argmin(z));high=int(np.argmax(z))
    z4=float(((costmatrix(64,[PEAK/4],2)-costmatrix(64,[PEAK/4],1))@c)[0])
    summary=dict(file=i,method=mode,w=w,count=tracks,noise_gain=amp,rms=np.sqrt(c[0]/64),
                 min_lag=tau[low],max_lag=tau[high],minimum=z[low],maximum=z[high],
                 low_fraction=z[low]/q[low],high_fraction=z[high]/q[high],four=z4,
                 first=c[1]/c[0],step_ratio=(c[0]+2*c[1:].sum())/c[0],
                 perturbations=extra)
    return summary,[dict(file=i,method=mode,w=w,lag=t,relative=x/e,difference=x) for t,x,e in zip(tau,z,q)]
def run(i):
    raw=windows(i,128);n=len(raw)
    a=open_lab(i)
    s,l=segments(a)
    k=s[l>=129]+(l[l>=129]-129)//2
    assert np.array_equal(a[k,0],raw[:,0,0])
    acc=np.loadtxt(SCRATCH/f'trimmed_{i}',usecols=(7,8,9))[k[:,None]+np.arange(129)[None,:]]
    candidates=[];ledger=[];curves=[]
    for d in (1,2):
        result=score(raw,d,acc)
        print(i,d,'best',result[0],'next',result[1]['residual'],flush=True)
        for q in result:candidates.append(dict(file=i,derivative=d,**q))
    X=raw[:,:,2:5]*1e3;V=raw[:,:,5:]*2
    # Raw velocities, reported precision .001 mm/frame.
    matrix=lambda w,d,m=139:conv(sg(w,3,deriv=d),m,'valid')
    A=np.vstack([matrix(11,j) for j in (0,1)])
    obs=np.concatenate([X,V],axis=1).transpose(1,0,2).reshape(258,-1)
    Ainv=np.linalg.pinv(A);fit=Ainv@obs
    pred=A@fit
    err=pred-obs
    accel_predict=matrix(11,2)@fit
    erracc=accel_predict-acc.transpose(1,0,2).reshape(129,-1)
    # Held-out acceleration supplied in the release is not used in fitting the input.
    def delta0(z):return z.reshape(len(z),-1,3).transpose(1,0,2)
    checks=dict(file=i,count=n,condition=np.linalg.cond(A),rms_position=np.sqrt(np.mean(err[:129]**2)),
            rms_velocity=np.sqrt(np.mean(err[129:]**2)),acceleration_rms=np.sqrt(np.mean(erracc**2)),
            accel_rms=np.sqrt(np.mean(acc**2)),accel_error_rel=np.linalg.norm(erracc)/np.linalg.norm(acc),
            max_published_error=float(np.max(abs(err))),center_peak=PEAK)
    print(checks,flush=True)
    record('filter_checks_'+str(i),checks)
    z,b=rerate(V,'released',11,i,0,n);ledger.append(z);curves.extend(b)
    rng=np.random.default_rng(5173+i)
    jitter=rng.uniform(-.0005,.0005,size=obs.shape)
    rough=Ainv@jitter
    for w in range(5,26,2):
        # Also apply a second polynomial smoother on the published velocity,
        # without solving an inverse problem.
        for mode,operator,obs0 in [('compatible',matrix(w,1),fit),
                                   ('additional',matrix(w,0,129),obs[129:])]:
            u=delta0(operator@obs0)
            gain=np.sqrt(np.mean(np.sum((operator@Ainv if mode=='compatible' else operator)**2,axis=1)))
            z,b=rerate(u,mode,w,i,gain,n)
            ledger.append(z);curves.extend(b)
            if mode=='compatible':
                u1=delta0(operator@(obs0+rough))
                check=rerate(u1,mode,w,i,gain,n)[0]
                z['perturbations']=abs(check['maximum']/z['maximum']-1)
                print(i,w,*[round(z[t],4) for t in ('min_lag','max_lag','low_fraction','high_fraction','rms')],flush=True)
    write(f'filters{i}',candidates);write(f'sensitivity{i}',ledger);write(f'filter_curves{i}',curves)
if __name__=='__main__':
    for job in sys.argv[1:] or [1,2]:run(int(job))
