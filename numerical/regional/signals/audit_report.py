"""Short-lag bias audit. Compare impulse and velocity increments to full-grid pressure.
The full vector (three components summed) is essential for the orthogonality identity.
"""
from contrast import *
from math import sqrt
import re
def err(x):return float(x.std(ddof=1)/np.sqrt(x.size))
def analyze():
    allrows=[];comp=[];summ=[]
    for f in sorted(DATA.glob('audit_*.json')):
        if f.stem.endswith('_fine'):continue
        tag=f.stem[6:]
        a=json.loads(f.read_text())['integrals']
        meta=json.loads((DATA/('tracer_'+tag+'.json')).read_text())
        ref=meta['viscous'];c=meta['config']
        y=np.load(DATA/('tracer_'+tag+'.npz'))
        fine=f.with_name(f.stem+'_fine.json')
        gap=abs(a['G']-json.loads(fine.read_text())['integrals']['G']) if fine.exists() else None
        comp.append(dict(tag=tag,fine_gap=gap,**a))
        for j,kappa in enumerate(c['factors']):
            target=kappa*ref;Gt=a['G']+(1-kappa*kappa)*a['nu2_lap']
            for stride in [1,2,4,8]:
                if f'g{j}_c{2*stride}' not in y:continue
                h=stride*c['dt']
                z=y[f'g{j}_c{stride}'].sum(axis=2)
                z2=y[f'g{j}_c{2*stride}'].sum(axis=2)
                # raw, backward-compensated, backward drift, cross
                V=.5*z[:,0,0];V2=.5*z2[:,0,0];M=.5*z[:,1,0];A=.5*z[:,2,0]
                Richardson=2*V-V2
                estimate=2*(V2-V)/h
                lag1=z[:,0,1]/h
                cross=(V-M-A)*2/h
                pressure=estimate-((1-kappa*kappa)*a['nu2_lap']+a['residual']+a['viscous_cross']+a['force2'])
                exactimp=a['G']+(1-kappa)**2*a['nu2_lap']-(kappa*a['viscous_cross'])
                row=dict(tag=tag,factor=kappa,stride=stride,h=h,G=Gt,pressure=a['pressure'],exact=target,D=ref,
                    raw=V.mean(),raw_se=err(V),comp=M.mean(),comp_se=err(M),estimated_G=estimate.mean(),G_se=err(estimate),
                    lag1_G=lag1.mean(),lag1_se=err(lag1),G_from_debias=((V-M)*2/h).mean(),G_debias_se=err((V-M)*2/h),
                    pressure_est=pressure.mean(),pressure_se=err(pressure),predicted=target+.5*h*Gt,
                    adjusted=V.mean()-.5*h*Gt,extrapolated=Richardson.mean(),extrap_se=err(Richardson),
                    impulse_exact=exactimp,impulse=2*A.mean()/h,interference=cross.mean(),interference_exact=Gt-exactimp)
                allrows.append(row)
        y.close()
    write('audit_fields',comp);write('audit_sampling',allrows)
    for kappa in [0.,1.,2.]:
        for stride in [1,2,4,8]:
            rows=[r for r in allrows if re.fullmatch(r'w(27|94|mix10[1-8])',r['tag']) and r['factor']==kappa and r['stride']==stride]
            if not rows:continue
            def col(k):return np.array([r[k] for r in rows])
            q=dict(factor=kappa,stride=stride,h=rows[0]['h'],n=len(rows))
            for k in ('G','estimated_G','lag1_G','G_from_debias','pressure_est','pressure','impulse_exact','impulse','interference','interference_exact'):
                q[k]=col(k).mean()
            for k in ('G_se','lag1_se','G_debias_se','pressure_se'):
                q[k]=np.linalg.norm(col(k))/len(rows)
            for k in ('raw','predicted','adjusted','extrapolated','comp'):
                q[k]=np.mean(col(k)/col('D'))
                q[k+'_rms']=np.sqrt(np.mean((col(k)/col('D')-kappa)**2))
            for k in ('raw_se','extrap_se','comp_se'):q[k]=np.linalg.norm(col(k)/col('D'))/len(rows)
            summ.append(q)
            print(kappa,stride,*[round(q[k],5) for k in ('G','estimated_G','G_from_debias','lag1_G','G_debias_se','raw','predicted','adjusted','extrapolated','comp')])
    write('audit_cohort',summ)
if __name__=='__main__':analyze()
