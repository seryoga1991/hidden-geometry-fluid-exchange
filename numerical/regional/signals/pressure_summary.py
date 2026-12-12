"""Separate a high-band diagonal, its inner product with the full record,
and the change caused by omitting the same band in the record. The flow is unchanged.
"""
from pathlib import Path
import numpy as np
import csv,sys,json
DATA=Path(__file__).resolve().parent/'data'
LABELS=['inc','p4','p8','ph','res']
def report(folder=DATA):
    out=[]
    for f in sorted(folder.glob('pressure_*.json')):
        if f.stem.startswith('pressure_check_'):continue
        info=json.loads(f.read_text());cfg=info['config']
        with f.with_suffix('.csv').open(newline='') as h:
            r=list(csv.DictReader(h))[-1]
        Q=np.zeros((5,5))
        for i,k in enumerate(LABELS):
            for j,l in enumerate(LABELS[i:],i):
                Q[i,j]=Q[j,i]=float(r[k+'_'+l])
        eig=np.linalg.eigvalsh(Q)[0]
        D=float(r['D'])
        # Use the actual 4 by 4 principal block for the omission check.
        z=np.array([1.,1.,1.,0.,1.])
        nohigh=z@Q@z
        H=Q[3,3]
        L=Q[3].sum()
        assert eig>=-1e-11 and abs(Q.sum()-D)<1e-10
        assert abs(nohigh-(D+H-2*L))<1e-10
        q=dict(tag=cfg['tag'],nu=cfg['nu'],N=cfg['n'],M=cfg['m'],K=info['cut'],dt=cfg['dt'],
            T=cfg['T'],D=D,P=Q[1:4,1:4].sum(),R=Q[-1,-1],incoming=Q[0,0],cross=2*Q[0,1:4].sum(),
            H=H,L=L,without_high=nohigh,high_D=H/D,projection_D=L/D,omission_D=nohigh/D-1,
            without_high_nores=Q[:3,:3].sum(),omit_pressure_only=(Q[:3,:3].sum()/Q[:4,:4].sum()-1),
            high_cosine=L/np.sqrt(D*H),best_factor=((H-L)/H),minimum_D=(D-L*L/H)/D,
            R_D=Q[-1,-1]/D,closure=abs(Q.sum()-D),eigmin=eig)
        out.append(q)
    if not out:raise FileNotFoundError('Run the pressure-band experiments first.')
    with (folder/'band_summary.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=out[0]);writer.writeheader();writer.writerows(out)
    print('Records',len(out),'worst closure',max(q['closure'] for q in out))
    for group in ['windows','window_ref','visc_ref','visc_2','visc_9','tg64_fine']:
        x=[r for r in out if r['tag'].startswith(group)]
        if not x:continue
        def v(key):return np.array([r[key] for r in x])
        print(group,len(x),'omission excess (%)',*(round(100*y,5) for y in (v('omission_D').min(),v('omission_D').mean(),v('omission_D').max())),
            'excluding residual',*(round(y,6) for y in (v('omit_pressure_only').min(),v('omit_pressure_only').max())),
            'optimal factor',round(v('best_factor').min(),5),round(v('best_factor').max(),5))
    return out
if __name__=='__main__':report()
