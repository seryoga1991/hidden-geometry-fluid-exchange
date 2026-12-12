"""Independent, offline checks of the response equations and published tables.
Use normal Python mode. No GPU, C++ compiler, network or stored velocities required.
"""
from pathlib import Path
from fractions import Fraction
from statistics import mean
import csv,hashlib,sys,json,math
from collections import defaultdict
import numpy as np
from figures import rows,make
if not __debug__:raise SystemExit('Run without -O to retain validation assertions.')
base=Path(__file__).resolve().parent
ref=base.parents[1]/'reference'/'regional'
sys.path.insert(0,str(base/'signals'))
import contrast as model
from escape import energy,loop
def exact_moments():
    # N>=3, M=1/4, c=1/2, c+=(3/8), c-=(1/8), D=1.
    # Work with twice A, an exact integer matrix even at odd N.
    for N in range(3,19):
        matrices=[]
        for q in [1,2]:
            H,m=model.matrix(q=q,N=N)
            z=np.rint(-2*H).astype(int).astype(object)
            assert np.max(abs(np.asarray(z,dtype=float)+2*H))<1e-10
            matrices.append(z)
        v=[np.ones(2*N,dtype=object) for _ in range(2)]
        for k in range(1,N+3):
            v=[a@x for a,x in zip(matrices,v)]
            val=Fraction(sum(v[0])-sum(v[1]),4*N*2**k)
            expected=0 if k<N+2 else Fraction(N,2)*N**(2*N)
            assert val==expected,(N,k,val,expected)
    print('Exact first nonzero derivative of B, N=3 through 18, passed.')
def schemes():
    exact_moments()
    assert abs(model.Z()-0.05045204602945)<1e-11
    t=np.geomspace(.05,15.,25)
    assert np.min(model.B(t))>0.
    assert np.max(abs(model.B(t,p=.5)))<1.e-12
    s=np.geomspace(.05,250.,120)
    assert np.max(abs(model.admittance(s,2)-model.admittance(s,1)-model.predicted(s)))<1e-12
    assert abs(model.fgn(.5,2)-model.fgn(.5,1))<5e-14
    delta=np.random.default_rng(974).normal(size=(9,3))
    cov=model.autocorr(delta[None])
    for q in [1,2]:
        for linear in (False,True):
            pred=(model.costmatrix(len(cov),[.18],q,linear)@cov)[0]
            assert abs(model.direct(delta,.18,q,linear)-pred)<1e-10
    x=np.arange(-24.,23.,.025)
    C=(model.costmatrix(len(cov),np.exp(x),2)-model.costmatrix(len(cov),np.exp(x),1))@cov
    rec=.5*np.linalg.norm(delta.sum(axis=0))**2+model.integrate.simpson(C,x=x)/model.Z()
    assert abs(rec-.5*np.sum(delta*delta))<1e-9
    for a in [4.,64.,65536.]:
        assert abs(energy(0.,a))<1e-10
        x=np.linspace(-30.,42.,6401)
        C=loop(a,np.exp(x),2)-loop(a,np.exp(x),1)
        assert abs(model.integrate.simpson(C,x=x)/model.Z()-.25)<1e-10
    print('Resolvent, equal contacts, heat, log integral and fixed-speed failure passed.')
def coupled():
    table=defaultdict(list)
    for r in rows(ref/'cores','traces'):
        name=r.pop('tag')
        table[name].append({k:float(v) for k,v in r.items()})
    meta=json.loads((ref/'cores'/'runs.json').read_text(encoding='utf8'))
    assert set(meta)==set(table) and len(meta)==482
    expected_groups={
        **{g:20 for g in ('flow','power','rigid','equal','equalforce')},
        **{a+b:4 for a in ('grid','equal') for b in ('N4','N16','N32','dt','b','n','all')},
        **{'ctl'+b:4 for b in ('Dslow','Dfast','Dvery','both','less','more')},
        **{'split'+str(p):4 for p in (25,50,51,55,60,90)},
        **{'ref'+str(p):4 for p in (25,50,55,60,75,90)}
    }
    for tag,run in table.items():
        a=run[0];cfg=meta[tag]['config']
        assert a['t']==0 and run[-1]['t']==cfg['T'] and cfg['tag']==tag
        assert all(y['t']>x['t'] for x,y in zip(run,run[1:]))
        for field in ('balance','fluid_balance','high_balance','momentum'):
            assert abs(max(abs(x[field]) for x in run)-meta[tag]['errors'][field])<1e-13
        for z in run:
            assert abs(z['E']+z['Eloop']-a['E']-a['Eloop']+z['visc']+z['heat']-z['work']-z['balance'])<1e-12
            assert abs(z['Ehigh']-a['Ehigh']+z['high_visc']-z['high_reaction']-z['high_work']-z['I']-z['high_balance'])<1e-12
            assert abs(z['heat']-z['contact']-z['internal'])<1e-12
            if cfg['power']>0:assert abs(z['work']-cfg['power']*z['t'])<1e-11
            if tag.startswith('equal_'):
                assert abs(z['momentum'])<1e-13 and abs(z['balance'])<1.4e-7 and abs(z['high_balance'])<1.35e-7
    out=[[],[]];groups=defaultdict(int);seen=set()
    for r in rows(ref/'cores','paired'):
        key='_'.join([r['group'],r['seed'],r['h']])
        assert key not in seen
        seen.add(key);groups[r['group']]+=1
        configs=[meta[key+'_'+b]['config'] for b in ('1','2')]
        assert [x['q'] for x in configs]==[1,2]
        assert all(configs[0][k]==configs[1][k] for k in configs[0] if k not in ('q','tag'))
        u,v=(table[key+'_'+b][-1] for b in ('1','2'))
        assert abs(float(r['relative'])-(u['I']-v['I'])/v['I'])<1.e-13
        assert abs(float(r['delta_I'])-u['I']+v['I'])<1.e-13
        if r['group']=='equal':
            out[int(r['h'])].append(float(r['relative'])*100)
            assert abs(float(r['delta_I'])-float(r['end_dI_alt']))<1.4e-9
        if r['group'] in ('split50','ref50','ctlboth'):
            assert float(r['max_gap'])<1e-11
            for u0,v0 in zip(table[key+'_1'],table[key+'_2']):
                assert max(abs(u0[k]-v0[k]) for k in ('I','work','E','Eloop','heat','visc','reaction'))<1e-11
        if r['group']=='split25':
            for q in (1,2):
                same='equal_'+r['seed']+'_'+r['h']+'_'+str(q)
                for u0,v0 in zip(table[key+'_'+str(q)],table[same]):
                    assert max(abs(u0[k]-v0[k]) for k in ('I','work','E','Eloop','heat','visc','reaction'))<1e-11
    assert dict(groups)==expected_groups and len(seen)==228
    for r in rows(ref/'cores','paired_curves'):
        key='equal_'+r['seed']+'_'+r['h']
        i=round(10*float(r['t']))
        for tag,col in [('_1','even'),('_2','odd')]:
            assert abs(table[key+tag][i]['I']-float(r[col]))<1e-13
        assert abs(float(r['delta'])-float(r['even'])+float(r['odd']))<1e-13
    refined=[]
    for r in rows(ref/'cores','paired_controls'):
        if r['group']=='equalall':
            assert float(r['relative'])>0
            refined.append(abs(float(r['change_pp'])))
    assert len(refined)==4
    print('Largest joint refinement change (percentage points)',max(refined))
    data={(r['group'],r['seed'],r['h']):float(r['relative']) for r in rows(ref/'cores','paired')}
    ratios=[]
    for seed in ('27','94'):
        for h in ('0','1'):
            vals=[data[g,seed,h] for g in ('split50','split51','split55','split60','equal','split90')]
            assert all(b>a for a,b in zip(vals,vals[1:]))
            ratios.append(vals[2]/vals[1])
    assert 25.04<min(ratios)<=max(ratios)<25.07
    print('Near-symmetry ratios',min(ratios),max(ratios))
    for v,refval in zip(out,[1.199592,.354906]):
        assert len(v)==10 and min(v)>0 and abs(mean(v)-refval)<2e-6
        print('Paired changes (%), mean and range',mean(v),min(v),max(v))
    print(len(table),'material histories, balances and pairings passed.')
def samples():
    d=ref/'signals'
    fields={r['tag']:r for r in rows(d,'audit_fields')}
    cohort=[r for r in rows(d,'audit_sampling') if r['stride']=='1' and float(r['factor'])==1 and r['tag'].startswith('w')]
    assert len(cohort)==10
    bias=[];adjusted=[];expected=[]
    for r in cohort:
        f=fields[r['tag']]
        g=sum(float(f[k]) for k in ('pressure','force2','viscous_cross','residual'))
        assert abs(g-float(r['G']))<1e-12
        raw=float(r['raw']);D=float(r['D']);h=float(r['h'])
        bias.append(raw/D-1);expected.append(h*g/(2*D))
        adjusted.append(bias[-1]-expected[-1])
    assert abs(mean(bias)-.0360454013)<1e-9 and abs(mean(expected)-.0353047852)<1e-9
    assert abs(np.linalg.norm(adjusted)/math.sqrt(10)-.006819653)<1e-9
    print('Raw / predicted / adjusted mean bias (%)',*(100*mean(a) for a in (bias,expected,adjusted)))
    for i,peak in [(1,.053252),(2,.043304)]:
        r=[x for x in rows(d,f'lab{i}_curves') if x['kind']=='record' and x['frames']=='64' and x['stride']=='1']
        a=max(r,key=lambda x:float(x['difference']))
        assert float(a['lag_frames'])==4 and abs(float(a['relative'])-peak)<1e-6
    print('Laboratory curve maxima passed.')
    names=['inc','p4','p8','ph','res']
    finals={r['tag']:r for r in rows(d,'band_times') if float(r['t'])==1.}
    out=[]
    assert len(finals)==28
    for z in rows(d,'band_summary'):
        s=finals[z['tag']]
        G=np.zeros((5,5))
        for i,k in enumerate(names):
            for j in range(i,len(names)):
                G[j,i]=G[i,j]=float(s[k+'_'+names[j]])
        assert np.linalg.eigvalsh(G).min()>-1e-11
        assert abs(G.sum()-float(s['D']))<1e-11
        v=np.array([1.,1.,1.,0.,1.])
        excess=v@G@v/G.sum()-1
        assert abs(excess-float(z['omission_D']))<1e-11
        assert abs(excess*G.sum()-(G[3,3]-2*sum(G[3])))<1e-12
        if z['tag'].startswith('windows_'):out.append(excess)
    assert len(out)==10 and min(out)>0 and abs(mean(out)-.0967875)<1e-7
    print('High-pressure omission (%), mean and range',*(100*v for v in [mean(out),min(out),max(out)]))
def starts():
    sys.path.insert(0,str(base/'flow'))
    from inputs import snapshot
    from solver import geometry,density
    k,k2,keep,w=geometry(80)
    for r in rows(ref,'preparations'):
        s=r['seed'];a=snapshot('kol_'+s,16);e=w*density(a)
        sha=hashlib.sha256(a.astype('<c16').tobytes()).hexdigest()
        err=max(abs(e.sum()/2-float(r['energy'])),abs(.0125*(k2*e).sum()-float(r['dissipation'])))
        print('Preparation',s,'bitwise match',sha==r['sha256_float64_complex_le'],'E,D discrepancy',err)
        assert err<1e-6
if __name__=='__main__':
    manifest=(ref/'SHA256SUMS').read_text().splitlines()
    for line in manifest:
        want,rel=line.split('  ',1)
        assert hashlib.sha256((ref/rel).read_bytes()).hexdigest()==want,rel
    print('Verified',len(manifest),'published data files.')
    schemes();coupled();samples()
    tex=(base.parents[1]/'paper.tex').read_text(encoding='utf8')
    for key,panel in make(ref).items():assert panel in tex,('Figure source differs',key)
    print('All three generated figure sources match the paper.')
    if '--starts' in sys.argv:starts()
