"""Read the paired records, audit them and form differences before averaging over starts.
No reference outputs are read when run with the default input directory.
"""
import argparse,csv,json
from pathlib import Path
import numpy as np
from loop_linear import OUT, shear
SEEDS=['27','94']+[f'mix{x}' for x in range(101,109)]
MESH=['N4','N16','N32','dt','b','n','all']
CONTROLS=['Dslow','Dfast','Dvery','both','less','more']
SPLITS=[25,50,51,55,60,90]
KEEP='I work drive2 heat contact internal E Eloop visc high_visc high_reaction Ehigh reaction'.split()
def save(out,name,rows):
    if not rows:return
    out.mkdir(exist_ok=True,parents=True)
    with (out/(name+'.csv')).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

def load(folder,tag):
    a=json.loads((folder/(tag+'.json')).read_text())
    c=a['config']
    r=np.atleast_1d(np.genfromtxt(folder/(tag+'.csv'),names=True,delimiter=','))
    assert c['tag']==tag and np.all(np.diff(r['t'])>0) and r['t'][0]==0 and r['t'][-1]==c['T']
    assert np.isfinite(r.view(float)).all()
    # Check integrated transfer independently against the measured change of high-mode energy.
    alt=r['Ehigh']-r['Ehigh'][0]+r['high_visc']-r['high_work']-r['high_reaction']
    assert np.max(abs(alt-r['I']-r['high_balance']))<1e-12
    tot=r['E']+r['Eloop']-r['E'][0]-r['Eloop'][0]+r['visc']+r['heat']-r['work']
    assert np.max(abs(tot-r['balance']))<1e-12
    assert np.max(abs(r['heat']-r['contact']-r['internal']))<1e-12
    for field in ('balance','fluid_balance','high_balance','momentum'):
        assert abs(np.max(abs(r[field]))-a['errors'][field])<1e-13
    if c['power']>0:assert np.max(abs(r['W']-c['power']))+np.max(abs(r['work']-c['power']*r['t']))<1e-11
    return c,r

def shear_checks(folder):
    table=[]
    for f in sorted(folder.glob('c_q*_h*_n*_b*_*.json')):
        c,r=load(folder,f.stem)
        n=c['n']
        assert n==c['b']
        j=np.exp(-c['sigma']**2/2)
        # Exact response on a half-site shifted cubic spline sampling mesh.
        jn=j*(23*np.cos(np.pi/n)+np.cos(3*np.pi/n))/(24*np.sinc(1/n)**4)
        errs=[]
        for jk in (j,jn):
            ref=shear(c['N'],c['q'],r['t'],M=c['M'],c=c['c'],D=c['D'],nu=c['nu'],j=jk,follow=bool(c['h']))
            errs.append(np.max(abs(ref-r['amp'])))
        table.append(dict(q=c['q'],h=c['h'],n=n,dt=c['dt'],j=jn,error=errs[0],mesh_error=errs[1],
                        leakage=np.max(abs(r['extra_energy']))))
    return table

def pairs(folder,req):
    wanted=['equal'] if req!='none' else []
    if req=='full':
        wanted+=['flow','power','rigid','equalforce']+[a+b for a in ('grid','equal') for b in MESH]+['ctl'+a for a in CONTROLS]+['split'+str(p) for p in SPLITS]+['ref'+str(p) for p in (25,50,55,60,75,90)]
    ids=set(t.stem[:-2] for t in folder.glob('*_*_*_1.json') if not t.name.startswith(('c_','test_')))
    for group in wanted:
        seeds=SEEDS if group in ('flow','power','rigid','equal','equalforce') else SEEDS[:2]
        for s in seeds:
            for h in (0,1):
                key=f'{group}_{s}_{h}'
                if key not in ids or not (folder/(key+'_2.json')).exists():raise ValueError('missing pair '+key)
    table=[];curve=[]
    for key in sorted(ids):
        if not (folder/(key+'_2.json')).exists():continue
        g,s,h=key.split('_')
        e,u=load(folder,key+'_1');o,v=load(folder,key+'_2')
        assert {k:y for k,y in e.items() if k not in ('q','tag')}=={k:y for k,y in o.items() if k not in ('q','tag')}
        assert e['q']==1 and o['q']==2 and e['seed']==s and int(h)==e['h']
        assert np.array_equal(u['t'],v['t']) and abs(u['E'][0]-v['E'][0])<1e-13
        meta=dict(group=g,seed=s,h=int(h),fluid_n=e['n'],sites_b=e['b'],stations_N=e['N'],dt=e['dt'],T=e['T'],power=e['power'],kind=e['kind'])
        a=dict(**meta)
        for k in KEEP:
            a['even_'+k]=u[k][-1];a['odd_'+k]=v[k][-1];a['delta_'+k]=u[k][-1]-v[k][-1]
        a['relative']=a['delta_I']/v['I'][-1]
        for k in ['momentum','balance','fluid_balance','high_balance','cfl']:
            a[k]=max(np.max(abs(r[k])) for r in (u,v))
        a['max_gap']=max(np.max(abs(u[k]-v[k])) for k in KEEP)
        a['last_dF']=u['F'][-1]-v['F'][-1]
        a['max_dW']=np.max(abs(u['W']-v['W']))
        a['end_dI_alt']=a['delta_Ehigh']+a['delta_high_visc']-a['delta_high_reaction']-(u['high_work'][-1]-v['high_work'][-1])
        table.append(a)
        if g=='equal':
            for i,t in enumerate(u['t']):
                curve.append(dict(seed=s,h=h,t=t,even=u['I'][i],odd=v['I'][i],delta=u['I'][i]-v['I'][i],
                    dF=u['F'][i]-v['F'][i],heat=u['heat'][i]-v['heat'][i],visc=u['visc'][i]-v['visc'][i]))
    return table,curve

def summarize(table):
    a=[]
    for g,h in sorted(set((r['group'],r['h']) for r in table)):
        q=[r for r in table if r['group']==g and r['h']==h]
        x=lambda k:np.array([r[k] for r in q])
        y=x('relative')
        row=dict(group=g,h=h,pairs=len(q),min=y.min(),mean=y.mean(),max=y.max(),positive=np.sum(y>0.),
                 ratio_of_means=x('delta_I').mean()/x('odd_I').mean())
        for k in KEEP+['last_dF']:
            for key in ([k] if k=='last_dF' else [i+'_'+k for i in ('even','odd','delta')]):
                row[key]=x(key).mean()
        for k in ['momentum','balance','fluid_balance','high_balance','cfl','max_gap','max_dW']:row[k]=x(k).max()
        a.append(row)
    return a
def sensitivity(table):
    results=[]
    for r in table:
        g=r['group']
        if g.startswith(('equal','split','grid','ctl')):
            ref='flow' if g.startswith(('grid','ctl')) else 'equal'
            if g in (ref,'equalforce'):continue
            base=next((x for x in table if x['group']==ref and x['h']==r['h'] and x['seed']==r['seed']),None)
            if not base:continue
            results.append(dict(group=g,ref=ref,seed=r['seed'],h=r['h'],difference=r['delta_I'],relative=r['relative'],
                ref_diff=base['delta_I'],ref_relative=base['relative'],change_pp=(r['relative']-base['relative'])*100,
                change_even=(r['even_I']/base['even_I']-1)*100,change_odd=(r['odd_I']/base['odd_I']-1)*100,
                comparison_energy_error=abs(r['end_dI_alt']-r['delta_I'])))
    return results

def main(folder,out,req):
    tests=shear_checks(folder)
    table,curve=pairs(folder,req)
    groups=summarize(table)
    save(out,'shear_summary',tests);save(out,'paired',table);save(out,'paired_aggregate',groups)
    save(out,'paired_curves',curve);save(out,'paired_controls',sensitivity(table))
    if tests:
        for dt in [.04,.02,.01]:
            a=[r for r in tests if r['dt']==dt and r['n']==12]
            print('n=12 shear',dt,*[max(t[k] for t in a) for k in ['error','mesh_error','leakage']])
    for r in groups:
        if r['group'] in ('equal','equalforce','flow','power','rigid','equalall','split50'):
            print(r['group'],r['h'],r['pairs'],*[float('%.7g'%r[k]) for k in ['min','mean','max','even_I','odd_I','balance','high_balance','max_gap']])
    print('pairs read',len(table))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--input',type=Path,default=OUT);p.add_argument('--output',type=Path,default=OUT)
    p.add_argument('--require',choices=['full','primary','none'],default='primary')
    cfg=p.parse_args()
    main(cfg.input,cfg.output,cfg.require)
