"""Replay a small subset of the full integrations on freshly generated inputs.
This script reads the same cache as the full jobs. Run from a fresh checkout for a clean test.
"""
from pathlib import Path
import math,csv,json,sys
import numpy as np
base=Path(__file__).resolve().parent
ref=base.parents[1]/'reference'/'regional'
sys.path[:0]=[str(base/q) for q in ('cores','flow','signals')]
from inputs import snapshot
def loop():
    from loop_flow import simulate
    from loop_report import load
    target={}
    with (ref/'cores'/'traces.csv').open() as f:
        for x in csv.DictReader(f):
            if x['tag'].startswith('equal_27_0_'):target[x['tag']]=x
    for q in (1,2):
        tag=f'equal_27_0_{q}'
        simulate(tag,seed='27',q=q,h=0,kind='split75',power=.24)
        c,r=load(base/'cores'/'loop_data',tag)
        for k in ('I','work','heat','visc','E','Eloop'):
            err=abs(r[k][-1]-float(target[tag][k]))
            print(tag,k,'absolute difference',err)
            assert err<1e-6
def path():
    from tracer import run,clear
    from pressure_audit import run_audit
    from report import trial
    run('w27');clear();run_audit('w27');clear()
    refdata=json.loads((ref/'signals'/'runs.json').read_text())
    for stem,keys in [('tracer_w27',['E1','viscous','work']),('audit_w27',['D','G','pressure','residual'])]:
        got=json.loads((base/'signals'/'data'/(stem+'.json')).read_text())
        target=refdata[stem]
        if stem.startswith('audit'):got=got['integrals'];target=target['integrals']
        for k in keys:
            err=abs(got[k]-target[k]);print(stem,k,'absolute difference',err)
            assert err<1e-6
    def select(data):
        return {r['variable']:r for r in data if r['tag']=='w27' and r['view']=='all' and float(r['kappa'])==1 and int(r['stride'])==1}
    with (ref/'signals'/'path_summary.csv').open() as f:std=select(csv.DictReader(f))
    out=select(trial('w27')[0])
    for key in ('raw','comp'):
        for field in ('endpoint','quadratic','min_response','max_response'):
            err=abs(float(std[key][field])-out[key][field])
            print(key,field,'absolute difference',err)
            assert err<1e-6
if __name__=='__main__':
    snapshot('kol_27',16)
    for job in sys.argv[1:] or ['loop']:
        {'loop':loop,'path':path}[job]()
