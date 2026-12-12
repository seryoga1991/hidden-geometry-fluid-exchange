"""Both sheets accessible in both layouts. The split is the SAME before and after the twist."""
import sys
from loop_flow import simulate,SEEDS
def run(job):
    for seed in SEEDS:
        for h in [0,1]:
            for q in (1,2):
                run=dict(seed=seed,q=q,h=h)
                key=f'{seed}_{h}_{q}'
                if job=='power':simulate(f'equal_{key}',kind='split75',power=.24,**run)
                if job=='force':simulate(f'equalforce_{key}',kind='split75',**run)
                if seed not in SEEDS[:2]:continue
                if job=='mesh':
                    for label,par in [('N4',dict(N=4)),('N16',dict(N=16)),('N32',dict(N=32)),('dt',dict(dt=.01)),('b',dict(b=24)),
                            ('n',dict(n=64)),('all',dict(n=64,b=24,dt=.01,N=16))]:
                        simulate(f'equal{label}_{key}',kind='split75',power=.24,**par,**run)
                if job=='split':
                    for p in (25,50,51,55,60,90):
                        simulate(f'split{p}_{key}',kind=f'split{p}',power=.24,**run)
                if job=='small':
                    for p in (25,50,55,60,75,90):
                        simulate(f'ref{p}_{key}',kind=f'split{p}',power=.24,n=32,b=12,T=.4,**run)
if __name__=='__main__':
    for job in sys.argv[1:] or ['power','small','mesh','force','split']:run(job)
