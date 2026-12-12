"""Recreate the ten unladen preparations at t=16 from the two included restarts
and eight freshly seeded Fourier fields. The next steps read only these t=16 fields.
"""
from pathlib import Path
import numpy as np
import sys,hashlib,time,argparse
from solver import CPU,GPU,geometry,restart,resize,density,dot
HERE=Path(__file__).resolve().parent
SCRATCH=HERE.parents[2]/'tmp'/'evolution_states'
SEEDS=['27','94']+[f'mix{x}' for x in range(101,109)]
def snapshot(tag,t):
    f=SCRATCH/tag/f'{round(10*t):05}.npz'
    with np.load(f,allow_pickle=False) as ar:
        assert abs(float(ar['t'])-t)<1e-10
        return resize(ar['u'],int(ar['n']))
def prepare(seed,backend):
    t0=time.monotonic()
    n=80
    file=SCRATCH/('kol_'+seed)/'00160.npz'
    if not file.exists():
        if seed.startswith('mix'):
            u=restart('shear',n)+.65*restart('iso'+seed[3:],n)
        else:
            u=restart(seed,n)
        solver=backend(u,.0125,1,4,.24)
        for i in range(1600):
            solver.advance(.01,[0.,0.,0.])
        v=solver.state()
        assert np.isfinite(v).all()
        file.parent.mkdir(parents=True,exist_ok=True)
        np.savez(file,u=resize(v,2*((n-1)//3+1)),t=16.,n=n,q=1.)
    a=snapshot('kol_'+seed,16)
    k,k2,keep,w=geometry(n)
    assert np.max(abs(dot(k,a)))<1e-10 and np.max(abs(a[:,~keep]))<1e-12
    e=density(a)*w
    print(seed,round(time.monotonic()-t0,1),'sec, E, dissipation, SHA-256',
          (e.sum()/2).item(),(.0125*(k2*e).sum()).item(),
          hashlib.sha256(a.astype('<c16').tobytes()).hexdigest(),flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--cpu',action='store_true',help='Use NumPy for preparation instead of CuPy')
    parser.add_argument('seeds',nargs='*')
    args=parser.parse_args()
    for seed in args.seeds or SEEDS:
        if seed not in SEEDS:raise ValueError(seed)
        prepare(seed,CPU if args.cpu else GPU)
