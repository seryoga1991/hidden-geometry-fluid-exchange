"""Compare finite sign sectors at matched work delivered through one physical port."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
DATA = Path("generated/work_match")
sys.path.insert(0, str(PUBLIC))
from fluid41_kolmogorov import ForcedFlow
from fluid42_feedback import COUPLING, DRIVE, GAMMA, STIFFNESS, Contact, mode
sys.path.insert(0, str(PUBLIC / "history_records"))
from impulse_covariance import physical_start


def solve(flow, initial, contact_sign, drive, horizon, ordinary_multiplier=1.):
    dt = flow.step
    steps = round(horizon/dt)
    assert abs(steps*dt-horizon)<1e-12
    ring = Contact(contact_sign if contact_sign else -1, dt, hard=contact_sign==0)
    b = mode(flow)
    u = initial.copy()
    a = np.zeros_like(ring.c)
    h, p = flow.half_step, flow.propagator
    j, q = ring.rate_half, ring.rate_full
    cut = flow.transport_cutoffs
    weight = flow.weights
    body_force = ordinary_multiplier*flow.force
    def spectrum(field):
        return np.sum(abs(field)**2, axis=0)*weight
    def cumulative(density):
        return np.einsum("aijk,ijk->a", cut, density)
    def rhs(u, a):
        adv = flow.nonlinearity(u)
        U = flow.inner(b,u)
        y = float(ring.c @ a)
        force = COUPLING*y
        force_terms = body_force + force*b
        visc_density = flow.viscosity*flow.k2*spectrum(u)
        transfer = np.sum((u.conj()*adv).real,axis=0)*weight
        rates = np.r_[flow.inner(u,body_force), force*U, np.sum(visc_density),
                      drive*y, np.sum(ring.rate*a*a),
                      -cumulative(transfer), np.sum(visc_density)-cumulative(visc_density)]
        return adv+force_terms,ring.c*(drive-COUPLING*U),rates
    def probe(u,a):
        U = flow.inner(b,u)
        y = float(ring.c @ a)
        return [U, y, COUPLING*y*U]
    readouts=[probe(u,a)]
    work=0.
    for _ in range(steps):
        v1,a1,l1=rhs(u,a)
        v2,a2,l2=rhs(h*(u+dt*v1/2),j*(a+dt*a1/2))
        v3,a3,l3=rhs(h*u+dt*v2/2,j*a+dt*a2/2)
        v4,a4,l4=rhs(p*u+dt*h*v3,q*a+dt*j*a3)
        u=p*(u+dt*v1/6)+dt*(h*(v2+v3)/3+v4/6)
        a=q*(a+dt*a1/6)+dt*(j*(a2+a3)/3+a4/6)
        work+=dt*(l1+2*l2+2*l3+l4)/6
        readouts.append(probe(u,a))
    delta_density=(spectrum(u)-spectrum(initial))/2
    delta_energy=float(np.sum(delta_density))
    delta_high=delta_energy-cumulative(delta_density)
    nc=len(cut)
    integral_flux=work[5:5+nc]
    high_visc=work[5+nc:]
    shell_error=np.max(abs(integral_flux-high_visc-delta_high))
    residual=delta_energy-work[0]-work[1]+work[2]
    carrier_error=float(a@a/2)-work[3]+work[4]+work[1]
    assert max(abs(residual),abs(carrier_error),shell_error)<8e-5
    return dict(sign=contact_sign,drive=drive,ordinary_multiplier=ordinary_multiplier,
                ordinary_work=work[0],port_work=work[1],
                viscous_loss=work[2],reservoir_work=work[3],carrier_relaxation=work[4],
                flux=integral_flux.tolist(),upper_band_heat=high_visc.tolist(),
                upper_band_energy_change=delta_high.tolist(),readouts=readouts,
                energy_error=residual,carrier_error=carrier_error,shell_error=shell_error)


def match(seed, nu, grid, dt, horizon, output_dir):
    flow=ForcedFlow(grid,1/nu,dt)
    initial=physical_start(flow,seed)
    even=solve(flow,initial,1,DRIVE,horizon)
    odd=solve(flow,initial,-1,DRIVE,horizon)
    off=solve(flow,initial,0,0.,horizon)
    target=even["port_work"]
    preslope=COUPLING*even["readouts"][0][0]
    prior_drive=DRIVE
    prior_work=odd["port_work"]
    trial_drive=preslope+(DRIVE-preslope)*target/prior_work
    attempts=[]
    for _ in range(6):
        trial=solve(flow,initial,-1,trial_drive,horizon)
        trial_work=trial["port_work"]
        attempts.append([trial_drive,trial_work])
        if abs(trial_work-target)<max(1e-12,abs(target)*1e-7):
            break
        slope=(trial_work-prior_work)/(trial_drive-prior_drive)
        prior_work,prior_drive=trial_work,trial_drive
        trial_drive+=(target-trial_work)/slope
    else:
        raise RuntimeError(f"Did not match realized work in {seed}, {nu}")
    output=dict(seed=seed,nu=nu,grid=grid,dt=dt,horizon=horizon,
                cutoffs=flow.cutoffs.tolist(),attempts=attempts,even=even,odd=odd,
                odd_matched=trial,disabled=off)
    output_dir.mkdir(parents=True,exist_ok=True)
    filename=output_dir/f"{seed}_nu{nu:g}_n{grid}_dt{dt:g}.json"
    filename.write_text(json.dumps(output,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(filename.name, "drive",trial_drive,"relative W error",(trial_work-target)/target,
          "relative D difference",trial["viscous_loss"]/even["viscous_loss"]-1,
          "relative flux differences",np.array(trial["flux"])/even["flux"]-1,flush=True)


if __name__=="__main__":
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--seed",choices=("coarse","seed94"),default="coarse")
    arg.add_argument("--nu",type=float,nargs="+",default=[.025,.0125,.00625])
    arg.add_argument("--grid",type=int,default=48)
    arg.add_argument("--dt",type=float,default=.04)
    arg.add_argument("--horizon",type=float,default=.8)
    arg.add_argument("--output",type=Path,default=DATA)
    args=arg.parse_args()
    for nu in args.nu:
        match(args.seed,nu,args.grid,args.dt,args.horizon,args.output)
