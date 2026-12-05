"""Common-endpoint covariance of velocity, pressure, body and Ch42 contact impulses.

The four conditional means evolve on the same 3D dealiased Fourier grid as
the velocity. Their sum is the velocity. A second-moment budget audits each
entry of the independent Dirichlet-integral covariance estimate.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parent
sys.path.insert(0, str(ARCHIVE))
from fluid41_kolmogorov import ForcedFlow
from fluid42_feedback import Contact, COUPLING, DRIVE, advance, mode


def sum_fields(fields):
    total = fields[:3] + fields[3:6]
    total[0] += fields[6] + fields[7]
    return total


def expand(fields):
    shape = (4, 3) + fields.shape[1:]
    result = np.zeros(shape, dtype=fields.dtype)
    result[:2] = fields[:6].reshape((2,3) + fields.shape[1:])
    result[2:,0] = fields[6:]
    return result


def matrix(left, right, weight):
    """Rows/columns label complete 3-component vector payloads."""
    a = expand(left).reshape(4, -1)
    b = expand(right * weight).reshape(4, -1)
    return (a.conj() @ b.T).real


def physical_start(sim, label):
    old = ForcedFlow(48, 40, sim.step)
    with np.load(ARCHIVE/f"fluid41_kolm_{label}.npz") as archive:
        field = archive["final"] + old.base
    if sim.size == 48:
        return field
    start = np.zeros_like(sim.base)
    active = np.arange(-15, 16)
    indices = np.ix_(np.arange(3), active, active, np.arange(16))
    start[indices] = field[indices]
    return start


def run(label, nu, sector, n, dt, end, output):
    sim = ForcedFlow(n, 1/nu, dt)
    ring = Contact(-1 if sector != "even" else 1, dt, hard=sector == "none")
    b = mode(sim)
    u0 = physical_start(sim, label)
    start = np.zeros((8,) + sim.k2.shape, dtype=complex)
    start[:3] = u0
    fields = start.copy()
    carrier = np.zeros_like(ring.c)
    gridweight = sim.weights * sim.k2*nu
    mask = np.max(abs(sim.k), axis=0) > n/4
    base_energy = sim.inner(u0, u0)/2
    start_moments = matrix(start,start,sim.weights)
    ref_errors = {}
    integrated = np.zeros((2,4,4))
    reference_work = np.zeros(2)
    numerical_tail = 0.
    checks = []
    signal = []

    def rhs(z, a, audit=False):
        u = sum_fields(z)
        vz = sim.physical(z)
        v = sum_fields(vz)
        adv = np.zeros_like(z)
        for j in range(3):
            adv -= 1j*sim.k[j]*sim.transform(vz*v[j])
        adv *= sim.keep
        bare = sum_fields(adv)
        pressure_force = -sim.k * (np.sum(sim.k*bare, axis=0)*sim.inv_k2)
        if audit:
            error = np.max(abs(bare+pressure_force-sim.nonlinearity(u)))
            assert error < 1e-11
            ref_errors["rotational_advective_pressure_projection"] = float(error)
        port = COUPLING * float(ring.c @ a)
        src = np.zeros_like(z)
        src[3:6] = pressure_force
        src[6] = sim.force[0]
        src[7] = port*b[0]
        velocity_readout = sim.inner(b, u)
        drive = ring.c*(DRIVE - COUPLING*velocity_readout)
        raw = matrix(src, z, sim.weights)
        ledgers = np.stack((matrix(z, z, gridweight), raw+raw.T))
        work = np.array([sim.inner(u, sim.force), port*velocity_readout])
        return adv+src, drive, ledgers, work

    steps = round(end/dt)
    assert abs(steps*dt-end)<1e-10
    for step in range(steps):
        h, p = sim.half_step, sim.propagator
        j, q = ring.rate_half, ring.rate_full
        one, a1, g1, w1 = rhs(fields,carrier,audit=step==0)
        two, a2, g2, w2 = rhs(h*(fields+dt*one/2),j*(carrier+dt*a1/2))
        three,a3, g3, w3 = rhs(h*fields+dt*two/2,j*carrier+dt*a2/2)
        four,a4, g4, w4 = rhs(p*fields+dt*h*three, q*carrier+dt*j*a3)
        fields = p*(fields+dt*one/6)+dt*(h*(two+three)/3+four/6)
        carrier = q*(carrier+dt*a1/6)+dt*(j*(a2+a3)/3+a4/6)
        integrated += dt*(g1+2*g2+2*g3+g4)/6
        reference_work += dt*(w1+2*w2+2*w3+w4)/6
        u = sum_fields(fields)
        true_heat = sim.inner(u,nu*sim.k2*u)
        numerical_tail = max(numerical_tail,sim.inner(u,nu*sim.k2*u*mask)/true_heat)
        if step == 0:
            first, first_carrier, _ = advance(sim,ring,b,u0-sim.base,np.zeros_like(carrier))
            ref_errors["first_step_original_velocity_linf"] = float(np.max(abs(u-sim.base-first)))
            ref_errors["first_step_original_carrier_linf"] = float(np.max(abs(carrier-first_carrier),initial=0))
        if step+1 in (steps//2, steps):
            gram = integrated[0]
            raw = (start_moments+integrated[1]-matrix(fields,fields,sim.weights))/2
            d = float(gram.sum())
            energy_drop = base_energy - sim.inner(u,u)/2 + reference_work.sum()
            signal.append(dict(t=(step+1)*dt, contact_amplitude=COUPLING*float(ring.c@carrier),
                               gram=gram.tolist(),raw=raw.tolist(), loss=d, energy_budget_loss=energy_drop,
                               max_pair_audit_error=float(np.max(abs(raw-gram))),
                               work_ordinary=float(reference_work[0]),work_contact=float(reference_work[1])))
            checks.append(abs(energy_drop-d))
    assert max(checks)<8e-5 and signal[-1]["max_pair_audit_error"] < 8e-5
    assert np.linalg.eigvalsh(integrated[0]).min() > -1e-13
    out=dict(seed=27 if label=="coarse" else 94,nu=nu,n=n,dt=dt,sector=sector,
             time=end,entry_order=["upstream","pressure","body","contact"],
             integrals=signal,checks=ref_errors,
             max_viscous_tail_fraction=numerical_tail,
             initial_energy=base_energy,initial_carrier=0)
    name=f"{label}_{sector}_n{n}_nu{nu:g}_dt{dt:g}_T{end:g}.json"
    (output/name).write_text(json.dumps(out,indent=2,allow_nan=False)+"\n",encoding="utf8")
    gram=integrated[0]
    print(name,"loss",gram.sum(),"diagonals",np.diag(gram),"pressure_contact",2*gram[1,3],
          "total_contact",2*gram[:,3].sum()-gram[3,3],flush=True)


def full_scan(output):
    """Run the 18 standard continuations, 4 refinements, and 4 onset runs."""
    for seed in ("coarse", "seed94"):
        for nu in (.025, .0125, .00625):
            for sector in ("none", "even", "odd"):
                run(seed,nu,sector,48,.04,.8,output)
        for grid in (48,64):
            run(seed,.00625,"even",grid,.02,.8,output)
    for sector in ("even","odd"):
        for step, horizon in ((.002,.04),(.00025,.005)):
            run("coarse",.025,sector,48,step,horizon,output)


if __name__=="__main__":
    arg=argparse.ArgumentParser()
    arg.add_argument("--seed", choices=("coarse","seed94"),default="coarse")
    arg.add_argument("--nu",type=float,default=.025)
    arg.add_argument("--sectors",nargs="+",choices=("even","odd","none"),default=["even"])
    arg.add_argument("--n",type=int,default=48)
    arg.add_argument("--dt",type=float,default=.04)
    arg.add_argument("--end",type=float,default=.8)
    arg.add_argument("--full",action="store_true",help="Reproduce all 26 reference continuations.")
    arg.add_argument("--output",type=Path,default=Path("generated/history_records/3d"),help="Directory for the generated JSON.")
    args=arg.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    if args.full:
        full_scan(args.output)
    else:
        for sec in args.sectors:
            run(args.seed,args.nu,sec,args.n,args.dt,args.end,args.output)
