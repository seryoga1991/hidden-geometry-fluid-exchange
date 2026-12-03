"""Linearized Navier--Stokes about the evolving exact contact-only shear."""

import argparse
import json
from pathlib import Path

import numpy as np

from fluid42_feedback import Contact, ForcedFlow
from fluid42_onset import first_departure, shear_reference


ROOT = Path(__file__).parent


def tangent_run(seed, dt, size, amplitude, final):
    flow = ForcedFlow(size,40.,dt,4)
    state = flow.seed_field(seed)*amplitude
    xs = np.flatnonzero(abs(flow.k[0,:,0,0])<=4)
    zs = np.arange(5)
    packed = np.ix_(np.arange(3),xs,np.arange(size),zs)
    k = flow.k[packed]
    keep = flow.keep[np.ix_(xs,np.arange(size),zs)]
    sq = np.sum(k**2,axis=0)
    inv = np.divide(1.,sq,out=np.zeros_like(sq),where=sq>0)
    propagator = np.exp(-dt*flow.viscosity*sq)
    half_step = np.sqrt(propagator)
    wx = k[0]
    shape = k.shape
    weights = np.array([1.,2.,2.,2.,2.])[None,None,:]
    span_mask = k[2]!=0
    cross_mask = span_mask | (k[0]!=0)
    steps = round(final/dt)
    times = dt*np.arange(steps+1)
    half_times = dt/2*np.arange(2*steps+1)
    branches = {}
    for name, ring in (
        ("ns",Contact(-1,dt,hard=True)), ("even",Contact(1,dt)), ("odd",Contact(-1,dt)),
    ):
        U = shear_reference(flow,ring,half_times)[0]
        v = state[packed].copy()
        span, cross = np.zeros_like(times), np.zeros_like(times)

        def rhs(perturbation, sample):
            force = np.zeros(shape,dtype=complex)
            for shift, scale in ((4,40./32),(-4,40./32),(3,sample/np.sqrt(2)),(-3,sample/np.sqrt(2))):
                other = np.roll(perturbation,shift,axis=2)
                force += (-1j*scale)*wx*other
                force[0] += (-1j*scale*shift)*other[1]
            force *= keep
            return force-k*np.sum(k*force,axis=0)*inv

        for i in range(steps+1):
            density = weights*np.sum(np.abs(v)**2,axis=0)
            span[i] = np.sqrt(np.sum(density[span_mask]))
            cross[i] = np.sqrt(np.sum(density[cross_mask]))
            if i==steps:
                break
            a = rhs(v,U[2*i])
            b = rhs(half_step*(v+dt*a/2),U[2*i+1])
            c = rhs(half_step*v+dt*b/2,U[2*i+1])
            d = rhs(propagator*v+dt*half_step*c,U[2*i+2])
            v = propagator*(v+dt*a/6)+dt*(half_step*(b+c)/3+d/6)
        branches[name] = {
            "first_spanwise_crossing":first_departure(span,times),
            "first_crossplane_crossing":first_departure(cross,times),
            "spanwise_curve":span.tolist(), "crossplane_curve":cross.tolist(),
        }
    return {"size":size,"dt":dt,"seed":seed,"time_grid":times.tolist(),"branches":branches}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size",type=int,default=32)
    parser.add_argument("--step",type=float,default=.02)
    parser.add_argument("--time",type=float,default=8.)
    parser.add_argument("--label")
    args = parser.parse_args()
    results = [tangent_run(s,args.step,args.size,2e-4,args.time) for s in (27,94)]
    suffix = f"_{args.label}" if args.label else ""
    (ROOT/f"fluid42_onset_linear{suffix}.json").write_text(
        json.dumps(results,indent=2)+"\n",encoding="utf-8")
    for row in results:
        print(row["seed"], {k:v["first_spanwise_crossing"] for k,v in row["branches"].items()})
