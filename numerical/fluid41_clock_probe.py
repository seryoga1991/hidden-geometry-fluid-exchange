"""Reset a reciprocal hidden amplitude on a fully 3D flow checkpoint."""

import argparse
import json
from pathlib import Path

import numpy as np

from fluid41_kolmogorov import ForcedFlow


ROOT = Path(__file__).resolve().parent
COUPLING = .25
RETENTION = .5
LENGTH = .32
HALF_WIDTH = .25


def mode(flow):
    profile = np.zeros_like(flow.base)
    profile[0, 0, (3, -3), 0] = 1/np.sqrt(2)
    assert abs(flow.inner(profile, profile)-1.) < 1e-14
    return profile


def step(flow, w, amplitude, profile):
    dt, h, p = flow.step, flow.half_step, flow.propagator

    def rhs(state, carrier):
        coeff = flow.base + state
        return (flow.nonlinearity(coeff) + COUPLING*carrier*profile,
                -COUPLING*flow.inner(profile, coeff))

    a, ja = rhs(w, amplitude)
    b, jb = rhs(h*(w+dt*a/2), amplitude+dt*ja/2)
    c, jc = rhs(h*w+dt*b/2, amplitude+dt*jb/2)
    d, jd = rhs(p*w+dt*h*c, amplitude+dt*jc)
    return (p*(w+dt*a/6)+dt*(h*(b+c)/3+d/6),
            amplitude+dt*(ja+2*jb+2*jc+jd)/6)


def circulation(flow, u):
    # A fixed xy square near y=pi/6 in the measured chart, via Stokes' theorem.
    filt = np.exp(-LENGTH**2*flow.k2/2)
    window = (2*HALF_WIDTH)**2 * np.sinc(flow.k[0]*HALF_WIDTH/np.pi) * np.sinc(
        flow.k[1]*HALF_WIDTH/np.pi)
    shift = np.exp(1j*flow.k[1]*np.pi/6)
    omega_z = 1j*(flow.k[0]*u[1]-flow.k[1]*u[0])
    return float(np.sum(flow.weights*(shift*window*filt*omega_z).real))


def power(flow, w):
    u = flow.base + w
    return flow.inner(u,flow.force) - flow.viscosity*flow.inner(u,flow.k2*u)


def energy(flow, w, amplitude):
    u = flow.base + w
    return .5*(flow.inner(u,u)+amplitude**2)


def main(case):
    path = ROOT / f"fluid41_kolm_{case}"
    ref = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    with np.load(path.with_suffix(".npz")) as stored:
        w = stored["final"]
    results = []
    for dt in (.020, .010, .005, .0025):
        f = ForcedFlow(ref["size"], ref["reynolds"], dt, ref["forcing_wave"])
        profile = mode(f)
        analytic = COUPLING*(RETENTION-1)*circulation(f,profile)
        physical_rate = f.nonlinearity(f.base+w)+f.force-f.viscosity*f.k2*(f.base+w)
        baseline = circulation(f,physical_rate)
        curves = [step(f,w,start,profile) for start in (1., RETENTION)]
        measured = circulation(f,curves[1][0]-curves[0][0])/dt
        gate_loss = energy(f,w,1.)-energy(f,w,RETENTION)
        balance_errors = [
            energy(f,w1,a1)-energy(f,w,a0)-dt*(power(f,w)+power(f,w1))/2
            for a0,(w1,a1) in zip((1., RETENTION),curves)
        ]
        results.append({
            "step": dt, "background_circulation_rate": baseline, "predicted_jump": analytic,
            "one_step_difference_over_step": measured,
            "relative_error": abs(measured-analytic)/abs(analytic), "gate_loss": gate_loss,
            "branch_balance_errors": balance_errors,
        })
    saved = {"case": case, "checkpoint": ref["snapshots"][-1], "results": results}
    (ROOT / "fluid41_clock_probe.json").write_text(json.dumps(saved,indent=2)+"\n", encoding="utf-8")
    print(json.dumps(results,indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case")
    main(parser.parse_args().case)
