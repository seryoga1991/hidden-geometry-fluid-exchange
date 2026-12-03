"""Compare persistent spanwise-mode departure in matched 3D feedback runs."""

import argparse
import json
from pathlib import Path

import numpy as np

from fluid42_feedback import (
    BALANCE_KEYS, COUPLING, DRIVE, Contact, ForcedFlow, advance, diagnostics, mode,
)


ROOT = Path(__file__).parent
THRESHOLD = .10
PERSISTENCE = .50
OBSERVATION = 24


def shear_reference(flow, ring, times):
    """Exact response of the unidirectional base with the added shear mode."""
    n = len(ring.c)
    m = np.zeros((1+n, 1+n))
    m[0,0] = -9*flow.viscosity
    m[0,1:] = COUPLING*ring.c
    m[1:,0] = -COUPLING*ring.c
    m[1:,1:] = -np.diag(ring.rate)
    forcing = np.r_[0., DRIVE*ring.c]
    steady = np.linalg.solve(m, -forcing)
    eig, vec = np.linalg.eig(m)
    stationary_coords = np.linalg.solve(vec, steady)
    whole = steady[:, None]-vec @ (np.exp(eig[:,None]*times)*stationary_coords[:,None])
    assert np.max(np.abs(whole.imag)) < 1e-12
    return whole.real


def first_departure(values, times, threshold=THRESHOLD):
    """Find a linearly interpolated crossing followed by the declared dwell time."""
    for i in np.flatnonzero((values[:-1] < threshold) & (values[1:] >= threshold)):
        fraction = (threshold-values[i])/(values[i+1]-values[i])
        cross = times[i]+fraction*(times[i+1]-times[i])
        until = cross+PERSISTENCE
        if until>times[-1]+1e-12:
            continue
        end_on_grid = np.searchsorted(times, until, side="right")
        if np.all(values[i+1:end_on_grid]>=threshold) and np.interp(until,times,values)>=threshold:
            return float(cross)
    return None


def run(size, step, final, seed, amplitude):
    flow = ForcedFlow(size, 40., step, 4)
    b = mode(flow)
    initial_laminar = flow.inner(flow.base,flow.base)**.5
    cold = flow.seed_field(seed)*(amplitude*initial_laminar)
    initial = flow.base+cold
    initial_energy = flow.inner(initial,initial)/2
    rings = {"ns": Contact(-1,step,hard=True), "even": Contact(1,step), "odd": Contact(-1,step)}
    diagnostics_stride = round(.2/step)
    assert abs(diagnostics_stride*step-.2) < 1e-10
    steps = round(final/step)
    assert abs(steps*step-final) < 1e-10 and steps % diagnostics_stride == 0
    times = step*np.arange(steps+1)
    span_mask = flow.k[2] != 0
    cross_mask = span_mask | (flow.k[0] != 0)
    output = {"grid":size, "dt":step, "seed":seed, "amplitude":amplitude,
              "K":flow.cutoffs.tolist(), "branches":{}, "threshold":THRESHOLD,
              "persistence":PERSISTENCE, "unperturbed_RMS":initial_laminar,
              "observation_grid":OBSERVATION, "observation_length":.32}
    filtered_scores, laminar_signed = [], []
    y = 2*np.pi*np.arange(OBSERVATION)/OBSERVATION
    for key, ring in rings.items():
        w, a = cold.copy(), np.zeros_like(ring.c)
        work = np.zeros(len(BALANCE_KEYS))
        rows, filtered, laminar = [], [], []
        span, cross = np.zeros_like(times), np.zeros_like(times)
        shear = shear_reference(flow, ring, times)
        # Verify the exact contact-only shear is an invariant direction of fluid advection.
        for t in (0, len(times)//2, len(times)-1):
            reference = flow.base + shear[0,t]*b
            assert flow.inner(flow.nonlinearity(reference),flow.nonlinearity(reference)) < 1e-25
        for i, t in enumerate(times):
            density = flow.weights*np.sum(np.abs(w)**2, axis=0)
            span[i] = np.sqrt(np.sum(density[span_mask]))/initial_laminar
            cross[i] = np.sqrt(np.sum(density[cross_mask]))/initial_laminar
            n = None
            if i % diagnostics_stride == 0:
                details, n = diagnostics(flow,ring,b,w,a,work,initial_energy,t)
                details["exact_laminar_U"] = float(shear[0,i])
                details["spanwise_mode_rms_over_base"] = span[i]
                details["non_shear_rms_over_base"] = cross[i]
                details["carrier_mode_energies"] = (.5*a**2).tolist()
                omega = flow.vorticity(flow.base+w)*flow.regional_filter
                field = flow.field_on_grid(omega, OBSERVATION)
                filtered.append(np.stack((field[2],np.linalg.norm(field,axis=0))).astype(np.float32))
                laminar.append(
                    (40./4)*np.exp(-.32**2*4**2/2)*np.sin(4*y)
                    +3*np.sqrt(2)*shear[0,i]*np.exp(-.32**2*3**2/2)*np.sin(3*y)
                )
                rows.append(details)
                if i % (diagnostics_stride*10) == 0:
                    print(f"seed{seed} N={size} {key} t={t:g} span={span[i]:.5g}, "
                          f"Pi8={details['kinetic_flux'][3]:.5g}", flush=True)
            if i<steps:
                w, a, ledger = advance(flow,ring,b,w,a,n)
                work += ledger
        output["branches"][key] = {
            "first_spanwise_crossing":first_departure(span,times),
            "first_crossplane_crossing":first_departure(cross,times),
            "exact_unperturbed_max_spanwise_rms":0.,
            "initial_span": span[0],
            "carrier_eigenvalues":ring.eigenvalues.tolist(),
            "time_grid":times.tolist(), "spanwise_curve":span.tolist(),
            "crossplane_curve":cross.tolist(), "snapshots":rows,
        }
        filtered_scores.append(filtered)
        laminar_signed.append(laminar)
    return output, {
        "branches":np.array(list(rings)), "times":times[::diagnostics_stride],
        "fields":np.array(["signed_omega_z", "omega_magnitude"]),
        "scores":np.array(filtered_scores), "exact_shear_signed_y":np.array(laminar_signed),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size",type=int,default=32)
    parser.add_argument("--step",type=float,default=.04)
    parser.add_argument("--time",type=float,default=12.)
    parser.add_argument("--seed",type=int,default=27)
    parser.add_argument("--amplitude",type=float,default=2e-4)
    parser.add_argument("--label",required=True)
    args = parser.parse_args()
    result, scores = run(args.size,args.step,args.time,args.seed,args.amplitude)
    path = ROOT/f"fluid42_onset_{args.label}.json"
    path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    np.savez_compressed(path.with_suffix(".npz"),**scores)
