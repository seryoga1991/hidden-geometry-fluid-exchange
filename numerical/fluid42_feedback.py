"""Compare sign sectors in a reciprocally coupled 3D fluid and driven contact ring."""

import argparse
import json
from pathlib import Path

import numpy as np

from fluid41_clock_probe import mode
from fluid41_kolmogorov import ForcedFlow


ROOT = Path(__file__).parent
GAMMA = .25
STIFFNESS = 3.
COUPLING = .5
DRIVE = .22
COUNT = 12
BALANCE_KEYS = (
    "ordinary_input", "viscous_loss", "reservoir_input", "carrier_drag",
    "comparison_loss", "carrier_to_fluid",
)


class Contact:
    """Carrier coordinates are orthonormal in mean regional squared amplitude."""

    def __init__(self, holonomy, dt, hard=False):
        scale = COUNT/(2*np.pi)
        edge = np.zeros((COUNT, COUNT))
        sites = np.arange(COUNT)
        edge[sites, (sites+1) % COUNT] = 1.
        edge[sites, sites] = -1.
        edge[-1, -1] = -holonomy
        comparison = scale**2*(edge.T@edge)
        values, vectors = np.linalg.eigh(comparison)
        np.testing.assert_array_less(-1e-12, values)
        values = np.maximum(0., values)
        c = np.ones(COUNT)/np.sqrt(COUNT)
        active = (values < 1e-12) if hard else np.ones(COUNT, dtype=bool)
        if hard:
            values = np.where(active, 0., values)
        self.rate = GAMMA+STIFFNESS*values[active]
        self.rate_half = np.exp(-dt*self.rate/2)
        self.rate_full = self.rate_half**2
        self.eigenvalues = values[active]
        self.c = (vectors.T@c)[active]
        self.holonomy = holonomy
        self.hard = hard
        self.reference_quadratic = float(c@comparison@c)
        self.full_eigenvalues = values

    def frozen_force(self, time, velocity):
        drive = DRIVE-COUPLING*velocity
        kernel = -np.expm1(-self.rate*time)/self.rate
        return COUPLING*drive*float(np.sum(self.c**2*kernel))

    def as_record(self):
        return {
            "holonomy": self.holonomy,
            "hard": self.hard,
            "active_modes": len(self.c),
            "reference_weights": (self.c**2).tolist(),
            "rates": self.rate.tolist(),
            "graph_eigenvalues": self.full_eigenvalues.tolist(),
            "reference_quadratic": self.reference_quadratic,
        }


def advance(flow, ring, b, w, a, advective_start=None):
    """Fourth order integrating factors for fluid viscosity and carrier relaxation."""
    dt, h, p = flow.step, flow.half_step, flow.propagator
    j, q = ring.rate_half, ring.rate_full

    def rhs(state, carrier, known_advection):
        u = flow.base+state
        advective = flow.nonlinearity(u) if known_advection is None else known_advection
        U = flow.inner(b, u)
        port = float(ring.c@carrier)
        fluid_power = COUPLING*port*U
        ledger = np.array([
            flow.inner(u, flow.force),
            flow.viscosity*flow.inner(u, flow.k2*u),
            DRIVE*port,
            GAMMA*float(carrier@carrier),
            STIFFNESS*float(np.dot(ring.eigenvalues, carrier**2)),
            fluid_power,
        ])
        return advective+COUPLING*port*b, ring.c*(DRIVE-COUPLING*U), ledger

    k1, l1, budget1 = rhs(w, a, advective_start)
    k2, l2, budget2 = rhs(h*(w+dt*k1/2), j*(a+dt*l1/2), None)
    k3, l3, budget3 = rhs(h*w+dt*k2/2, j*a+dt*l2/2, None)
    k4, l4, budget4 = rhs(p*w+dt*h*k3, q*a+dt*j*l3, None)
    next_w = p*(w+dt*k1/6)+dt*(h*(k2+k3)/3+k4/6)
    next_a = q*(a+dt*l1/6)+dt*(j*(l2+l3)/3+l4/6)
    return next_w, next_a, dt*(budget1+2*budget2+2*budget3+budget4)/6


def diagnostics(flow, ring, b, w, a, work, start_energy, time):
    u = flow.base+w
    nonlinear = flow.nonlinearity(u)
    density = np.sum(abs(u)**2, axis=0)*flow.weights
    transfer = np.sum((u.conj()*nonlinear).real, axis=0)*flow.weights
    fluid_energy = .5*float(np.sum(density))
    ring_energy = .5*float(a@a)
    combined_change = fluid_energy+ring_energy-start_energy
    predicted_change = work[0]-work[1]+work[2]-work[3]-work[4]
    predicted_fluid = work[0]-work[1]+work[5]
    predicted_carrier = work[2]-work[3]-work[4]-work[5]
    U = flow.inner(b, u)
    F = COUPLING*float(ring.c@a)
    epsilon = flow.viscosity*float(np.sum(flow.k2*density))
    report = {
        "time": time,
        "U": U,
        "force": F,
        "fluid_energy": fluid_energy,
        "carrier_energy": ring_energy,
        "carrier_to_fluid_power": F*U,
        "energy_budget_error": combined_change-predicted_change,
        "fluid_budget_error": fluid_energy-start_energy-predicted_fluid,
        "carrier_budget_error": ring_energy-predicted_carrier,
        "cumulative_work": dict(zip(BALANCE_KEYS, work.tolist())),
        "kinetic_flux": (-np.einsum("aijk,ijk->a", flow.transport_cutoffs, transfer)).tolist(),
        "advective_cancellation": float(np.sum(transfer)),
        "divergence_linf": float(np.max(np.abs(np.sum(flow.k*u, axis=0)))),
        "spanwise_energy_fraction": float(np.sum(density[flow.k[2] != 0])/np.sum(density)),
        "kmax_eta": float(flow.kmax*(flow.viscosity**3/epsilon)**.25),
        "tail_dissipation_fraction": float(np.sum(density*flow.k2*(np.max(abs(flow.k), axis=0)>flow.size/4))
                                          /np.sum(density*flow.k2)),
    }
    return report, nonlinear


def open_flow(checkpoint, step):
    save = ROOT/f"fluid41_kolm_{checkpoint}"
    meta = json.loads(save.with_suffix(".json").read_text(encoding="utf-8"))
    with np.load(save.with_suffix(".npz")) as stored:
        w = stored["final"]
    flow = ForcedFlow(meta["size"], meta["reynolds"], step, meta["forcing_wave"])
    return flow, w, meta


def run(checkpoint, step, final, interval, label):
    flow, w0, meta = open_flow(checkpoint, step)
    b = mode(flow)
    contact = {
        "ns": Contact(-1, step, hard=True),
        "even": Contact(1, step),
        "odd": Contact(-1, step),
    }
    steps = round(final/step)
    stride = round(interval/step)
    assert abs(steps*step-final) < 1e-10
    assert abs(stride*step-interval) < 1e-10
    assert steps % stride == 0
    u0 = flow.base+w0
    initial_energy = flow.inner(u0, u0)/2
    U0 = flow.inner(b, u0)
    states = {name: (w0.copy(), np.zeros_like(ring.c)) for name, ring in contact.items()}
    work = {name: np.zeros(len(BALANCE_KEYS)) for name in contact}
    measured = {name: [] for name in contact}
    raw_port = {name: [] for name in contact}
    differences = []
    for i in range(steps+1):
        time = i*step
        measure = i % stride == 0
        for name, ring in contact.items():
            w, a = states[name]
            raw_port[name].append([flow.inner(b, flow.base+w), COUPLING*float(ring.c@a)])
        if measure:
            w0_step = states["ns"][0]
            baseline = flow.base+w0_step

            def relative_distance(left, right):
                diff = states[left][0]-states[right][0]
                return np.sqrt(flow.inner(diff,diff)/flow.inner(baseline,baseline))

            differences.append({
                "time": time,
                "even_minus_ns": relative_distance("even", "ns"),
                "odd_minus_ns": relative_distance("odd", "ns"),
                "even_minus_odd": relative_distance("even", "odd"),
            })
        for name, ring in contact.items():
            w, a = states[name]
            n = None
            if measure:
                report, n = diagnostics(flow, ring, b, w, a, work[name], initial_energy, time)
                measured[name].append(report)
            if i < steps:
                next_w, next_a, ledger_increment = advance(flow, ring, b, w, a, n)
                states[name] = next_w, next_a
                work[name] += ledger_increment
        if measure and (i % (stride*5) == 0 or i == steps):
            print(f"{checkpoint} t={time:g} " + " ".join(
                f"{branch} Pi8={vals[-1]['kinetic_flux'][3]:.5g}, "
                f"W_c={vals[-1]['cumulative_work']['carrier_to_fluid']:.5g}"
                for branch, vals in measured.items()
            ), flush=True)
    return {
        "checkpoint": checkpoint,
        "seed": meta["seed"],
        "grid": meta["size"],
        "reynolds": meta["reynolds"],
        "checkpoint_time": meta["snapshots"][-1]["time"],
        "initial_energy": initial_energy,
        "initial_U": U0,
        "dt": step,
        "sample_interval": interval,
        "K": flow.cutoffs.tolist(),
        "carrier_parameters": {
            "gamma": GAMMA, "stiffness": STIFFNESS, "coupling": COUPLING,
            "common_drive": DRIVE, "sites": COUNT, "ring_length": 2*np.pi,
        },
        "branches": {name: ring.as_record() for name, ring in contact.items()},
        "histories": measured,
        "raw_port": raw_port,
        "differences": differences,
        "label": label,
    }


def checks():
    results = {}
    for checkpoint in ("coarse", "seed94"):
        samples = []
        for dt in (.04, .02, .01, .005):
            flow, w, _ = open_flow(checkpoint, dt)
            b = mode(flow)
            n = flow.nonlinearity(flow.base+w)
            U0 = flow.inner(b, flow.base+w)
            finite_even, finite_odd = Contact(1, dt), Contact(-1, dt)
            hard_even, hard_odd = Contact(1, dt, hard=True), Contact(-1, dt, hard=True)
            expected_even = 4*(COUNT/(2*np.pi))**2*np.sin(np.pi*np.arange(COUNT)/COUNT)**2
            expected_odd = 4*(COUNT/(2*np.pi))**2*np.sin(np.pi*(np.arange(COUNT)+.5)/COUNT)**2
            np.testing.assert_allclose(finite_even.full_eigenvalues, np.sort(expected_even), atol=1e-13)
            np.testing.assert_allclose(finite_odd.full_eigenvalues, np.sort(expected_odd), atol=1e-13)
            assert len(hard_even.c) == 1
            assert len(hard_odd.c) == 0
            np.testing.assert_allclose(np.sum(hard_even.c**2), 1., atol=1e-13)
            np.testing.assert_allclose(finite_even.reference_quadratic, 0., atol=1e-13)
            np.testing.assert_allclose(finite_odd.reference_quadratic, 4*(COUNT/(2*np.pi))**2/COUNT)
            even_w, even_a, even_work = advance(flow, finite_even, b, w, np.zeros_like(finite_even.c), n)
            odd_w, odd_a, _ = advance(flow, finite_odd, b, w, np.zeros_like(finite_odd.c), n)
            hard_w, hard_a, hard_work = advance(flow, hard_even, b, w, np.zeros_like(hard_even.c), n)
            ordinary_w = flow.advance_departure(w)
            ns_w, _, _ = advance(flow, hard_odd, b, w, np.zeros(0), n)
            np.testing.assert_allclose(hard_w, even_w, atol=1e-13)
            np.testing.assert_allclose(hard_work, even_work, atol=1e-13)
            np.testing.assert_allclose(ns_w, ordinary_w, atol=1e-13)
            force_difference = COUPLING*(finite_even.c@even_a-finite_odd.c@odd_a)
            leading = COUPLING*STIFFNESS*(DRIVE-COUPLING*U0)*finite_odd.reference_quadratic
            assert force_difference*leading > 0.
            samples.append({
                "dt": dt, "initial_U": U0, "prediction_force_difference_over_dt2": leading/2,
                "measured_force_difference_over_dt2": force_difference/dt**2,
                "frozen_force_difference_over_dt2": (
                    finite_even.frozen_force(dt,U0)-finite_odd.frozen_force(dt,U0)
                )/dt**2,
                "prediction_velocity_U_difference_over_dt3": leading/6,
                "measured_velocity_U_difference_over_dt3": flow.inner(b,even_w-odd_w)/dt**3,
                "finite_even_hard_even_force_diff": float(COUPLING*(finite_even.c@even_a-hard_even.c@hard_a)),
                "ns_hard_odd_max_velocity_diff": float(np.max(abs(ns_w-ordinary_w))),
            })
        results[checkpoint] = samples
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", default="coarse", choices=("coarse", "seed94", "fine"))
    parser.add_argument("--step", type=float, default=.04)
    parser.add_argument("--time", type=float, default=14.)
    parser.add_argument("--interval", type=float, default=.2)
    parser.add_argument("--label")
    parser.add_argument("--checks", action="store_true")
    args = parser.parse_args()
    if args.checks:
        result = checks()
        destination = ROOT/"fluid42_feedback_checks.json"
    else:
        if not args.label:
            parser.error("--label is required for a simulation")
        result = run(args.case, args.step, args.time, args.interval, args.label)
        destination = ROOT/f"fluid42_feedback_{args.label}.json"
    destination.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
