"""Summarize paired trajectories and compare against common-velocity response."""

import argparse
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).parent


def waveform(record, parameters, dt, velocity):
    """Exact ring response to the piecewise-linear interpolation of prescribed U."""
    rates = np.asarray(record["rates"])
    weights = np.asarray(record["reference_weights"])
    coordinates = np.zeros_like(rates)
    decay = np.exp(-rates*dt)
    const = -np.expm1(-rates*dt)/rates
    linear = 1/rates-const/(rates*dt)
    xi = parameters["common_drive"]-parameters["coupling"]*np.asarray(velocity)
    response = np.zeros_like(xi)
    for i, (start, end) in enumerate(zip(xi, xi[1:]), 1):
        coordinates = decay*coordinates+const*start+linear*(end-start)
        response[i] = parameters["coupling"]*np.dot(weights,coordinates)
    return response


def block_summary(rows, flux_column, begin, end):
    samples = [r for r in rows if begin-1e-10 <= r["time"] <= end+1e-10]
    assert abs(samples[0]["time"]-begin) < 1e-10
    assert abs(samples[-1]["time"]-end) < 1e-10
    times = [r["time"] for r in samples]
    integrate = getattr(np, "trapezoid", None)
    if integrate is None:
        integrate = np.trapz

    def average(values):
        return float(integrate(values, times)/(end-begin))

    starts, ends = (samples[k]["cumulative_work"] for k in (0,-1))
    rates = {name:(ends[name]-value)/(end-begin) for name, value in starts.items()}
    return {
        "window": [begin, end],
        "mean_kinetic_flux": average([r["kinetic_flux"][flux_column] for r in samples]),
        "mean_fluid_energy": average([r["fluid_energy"] for r in samples]),
        "mean_carrier_energy": average([r["carrier_energy"] for r in samples]),
        "mean_force": average([r["force"] for r in samples]),
        "mean_spanwise_energy_fraction": average([r["spanwise_energy_fraction"] for r in samples]),
        "rates_from_accumulated_work": rates,
    }


def forecast_checks(data, branch):
    velocity, force = np.array(data["raw_port"][branch]).T
    baseline_velocity = np.array(data["raw_port"]["ns"])[:,0]
    dt = data["dt"]
    ring = data["branches"][branch]
    parameters = data["carrier_parameters"]
    prescribed = waveform(ring, parameters, dt, velocity)
    same_u = waveform(ring, parameters, dt, baseline_velocity)
    start_u = waveform(ring, parameters, dt, np.full_like(velocity,velocity[0]))
    norm = np.sqrt(np.mean(force**2))
    times = dt*np.arange(len(velocity))
    early = times <= 1.+1e-12

    def rms(diff):
        return float(np.sqrt(np.mean(diff**2)))

    return {
        "force_rms": float(norm),
        "same_branch_velocity_convolution_rms_error": rms(force-prescribed),
        "ordinary_velocity_convolution_rms_error": rms(force-same_u),
        "frozen_initial_velocity_rms_error_first_unit": rms((force-start_u)[early]),
        "ordinary_velocity_convolution_rms_error_first_unit": rms((force-same_u)[early]),
        "branch_final_force": float(force[-1]),
        "prediction_final_force_for_ordinary_velocity": float(same_u[-1]),
    }


def summarize(data, width, burn):
    K_index = data["K"].index(8)
    end = data["histories"]["ns"][-1]["time"]
    assert burn < end
    blocks = [(burn+i*width, min(burn+(i+1)*width,end))
              for i in range(int(np.ceil((end-burn)/width-1e-10)))]
    ab = {}
    for key, rows in data["histories"].items():
        ab[key] = {
            "whole": block_summary(rows, K_index, burn, end),
            "blocks": [block_summary(rows, K_index, lo, hi) for lo, hi in blocks],
            "cumulative_work": rows[-1]["cumulative_work"],
            "peak_abs_energy_budget_error": max(abs(r["energy_budget_error"]) for r in rows),
            "peak_abs_carrier_budget_error": max(abs(r["carrier_budget_error"]) for r in rows),
            "max_abs_advective_cancellation": max(abs(r["advective_cancellation"]) for r in rows),
            "max_divergence_linf": max(r["divergence_linf"] for r in rows),
            "min_kmax_eta": min(r["kmax_eta"] for r in rows),
            "max_tail_fraction": max(r["tail_dissipation_fraction"] for r in rows),
            "forecast": forecast_checks(data,key),
        }
    return {
        "label": data["label"],
        "checkpoint": data["checkpoint"],
        "grid": data["grid"],
        "dt": data["dt"],
        "initial_U": data["initial_U"],
        "branches": ab,
        "differences": data["differences"],
        "mean_flux_even_minus_odd_by_block": [
            even["mean_kinetic_flux"]-odd["mean_kinetic_flux"]
            for even, odd in zip(ab["even"]["blocks"], ab["odd"]["blocks"])
        ],
        "mean_power_even_minus_odd_by_block": [
            even["rates_from_accumulated_work"]["carrier_to_fluid"]
            -odd["rates_from_accumulated_work"]["carrier_to_fluid"]
            for even, odd in zip(ab["even"]["blocks"], ab["odd"]["blocks"])
        ],
    }


def compare_steps(coarse, fine):
    """Compare matched output times over a short step-refinement interval."""
    data = {}
    for branch in coarse["histories"]:
        a = {round(row["time"], 9):row for row in coarse["histories"][branch]}
        b = {round(row["time"], 9):row for row in fine["histories"][branch]}
        assert b.keys() <= a.keys()
        compared = sorted(b)
        p = coarse["K"].index(8)
        fields = ("U", "force", "fluid_energy", "carrier_energy")
        differences = {name: max(abs(a[t][name]-b[t][name]) for t in compared) for name in fields}
        differences["max_flux_difference_at_k8"] = max(
            abs(a[t]["kinetic_flux"][p]-b[t]["kinetic_flux"][p]) for t in compared)
        differences["max_cumulative_carrier_work_difference"] = max(
            abs(a[t]["cumulative_work"]["carrier_to_fluid"]
                -b[t]["cumulative_work"]["carrier_to_fluid"]) for t in compared)
        data[branch] = differences
    return {
        "labels": [coarse["label"],fine["label"]],
        "steps": [coarse["dt"],fine["dt"]],
        "window": [compared[0],compared[-1]],
        "max_differences_by_branch": data,
    }


def compare_ring_resolvent(parameters):
    """Static odd/even contact response at fixed velocity under ring refinement."""
    gamma, lam = parameters["gamma"], parameters["stiffness"]
    h0 = parameters["ring_length"]
    t = np.sqrt(gamma/lam)*h0/2
    predicted = 1-np.tanh(t)/t
    levels = []
    for n in (8, 12, 24, 48, 96, 192, 384):
        half_modes = np.arange(-n//2, n//2)+.5
        sin_sq = np.sin(np.pi*half_modes/n)**2
        rates = 4*(n/h0)**2*sin_sq
        weights = 1/(n**2*sin_sq)
        np.testing.assert_allclose(np.sum(weights), 1., atol=1e-14)
        ratio = gamma*np.sum(weights/(gamma+lam*rates))
        levels.append({"sites": n, "lowest_odd_eigenvalue": float(min(rates)),
                       "static_odd_even_ratio": float(ratio)})
    return {"continuum_ratio": float(predicted), "ring_refinement": levels}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("label", nargs="+")
    parser.add_argument("--width", type=float, default=4.)
    parser.add_argument("--burn", type=float, default=2.)
    parser.add_argument("--refine", nargs=2, metavar=("COARSE", "FINE"))
    args = parser.parse_args()

    def load(label):
        path = ROOT/f"fluid42_feedback_{label}.json"
        return json.loads(path.read_text(encoding="utf-8"))

    summary = []
    for label in args.label:
        data = load(label)
        row = summarize(data, args.width, args.burn)
        summary.append(row)
        print(f"{label} initial U={row['initial_U']:.5g}")
        for key, branch in row["branches"].items():
            print(f"  {key} Pi8={branch['whole']['mean_kinetic_flux']:.7g}, "
                  f"W_c={branch['cumulative_work']['carrier_to_fluid']:.7g}, "
                  f"budget={branch['peak_abs_energy_budget_error']:.3g}, "
                  f"kernel={branch['forecast']['same_branch_velocity_convolution_rms_error']:.3g}")
        print("  flux differences by block",row["mean_flux_even_minus_odd_by_block"])
    (ROOT/"fluid42_feedback_summary.json").write_text(json.dumps(summary,indent=2)+"\n", encoding="utf-8")
    (ROOT/"fluid42_feedback_graph_refinement.json").write_text(
        json.dumps(compare_ring_resolvent(data["carrier_parameters"]),indent=2)+"\n", encoding="utf-8"
    )
    if args.refine:
        ref = compare_steps(*map(load, args.refine))
        (ROOT/"fluid42_feedback_refinement.json").write_text(json.dumps(ref,indent=2)+"\n", encoding="utf-8")
        print("  step refinement",ref)
