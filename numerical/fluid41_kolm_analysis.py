"""Time-window, spectral and topological diagnostics for forced 3D Kolmogorov flow."""

import argparse
import json
from pathlib import Path

import numpy as np

from fluid41_kolmogorov import ForcedFlow
from fluid41_topology import excursion, rms_excursion


ROOT = Path(__file__).resolve().parent
METRICS = (
    "energy", "input", "dissipation", "stretching", "spanwise_mode_energy",
    "spanwise_velocity_energy", "direction_ratio", "gaussian_flux",
    "circulation_source_rms", "tail_dissipation_fraction", "eta_kmax", "activity",
)


def mean(rows, key):
    return np.mean([row[key] for row in rows], axis=0).tolist()


def summarize_topology(samples):
    report = {}
    for level in (*samples[0],):
        rows = [sample[level] for sample in samples]
        report[level] = {
            "coverage": mean(rows, "coverage"),
            "rank_histogram": np.bincount([r["ambient_winding_rank"] for r in rows], minlength=4).tolist(),
            "mean_components": mean(rows, "components"),
            "compatible_fraction": {
                axis: float(np.mean([r["compatible_fraction"][axis] or 0. for r in rows]))
                for axis in ("x", "z")
            },
            "frames_wholly_compatible": {
                axis: sum(r["compatible_fraction"][axis] == 1 for r in rows) for axis in ("x", "z")
            },
        }
    return report


def topology(score):
    # Both signs of the base-aligned vorticity are tested before time averaging.
    fields = {"signed_plus": score[0], "signed_minus": -score[0], "magnitude": score[1]}
    return {key: {**excursion(field), "1.1 rms": rms_excursion(field)} for key, field in fields.items()}


def verify_stretch(flow, final, target):
    coeff = flow.base + final
    vort = flow.physical(flow.vorticity(coeff))
    gradient = flow.physical(1j*coeff[:, None]*flow.k[None, :])
    direct = float(np.mean(np.einsum("ixyz,jxyz,ijxyz->xyz", vort, vort, gradient)))
    assert abs(direct-target) < 1e-10
    return direct


def summarize_run(name):
    source = ROOT / f"fluid41_kolm_{name}"
    run = json.loads(source.with_suffix(".json").read_text(encoding="utf-8"))
    rows = run.pop("snapshots")
    burn = 0. if name == "exact" else rows[-1]["time"]/2
    indices = [index for index,row in enumerate(rows) if row["time"] >= burn]
    with np.load(source.with_suffix(".npz")) as stored:
        scores = stored["score"][indices]
        flow = ForcedFlow(run["size"], run["reynolds"], run["step"], run["forcing_wave"])
        direct = verify_stretch(flow, stored["final"], rows[-1]["stretching"])
    late = [rows[index] for index in indices]
    topology_rows = [topology(score) for score in scores]
    checks = [topology(scores[i, :, ::2, ::2, ::2]) for i in range(len(scores))]
    result = {
        **run, "window": [late[0]["time"], late[-1]["time"]], "n": len(late),
        "means": {key: mean(late, key) for key in (*METRICS, "kinetic_flux")},
        "blocks": [
            {"window": [part[0]["time"], part[-1]["time"]],
             **{key: mean(part, key) for key in (
                 "stretching", "spanwise_mode_energy", "direction_ratio", "kinetic_flux", "activity",
             )}}
            for part in np.array_split(late, min(4,len(late))) if len(part)
        ],
        "topology": {key: summarize_topology([row[key] for row in topology_rows])
                     for key in topology_rows[0]},
        "thinned_topology": {key: summarize_topology([row[key] for row in checks]) for key in checks[0]},
        "energy_std": float(np.std([row["energy"] for row in late])),
        "energy_budget_max_absolute_error": max(abs(row["energy_budget_error"]) for row in rows),
        "advective_cancellation_max": max(abs(row["advective_cancellation"]) for row in rows),
        "divergence_max": max(row["divergence_linf"] for row in rows),
        "maximum_departure": max(row["departure"] for row in rows),
        "final_departure": rows[-1]["departure"],
        "final_stretching_real_space_check": direct,
        "snapshots": rows,
        "late_topology_times": [{"time": row["time"], **topo} for row, topo in zip(late, topology_rows)],
    }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="+")
    args = parser.parse_args()
    result = [summarize_run(name) for name in args.cases]
    Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    for row in result:
        print(row["label"], "n=", row["n"], "means=", row["means"])
        print("blocks", row["blocks"])
        print("verification", [row[key] for key in (
            "energy_budget_max_absolute_error", "advective_cancellation_max",
            "divergence_max", "final_departure",
        )])
        for key,item in row["topology"].items():
            print(key, {level:(x["rank_histogram"], x["compatible_fraction"], x["coverage"])
                        for level,x in item.items()})
