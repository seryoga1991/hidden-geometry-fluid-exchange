"""Verify and summarize the matched ABC flow controls."""

import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).parent
CASES = ("stable", "exact", "pilot", "fine", "other", "strong", "long")


def summarize(case):
    p = ROOT/f"fluid41_abc_{case}.json"
    if not p.exists():
        return None
    data = json.loads(p.read_text(encoding="utf-8"))
    history = data["history"]
    late = [row for row in history if row["time"] >= data["burn"]]
    duration = late[-1]["time"]-late[0]["time"]
    blocks = [
        late[:len(late)//3], late[len(late)//3:2*len(late)//3], late[2*len(late)//3:]
    ]
    assert history[0]["time"] == 0
    assert max(abs(row["advective_cancellation"]) for row in history) < 1e-12
    assert max(row["velocity_divergence_rms"] for row in history) < 1e-12
    assert all(max(row["shell_high_budget_injection"]) < 1e-14 for row in late)
    if case == "exact":
        assert all(row["relative_departure"] == 0. for row in history)
        assert all(not any(row["shell_flux"]) for row in history)
    result = {
        "case": case,
        "grid": data["size"],
        "reynolds": data["reynolds"],
        "seed": data["seed"],
        "dt": data["step"],
        "snapshots": len(late),
        "window": [late[0]["time"], late[-1]["time"]],
        "departure_final": history[-1]["relative_departure"],
        "minimum_kmax_eta": min(row["conservative_kmax_eta"] for row in late),
        "maximum_edge_dissipation_fraction": max(row["edge_dissipation_fraction"] for row in late),
        "maximum_advective_cancellation_error": max(abs(row["advective_cancellation"]) for row in history),
        "maximum_divergence_rms": max(row["velocity_divergence_rms"] for row in history),
        "energy_budget_residual_per_time": abs(
            late[-1]["energy"]-late[0]["energy"]-late[-1]["energy_budget_since_start"]
            +late[0]["energy_budget_since_start"]
        )/duration,
        "energy_std": np.std([row["energy"] for row in late]),
        "winding_ranks_fraction": {},
        "mean_topology_components": {},
        "mean_topology_coverage": {},
    }
    mean_fields = [
        "energy", "input", "loss", "relative_eulerian_activity",
        "vertical_velocity_energy_fraction", "z_dependent_energy_fraction",
        "non_axis_energy_fraction", "relative_helicity", "gaussian_flux",
        "shell_flux", "shell_high_budget_dissipation", "edge_dissipation_fraction",
    ]
    for field in mean_fields:
        result[f"mean_{field}"] = np.mean([row[field] for row in late], axis=0).tolist()
    result["block_energy_means"] = [np.mean([row["energy"] for row in block]) for block in blocks]
    result["block_flux_means_at_k3"] = [np.mean([row["shell_flux"][2] for row in block]) for block in blocks]
    samples_positive = np.sum(np.array([row["shell_flux"] for row in late]) > 0, axis=0)
    result["samples_positive_shell_flux"] = samples_positive.tolist()
    result["peak_positive_flux_after_t100_at_k3"] = max(
        (row["shell_flux"][2] for row in late if row["time"] >= 100.), default=None)
    result["minimum_consecutive_block_length"] = min(len(block) for block in blocks)
    result["rank3_conditional_flux_at_k3"] = [conditional_flux(late), *map(conditional_flux, blocks)]
    result["block_growth_means"] = []
    for block in blocks:
        rates = [row["shadow_growth_since_last_rescale"] for row in block
                 if row["shadow_growth_since_last_rescale"] is not None]
        result["block_growth_means"].append(float(np.mean(rates)) if rates else None)
    for key in ("0.1", "0.2", "0.3"):
        winding = [row["winding"][key]["ambient_winding_rank"] for row in late]
        result["winding_ranks_fraction"][key] = (np.bincount(winding, minlength=4)/len(late)).tolist()
        result["mean_topology_components"][key] = np.mean(
            [row["winding"][key]["components"] for row in late])
        result["mean_topology_coverage"][key] = np.mean([row["winding"][key]["coverage"] for row in late])
    return result


def conditional_flux(rows):
    results = []
    for rank3 in (False, True):
        matching = [row["shell_flux"][2] for row in rows
                    if (row["winding"]["0.2"]["ambient_winding_rank"] == 3) == rank3]
        results.append({"rank_three": rank3, "count": len(matching),
                        "mean_flux": float(np.mean(matching)) if matching else None})
    return results


def forecast(results):
    """Test a fixed four-time-unit forecast against an autoregressive baseline."""
    data = {}
    lag = 4
    for case in ("pilot", "fine", "other", "strong", "long"):
        row = next((row for row in results if row["case"] == case), None)
        if row is None:
            continue
        path = ROOT/f"fluid41_abc_{case}.json"
        run = json.loads(path.read_text(encoding="utf-8"))
        selected = [s for s in run["history"] if s["time"] >= run["burn"]]
        assert all(abs(t["time"]-s["time"]-1.) < 1e-10 for s, t in zip(selected, selected[1:]))
        flux = np.log([s["shell_flux"][2] for s in selected])
        winding = [s["winding"]["0.2"]["ambient_winding_rank"] for s in selected[:-lag]]
        data[case] = np.column_stack((np.ones(len(selected)-lag), flux[:-lag], winding)), flux[lag:]
    a, y = data["pilot"]
    models = [np.linalg.lstsq(a[:, :features], y, rcond=None)[0] for features in (2, 3)]
    return {
        "target_lag": lag,
        "training_case": "pilot",
        "coefficients": [m.tolist() for m in models],
        "log_flux_rmse": {
            case: [float(np.sqrt(np.mean((b[:, :len(m)]@m-z)**2))) for m in models]
            for case, (b, z) in data.items()
        },
    }


if __name__ == "__main__":
    results = [row for case in CASES if (row := summarize(case)) is not None]
    (ROOT/"fluid41_abc_summary.json").write_text(json.dumps(results, indent=2)+"\n", encoding="utf-8")
    (ROOT/"fluid41_abc_forecast.json").write_text(
        json.dumps(forecast(results), indent=2)+"\n", encoding="utf-8",
    )
    for row in results:
        print(row)
