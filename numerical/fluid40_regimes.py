"""Repeated late-time topology in steady and chaotic 2D Kolmogorov flow."""

import argparse
import json
from pathlib import Path

import numpy as np

from fluid39_classical import Flow, initial_modes
from fluid40_homology import excursion_topology
from fluid40_onset import tested_fields


ROOT = Path(__file__).resolve().parent


def characterize(field, periodic, sign_twist):
    threshold = np.quantile(field, .80)
    stats = excursion_topology(
        field, [threshold], periodic=periodic, winding=True,
        twist=(1, 0) if sign_twist else None,
    )
    return {
        "loops": stats["beta1"][0],
        "components": stats["beta0"][0],
        "x_wrap": stats["wraps_x"][0],
        "compatible_fraction": stats.get("compatible_fraction", [None])[0],
    }


def run(meta, stop, burn, exact_base=False):
    dt = meta["dt"]
    flow = Flow(meta["nx"], meta["ny"], meta["aspect"], meta["reynolds"], dt, meta["wall"])
    rng = np.random.default_rng(meta["seed"])
    perturbation = initial_modes(flow, rng)
    q = flow.base[None].copy()
    if not exact_base:
        q += perturbation * (.02 * flow.norm(flow.base) / flow.norm(perturbation))
    shadow = initial_modes(flow, rng)
    separation = 1e-7
    states = np.concatenate((q, q + shadow * (separation / flow.norm(shadow))))
    measured = []
    rates = []
    first = round(burn / dt)
    interval = round(1 / dt)
    periodic = (True, not flow.wall)
    for step in range(1, round(stop / dt) + 1):
        states = flow.advance(states)
        if step % interval != 0:
            continue
        difference = states[1] - states[0]
        distance = flow.norm(difference)
        states[1] = states[0] + difference * (separation / distance)
        if step >= first:
            rates.append(float(np.log(distance / separation) / (dt * interval)))
        if step < first or step % (interval * 2) != 0:
            continue
        coarse_vorticity, transfer, net = tested_fields(flow, states[0], exact_perturbation=states[0])
        present = np.sqrt(np.mean(transfer**2)) >= 1e-6
        measured.append({
            "time": step * dt,
            "net_enstrophy_transfer": net,
            "positive_vorticity": characterize(coarse_vorticity, periodic, True),
            "negative_vorticity": characterize(-coarse_vorticity, periodic, True),
            "transfer": characterize(transfer, periodic, True) if present else None,
        })
    summary = {}
    for key in ("positive_vorticity", "negative_vorticity", "transfer"):
        samples = [row[key] for row in measured if row[key] is not None]
        summary[key] = (
            {name: float(np.mean([row[name] for row in samples])) for name in samples[0]}
            if samples else None
        )
    return {
        "case": meta["name"], "window": [burn, stop], "grid": [flow.nx, flow.ny], "time_step": dt,
        "late_growth": float(np.mean(rates)),
        "late_growth_blocks": [float(np.mean(block)) for block in np.array_split(rates, 4) if len(block)],
        "mean_transfer": float(np.mean([row["net_enstrophy_transfer"] for row in measured])),
        "final_relative_departure": float(flow.norm(states[0] - flow.base) / flow.norm(flow.base)),
        "snapshots": len(measured), "summary": summary, "sampled": measured,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("case")
    parser.add_argument("--stop", type=float, default=170.)
    parser.add_argument("--burn", type=float, default=90.)
    parser.add_argument("--exact-base", action="store_true")
    args = parser.parse_args()
    meta = json.loads((ROOT / f"fluid39_{args.case}.json").read_text(encoding="utf-8"))
    result = run(meta, args.stop, args.burn, args.exact_base)
    if args.exact_base:
        result["case"] = "exact_base_" + result["case"]
    (ROOT / f"fluid40_regime_{result['case']}.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8",
    )
    print(json.dumps({key: value for key, value in result.items() if key != "sampled"}))
