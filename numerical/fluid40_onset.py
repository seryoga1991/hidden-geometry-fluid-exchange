"""Matched initial structures and prospective finite-horizon departure tests."""

import argparse
import json
from pathlib import Path

import numpy as np

from fluid39_classical import Flow, initial_modes
from fluid40_homology import excursion_topology


THRESHOLD = .10
PROBABILITIES = (.65, .75, .85, .95)
OBSERVATION_TIME = 2.
OBSERVATION_HORIZON = 6.


def eigenfield(flow, horizontal_mode=1):
    """Linearization of the n=4 Kolmogorov equilibrium on a periodic torus."""
    bx = horizontal_mode / flow.aspect
    transverse_cutoff = (flow.ny - 1) // 3
    wave = np.arange(-transverse_cutoff, transverse_cutoff + 1)
    squared = bx**2 + wave**2
    vorticity_factor = 1 - 16 / squared
    neighbor = abs(wave[:, None] - wave[None, :]) == 4
    matrix = np.diag(-flow.viscosity * squared).astype(complex)
    matrix += (-1j * bx / (32 * flow.viscosity)) * neighbor * vorticity_factor[None, :]
    values, vectors = np.linalg.eig(matrix)
    index = np.argmax(values.real)
    eigen = vectors[:, index]
    eigen *= np.exp(-1j * np.angle(eigen[np.argmax(abs(eigen))]))
    full_x = 2 * np.pi * flow.aspect * np.arange(flow.nx)[:, None] / flow.nx
    full_y = 2 * np.pi * np.arange(flow.ny)[None, :] / flow.ny
    spectrum_in_y = np.sum(eigen[:, None] * np.exp(1j * wave[:, None] * full_y), axis=0)
    field = np.real(np.exp(1j * bx * full_x) * spectrum_in_y[None, :])
    return flow.project(flow.transform(field)[None]), float(values[index].real)


def topological_features(field, periodic, winding=False):
    if np.max(abs(field)) <= 1e-14:
        return None
    scale = np.linalg.norm(field) / np.sqrt(field.size)
    canonical = np.round(field / scale, 10)
    values = np.quantile(canonical, PROBABILITIES)
    return excursion_topology(canonical, values, periodic=periodic, winding=winding)


def tested_fields(flow, modes, exact_perturbation=None):
    """Return coarse perturbation vorticity and measured transfer on a common 48-grid."""
    lift = flow.lift(modes, 8)
    diagnostic = flow.diagnostic_grid
    q = np.zeros((diagnostic.nx, diagnostic.ny // 2 + 1), dtype=complex)
    half, width = flow.nx // 2, flow.ny // 2 + 1
    perturbation = modes - flow.base if exact_perturbation is None else exact_perturbation
    q[:half, :width] = perturbation[:half]
    q[-half:, :width] = perturbation[-half:]
    field = diagnostic.untransform(q * np.exp(-diagnostic.k_squared / (2 * 8**2)))
    indices_x = np.arange(48) * diagnostic.nx // 48
    indices_y = np.arange(48) * diagnostic.ny // 48
    if flow.wall:
        indices_y = indices_y[:24]
    index = np.ix_(indices_x, indices_y)
    return field[index], lift["flux"][index], float(lift["volume_flux"])


def choose_initial(flow, kind, seed):
    if kind == "mode":
        return eigenfield(flow)
    x = 2 * np.pi * np.arange(flow.nx)[:, None] / flow.nx
    y = 2 * np.pi * np.arange(flow.ny)[None, :] / flow.ny
    if kind == "cross":
        field = np.broadcast_to(np.cos(x), (flow.nx, flow.ny))
    elif kind == "parallel":
        field = np.broadcast_to(np.cos(y), (flow.nx, flow.ny))
    else:
        field = None
    if field is not None:
        return flow.project(flow.transform(field)[None]), None
    return initial_modes(flow, np.random.default_rng(seed)), None


def run_case(name, reynolds, aspect, wall, kind, seed, amplitude, nx, dt, stop, full):
    flow = Flow(nx, 64 if nx < 100 else 128, aspect, reynolds, dt, wall)
    perturb, eigenvalue = choose_initial(flow, kind, seed)
    base_norm = flow.norm(flow.base)
    q = flow.base[None] + perturb * amplitude * base_norm / flow.norm(perturb)
    interval = round(.5 / dt)
    time_series = []
    topology_series = []
    initial_topology = None
    periodic = (True, not wall)
    departure = None
    first_duration = None
    start = None
    for step in range(round(stop / dt) + 1):
        time = dt * step
        ratio = float(flow.norm(q - flow.base[None])[0] / base_norm)
        if ratio >= THRESHOLD and start is None:
            start = time
        elif ratio < THRESHOLD:
            start = None
        if start is not None and time - start >= .5 and departure is None:
            departure = start
        if step % interval == 0:
            time_series.append([time, ratio])
        if step % (interval * 4) == 0:
            pert_grid, transfer, net = tested_fields(flow, q[0], perturb[0] if step == 0 else None)
            if step == 0:
                initial_topology = topological_features(pert_grid, periodic, winding=True)
            perturbation_summary = (
                topological_features(pert_grid, periodic) if full or time <= OBSERVATION_TIME + 1e-9 else None
            )
            transfer_summary = topological_features(transfer, periodic) if full and time <= 30 else None
            topology_series.append({
                "time": time, "relative_distance": ratio, "enstrophy_flux": net,
                "perturbation": perturbation_summary, "transfer": transfer_summary,
            })
        if step == round(OBSERVATION_TIME / dt):
            first_duration = ratio
        if step != round(stop / dt):
            q = flow.advance(q)
    estimated_rate = np.log(first_duration / amplitude) / OBSERVATION_TIME
    forecast = (
        OBSERVATION_TIME + np.log(THRESHOLD / first_duration) / estimated_rate
        if estimated_rate > 0 and first_duration < THRESHOLD else None
    )
    predicted_by_eigen = (
        np.log(THRESHOLD / amplitude) / eigenvalue
        if eigenvalue is not None and eigenvalue > 0 else None
    )
    return {
        "name": name, "reynolds": reynolds, "aspect": aspect, "wall": wall, "kind": kind, "seed": seed,
        "amplitude": amplitude, "nx": nx, "ny": flow.ny, "step": dt,
        "eigenvalue": eigenvalue, "predicted_by_eigen": predicted_by_eigen, "departure": departure,
        "extrapolation_time": float(forecast) if forecast is not None else None,
        "relative_at_t2": first_duration, "initial_topology": initial_topology,
        "series": time_series, "topology_series": topology_series,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", required=True)
    parser.add_argument("--reynolds", type=float, default=40)
    parser.add_argument("--aspect", type=float, default=1)
    parser.add_argument("--wall", action="store_true")
    parser.add_argument("--kind", choices=("mode", "cross", "parallel", "noise"), default="noise")
    parser.add_argument("--seed", type=int, default=27)
    parser.add_argument("--amp", type=float, default=.01)
    parser.add_argument("--nx", type=int, default=64)
    parser.add_argument("--step", type=float, default=.025)
    parser.add_argument("--stop", type=float, default=32)
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    result = run_case(args.case, args.reynolds, args.aspect, args.wall, args.kind, args.seed,
                      args.amp, args.nx, args.step, args.stop, args.full)
    path = Path(__file__).with_name(f"fluid40_onset_{args.case}.json")
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key not in ("series","topology_series")}))


if __name__ == "__main__":
    main()
