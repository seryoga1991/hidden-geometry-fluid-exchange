"""Threshold and odd-winding history of the matched 3D onset benchmarks."""

import argparse
import json
from pathlib import Path

import numpy as np

from fluid41_topology import measure_mask


ROOT = Path(__file__).resolve().parent
CHARACTERS = ((1, 0, 0), (0, 0, 1))
FRACTIONS = (.1, .2, .3)
LEVELS = (.45, .65, .82)
FILTER_LENGTH = .32


def odd_bottlenecks(score):
    """Largest score level allowing each odd cycle in the periodic site graph."""
    nx, ny, nz = score.shape
    plane = ny*nz
    size = score.size
    values = score.ravel()
    order = np.argsort(values, kind="stable")[::-1].tolist()
    parent = [-1]*size
    parity = [0]*size
    population = [1]*size
    found = [None, None]

    def find(site):
        if parent[site] != site:
            root, shift = find(parent[site])
            parent[site] = root
            parity[site] ^= shift
        return parent[site], parity[site]

    for site in order:
        parent[site] = site
        x, rest = divmod(site, plane)
        y, z = divmod(rest, nz)
        for neighbor, sign in (
            (((x+1) % nx)*plane+rest, int(x == nx-1)),
            (((x-1) % nx)*plane+rest, int(x == 0)),
            (x*plane+((y+1) % ny)*nz+z, 0),
            (x*plane+((y-1) % ny)*nz+z, 0),
            (x*plane+y*nz+(z+1) % nz, 2*int(z == nz-1)),
            (x*plane+y*nz+(z-1) % nz, 2*int(z == 0)),
        ):
            if parent[neighbor] == -1:
                continue
            left, left_sign = find(site)
            right, right_sign = find(neighbor)
            difference = left_sign ^ right_sign ^ sign
            if left == right:
                for axis, flag in enumerate((1, 2)):
                    if difference & flag and found[axis] is None:
                        found[axis] = float(values[site])
                if found[0] is not None and found[1] is not None:
                    return dict(zip("xz", found))
            else:
                if population[left] < population[right]:
                    left, right = right, left
                parent[right] = left
                parity[right] = difference
                population[left] += population[right]
    raise AssertionError("both axial cycles must exist at the minimum score")


def frame(score, amplitude):
    tolerance = 8*np.finfo(np.float32).eps*max(amplitude, float(np.max(np.abs(score))))
    quantiles = np.quantile(score, 1-np.array(FRACTIONS))
    cache = {}
    diagnostics = {}
    cuts = [(f"q{int(100*q)}", value) for q, value in zip(FRACTIONS, quantiles)]
    cuts += [(f"a{int(100*a)}", a*amplitude) for a in LEVELS]
    for label, threshold in cuts:
        mask = score >= threshold-tolerance
        key = np.packbits(mask).tobytes()
        if key not in cache:
            cache[key] = measure_mask(mask, CHARACTERS)
        diagnostics[label] = {**cache[key], "threshold": float(threshold)}
    return diagnostics


def compare(scores, shear, amplitude):
    measured = frame(scores, amplitude)
    exact = frame(shear, amplitude)
    bound = float(np.max(np.abs(scores-shear)))
    measured_limits = odd_bottlenecks(scores)
    # Every active layer of the pure shear already supports both odd cycles.
    exact_bottleneck = float(np.max(shear))
    gaps = {axis: level-exact_bottleneck for axis, level in measured_limits.items()}
    assert max(map(abs, gaps.values())) <= bound + 2e-6
    return {
        "thresholds": measured,
        "exact_shear_thresholds": exact,
        "odd_bottleneck": measured_limits,
        "exact_odd_bottleneck": exact_bottleneck,
        "odd_bottleneck_departure": gaps,
        "score_departure_linf": bound,
    }


def first_frame(records, field, predicate):
    for row in records:
        if predicate(row["measurements"][field]):
            return row["time"]
    return None


def summarize(records, fields, crossing):
    summary = {}
    for field in fields:
        events = {}
        for cut in ("q10", "q20", "q30", "a45", "a65", "a82"):
            events[cut] = {
                "first_rank_below_exact": first_frame(records, field, (
                    lambda obs: obs["thresholds"][cut]["ambient_winding_rank"]
                                   < obs["exact_shear_thresholds"][cut]["ambient_winding_rank"]
                )),
                "first_rank_above_exact": first_frame(records, field, (
                    lambda obs: obs["thresholds"][cut]["ambient_winding_rank"]
                                   > obs["exact_shear_thresholds"][cut]["ambient_winding_rank"]
                )),
                "first_eligible_x": first_frame(records, field, (
                    lambda obs: (obs["thresholds"][cut]["compatible_fraction"]["x"] or 0.) > 0
                )),
                "first_eligible_z": first_frame(records, field, (
                    lambda obs: (obs["thresholds"][cut]["compatible_fraction"]["z"] or 0.) > 0
                )),
                "first_all_eligible_x": first_frame(records, field, (
                    lambda obs: obs["thresholds"][cut]["compatible_fraction"]["x"] == 1
                )),
                "first_all_eligible_z": first_frame(records, field, (
                    lambda obs: obs["thresholds"][cut]["compatible_fraction"]["z"] == 1
                )),
                "first_y_winding": first_frame(records, field, (
                    lambda obs: any(v[1] for v in obs["thresholds"][cut]["ambient_winding_basis"])
                )),
            }
        summary[field] = events
    times = np.array([row["time"] for row in records])
    observations = {"initial": int(0), "final": len(times)-1}
    if crossing is not None:
        for offset in (-1., 0., 1., 2.):
            i = np.searchsorted(times, crossing+offset)
            if i < len(times):
                observations[f"cross{offset:+g}"] = int(i)
    return summary, observations


def analyze(label):
    name = ROOT/f"fluid42_onset_{label}"
    meta = json.loads(name.with_suffix(".json").read_text(encoding="utf-8"))
    with np.load(name.with_suffix(".npz"), allow_pickle=False) as archive:
        scores = archive["scores"]
        exact = archive["exact_shear_signed_y"]
        branches = archive["branches"].tolist()
        fields = archive["fields"].tolist()
        times = archive["times"].tolist()
    assert scores.shape[:3] == (len(branches), len(times), len(fields))
    assert fields == ["signed_omega_z", "omega_magnitude"]
    assert np.array_equal(scores[0, 0], scores[1, 0])
    assert np.array_equal(scores[0, 0], scores[2, 0])
    amplitude = (40./4)*np.exp(-.5*(FILTER_LENGTH*4)**2)
    output = {"name": label, "solver_grid": meta["grid"], "seed": meta["seed"],
              "score_grid": scores.shape[3:], "initial_relative_velocity": meta["amplitude"],
              "filter_length": FILTER_LENGTH, "base_amplitude": amplitude, "branches": {}}
    for bi, branch in enumerate(branches):
        history = meta["branches"][branch]
        assert len(history["snapshots"]) == len(times)
        rows = []
        for ti, (time, physical) in enumerate(zip(times, history["snapshots"])):
            assert abs(physical["time"]-time) < 1e-10
            signed = np.broadcast_to(exact[bi, ti][None, :, None], scores.shape[3:])
            references = (signed, abs(signed))
            seen = {field: compare(scores[bi, ti, fi], references[fi], amplitude)
                    for fi, field in enumerate(fields)}
            rows.append({"time": time, "spanwise_departure": physical["spanwise_mode_rms_over_base"],
                         "measurements": seen})
        crossing = history["first_spanwise_crossing"]
        summary, selected = summarize(rows, fields, crossing)
        output["branches"][branch] = {"spanwise_crossing": crossing, "events": summary,
                                      "selected_indices": selected, "frames": rows}
    return output


def verify():
    rng = np.random.default_rng(42)
    for _ in range(10):
        array = rng.integers(0, 6, size=(5, 6, 7))
        checked = dict.fromkeys("xz")
        for level in sorted(np.unique(array), reverse=True):
            measured = measure_mask(array >= level, CHARACTERS)["compatible_fraction"]
            for axis in checked:
                if measured[axis] < 1 and checked[axis] is None:
                    checked[axis] = level
        assert odd_bottlenecks(array) == checked
    slab = np.broadcast_to(np.array([1., 0., -1.])[None, :, None], (5, 3, 5))
    assert odd_bottlenecks(slab) == {"x": 1., "z": 1.}


def enrich(result):
    """Derive timing summaries from the saved frame records."""
    for trajectory in result["branches"].values():
        rows = trajectory["frames"]
        events, selected = summarize(
            rows, ("signed_omega_z", "omega_magnitude"), trajectory["spanwise_crossing"],
        )
        trajectory["events"] = events
        trajectory["selected_indices"] = selected
        times = np.array([row["time"] for row in rows])
        signed = [row["measurements"]["signed_omega_z"] for row in rows]
        x = [row["thresholds"]["a65"]["compatible_fraction"]["x"] for row in signed]
        first_time = events["signed_omega_z"]["a65"]["first_all_eligible_x"]
        early = (times >= .8) & (times <= 2.4)
        amplitude = np.array([row["spanwise_departure"] for row in rows])
        vorticity = np.array([row["score_departure_linf"] for row in signed])
        detail = {
            "first_x_fully_eligible": first_time,
            "early_velocity_exponential_fit": float(np.polyfit(times[early], np.log(amplitude[early]), 1)[0]),
            "early_vorticity_exponential_fit": float(np.polyfit(times[early], np.log(vorticity[early]), 1)[0]),
        }
        if first_time is not None:
            first = times.tolist().index(first_time)
            detail["spanwise_departure_at_first_x_fully_eligible"] = amplitude[first]
            detail["first_x_eligibility_persists_to_end"] = all(fraction == 1 for fraction in x[first:])
            if trajectory["spanwise_crossing"] is not None:
                detail["delay_after_velocity_crossing"] = first_time-trajectory["spanwise_crossing"]
        trajectory["amplitude_cut_summary"] = detail
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("label", nargs="*")
    parser.add_argument("--combine", action="store_true",
                        help="combine existing per-run analysis files")
    args = parser.parse_args()
    verify()
    labels = args.label or ["seed27", "seed94", "fine27", "fine94"]
    if args.combine:
        results = [json.loads((ROOT / f"fluid42_onset_topology_{label}.json").read_text(
            encoding="utf-8"))[0] for label in labels]
    else:
        results = [analyze(label) for label in labels]
    results = [enrich(result) for result in results]
    output = (ROOT / f"fluid42_onset_topology_{labels[0]}.json" if len(labels) == 1
              else Path(__file__).with_suffix(".json"))
    output.write_text(json.dumps(results, separators=(",", ":"))+"\n", encoding="utf-8")
    for run in results:
        for branch, trajectory in run["branches"].items():
            print(run["name"], branch, trajectory["spanwise_crossing"],
                  trajectory["events"]["signed_omega_z"]["a65"], flush=True)
