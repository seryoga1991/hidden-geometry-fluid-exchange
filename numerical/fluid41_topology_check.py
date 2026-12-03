"""Independent seam-sign checks for the three-dimensional diagnostics."""

import itertools
import json
import time
from pathlib import Path

import numpy as np

from fluid41_topology import character_name, excursion, measure_mask, rms_excursion


def signed_reference(mask, character):
    """Directly try both signs via seam-bond constraints, without integer lifts."""
    assign = {}
    sizes = []
    compatible_sites = 0
    for seed in zip(*np.where(mask)):
        if seed in assign:
            continue
        sites = [seed]
        assign[seed] = 1
        coherent = True
        for site in sites:
            for axis, step in itertools.product(range(3), (-1, 1)):
                target = list(site)
                target[axis] += step
                wraps = target[axis] < 0 or target[axis] >= mask.shape[axis]
                target[axis] %= mask.shape[axis]
                target = tuple(target)
                if not mask[target]:
                    continue
                sign = -assign[site] if wraps and character[axis] else assign[site]
                if target not in assign:
                    assign[target] = sign
                    sites.append(target)
                elif assign[target] != sign:
                    coherent = False
        sizes.append(len(sites))
        if coherent:
            compatible_sites += len(sites)
    return len(sizes), compatible_sites / sum(sizes) if sizes else None


def mask_cases():
    n = 12
    shape = (n, n, n)
    characters = ((1, 0, 0), (0, 0, 1), (1, 0, 1))
    empty = np.zeros(shape, dtype=bool)
    full = ~empty
    slab = empty.copy()
    slab[:, 2:5, :] = True
    seam_blob = empty.copy()
    seam_blob[[n-1, 0, 1], 3:6, 3:6] = True
    x_ring = empty.copy()
    x_ring[:, 4, 4] = True
    x_ring[3:5, 6:8, 6:8] = True

    def helix(horizontal_steps):
        test = empty.copy()
        for z in range(n):
            for shift in range(horizontal_steps + 1):
                test[(horizontal_steps*z + shift) % n, 4, z] = True
        return test

    exact = [
        ("empty", empty, 0, 0, [None, None, None]),
        ("ambient_torus", full, 1, 3, [0, 0, 0]),
        ("slab_xy_normal_y", slab, 1, 2, [0, 0, 0]),
        ("blob_crossing_x_seam", seam_blob, 1, 0, [1, 1, 1]),
        ("x_ring_with_isolated_blob", x_ring, 2, 1, [.4, 1, .4]),
        ("diagonal_x_z", helix(1), 1, 1, [0, 0, 1]),
        ("double_x_single_z", helix(2), 1, 1, [1, 0, 0]),
    ]
    output = {}
    for name, mask, components, rank, compatible in exact:
        got = measure_mask(mask, characters)
        assert got["components"] == components, (name, got)
        assert got["ambient_winding_rank"] == rank, (name, got)
        assert list(got["compatible_fraction"].values()) == compatible, (name, got)
        output[name] = got
    return output


def random_seam_controls():
    rng = np.random.default_rng(4113)
    characters = tuple(itertools.product((0, 1), repeat=3))
    for index in range(90):
        shape = (4 + index % 3, 5, 6)
        mask = rng.random(shape) < (.08 + .036*(index % 25))
        measured = measure_mask(mask, characters)
        for character in characters:
            component_count, fraction = signed_reference(mask, character)
            assert component_count == measured["components"]
            assert fraction == measured["compatible_fraction"][character_name(character)]
        shifted = measure_mask(np.roll(mask, (1, 2, -2), (0, 1, 2)), characters)
        fields = ("coverage", "components", "ambient_winding_rank", "compatible_fraction")
        for field in fields:
            assert measured[field] == shifted[field], (field, measured, shifted)
    return 90 * len(characters)


def check_fields():
    rng = np.random.default_rng(412)
    n = 32
    laminar = np.broadcast_to(np.sin(4*2*np.pi*np.arange(n)/n)[None, :, None], (n, n, n))
    lean = excursion(laminar)
    assert excursion(5*laminar + 2)["0.2"]["coverage"] == lean["0.2"]["coverage"]
    assert all(value["ambient_winding_rank"] == 2 for value in lean.values())
    signed = excursion(np.zeros_like(laminar))
    assert signed["0.2"]["coverage"] == 1
    shear_rms = rms_excursion(laminar)
    assert shear_rms["coverage"] == rms_excursion(4*laminar)["coverage"] == .125
    assert rms_excursion(np.zeros_like(laminar))["coverage"] == 0
    start = time.perf_counter()
    for _ in range(20):
        noisy = rng.normal(size=(n, n, n))
        excursion(noisy)
    return {"shear": lean, "constant": signed, "shear_rms": shear_rms,
            "time_20_cubical_32_fields": time.perf_counter() - start}


if __name__ == "__main__":
    results = {
        "exact": mask_cases(),
        "random_seam_characters": random_seam_controls(),
        "fields": check_fields(),
    }
    Path(__file__).with_suffix(".json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print("Passing comparisons:", results["random_seam_characters"])
    print("20 32^3 fields:", results["fields"]["time_20_cubical_32_fields"])
