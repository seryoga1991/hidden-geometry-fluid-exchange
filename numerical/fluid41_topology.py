"""Periodic 3D excursion connectivity and sign obstruction under flat matching."""

import numpy as np


def insert_winding(basis, winding):
    """Keep independent integer vectors for the image in real ambient H1."""
    if not any(winding) or len(basis) == 3:
        return
    a, b, c = winding
    if not basis:
        basis.append(winding)
        return
    d, e, f = basis[0]
    cross = (b*f - c*e, c*d - a*f, a*e - b*d)
    if len(basis) == 1:
        if any(cross):
            basis.append(winding)
        return
    g, h, i = basis[1]
    if sum(u*v for u, v in zip(cross, (g, h, i))):
        basis.append(winding)


def character_name(character):
    return "".join(axis for axis, twist in zip("xyz", character) if twist) or "trivial"


def measure_mask(mask, characters=((1, 0, 0), (0, 0, 1)), return_eligible=False):
    """Measure a six-neighbor graph on a 3D torus.

    Compatible fractions are measured by selected sites, rather than by
    components. The sign of a loop of winding k is (-1) ** (character dot k).
    """
    selected = np.asarray(mask, dtype=bool)
    if selected.ndim != 3 or min(selected.shape) < 3:
        raise ValueError("the excursion grid requires three periodic axes of length at least 3")
    chars = tuple(tuple(twist) for twist in characters)
    if any(len(twist) != 3 or not all(value in (0, 1) for value in twist) for twist in chars):
        raise ValueError("characters are triples of 0 or 1")
    nx, ny, nz = selected.shape
    plane = ny * nz
    active = selected.ravel().tolist()
    lifts = [None] * len(active)
    basis = []
    sizes = []
    winding_components = 0
    compatible_sites = [0] * len(chars)
    compatible_components = [0] * len(chars)
    allowed_sites = [np.zeros(len(active),dtype=bool) for _ in chars] if return_eligible else None
    for seed, enabled in enumerate(active):
        if not enabled or lifts[seed] is not None:
            continue
        x, rest = divmod(seed, plane)
        y, z = divmod(rest, nz)
        lifts[seed] = (x, y, z)
        queue = [seed]
        winding_found = False
        parities = set()
        for point in queue:
            x, rest = divmod(point, plane)
            y, z = divmod(rest, nz)
            a, b, c = lifts[point]
            for neighbor, lift in (
                ((x + 1) % nx * plane + rest, (a + 1, b, c)),
                ((x - 1) % nx * plane + rest, (a - 1, b, c)),
                (x * plane + (y + 1) % ny * nz + z, (a, b + 1, c)),
                (x * plane + (y - 1) % ny * nz + z, (a, b - 1, c)),
                (x * plane + y * nz + (z + 1) % nz, (a, b, c + 1)),
                (x * plane + y * nz + (z - 1) % nz, (a, b, c - 1)),
            ):
                if not active[neighbor]:
                    continue
                known = lifts[neighbor]
                if known is None:
                    lifts[neighbor] = lift
                    queue.append(neighbor)
                elif known != lift:
                    winding = (
                        (lift[0] - known[0]) // nx,
                        (lift[1] - known[1]) // ny,
                        (lift[2] - known[2]) // nz,
                    )
                    insert_winding(basis, winding)
                    parities.add(tuple(value % 2 for value in winding))
                    winding_found = True
        size = len(queue)
        sizes.append(size)
        winding_components += winding_found
        for index, character in enumerate(chars):
            if all(sum(a*b for a, b in zip(character, parity)) % 2 == 0
                   for parity in parities):
                compatible_sites[index] += size
                compatible_components[index] += 1
                if allowed_sites is not None:
                    allowed_sites[index][queue] = True
    count = sum(sizes)
    result = {
        "coverage": count / len(active),
        "components": len(sizes),
        "largest_share_of_excursion": max(sizes) / count if count else 0.,
        "components_with_winding": winding_components,
        "ambient_winding_rank": len(basis),
        "ambient_winding_basis": basis,
        "compatible_fraction": {
            character_name(character): compatible_sites[index] / count if count else None
            for index, character in enumerate(chars)
        },
        "compatible_components": {
            character_name(character): compatible_components[index]
            for index, character in enumerate(chars)
        },
    }
    if allowed_sites is not None:
        result["compatible_mask"] = {
            character_name(character): allowed_sites[index].reshape(selected.shape)
            for index, character in enumerate(chars)
        }
    return result


def excursion(score, fractions=(.1, .2, .3), characters=((1, 0, 0), (0, 0, 1))):
    """Measure each upper-quantile excursion. Threshold ties are retained."""
    field = np.asarray(score, dtype=float)
    if field.ndim != 3 or min(field.shape) < 3 or not np.isfinite(field).all():
        raise ValueError("score must be a finite three-dimensional grid")
    fractions = tuple(fractions)
    if not fractions or any(not 0 < frac < 1 for frac in fractions):
        raise ValueError("fractions must be strictly between zero and one")
    characters = tuple(characters)
    levels = np.quantile(field, [1 - fraction for fraction in fractions])
    tolerance = 1e-12 * float(np.ptp(field))
    result = {}
    for fraction, level in zip(fractions, levels):
        stats = measure_mask(field >= level - tolerance, characters)
        stats["threshold"] = float(level)
        stats["target_fraction"] = float(fraction)
        result[str(fraction)] = stats
    return result


def rms_excursion(score, multiplier=1.1, characters=((1, 0, 0), (0, 0, 1))):
    """Measure an amplitude-based counterpart to fixed upper-quantile coverage."""
    field = np.asarray(score, dtype=float)
    if field.ndim != 3 or min(field.shape) < 3 or not np.isfinite(field).all():
        raise ValueError("score must be a finite three-dimensional grid")
    if not np.isfinite(multiplier) or multiplier <= 0:
        raise ValueError("the RMS multiplier must be positive and finite")
    rms = float(np.sqrt(np.mean(field**2)))
    threshold = multiplier * rms
    stats = measure_mask(field >= threshold if rms else np.zeros_like(field, dtype=bool), characters)
    return {**stats, "threshold": threshold, "rms": rms, "threshold_rms": multiplier}
