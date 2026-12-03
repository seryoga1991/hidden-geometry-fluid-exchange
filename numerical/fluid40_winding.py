"""Periodic six-neighbor excursion connectivity and ambient winding in 3-D."""

import argparse
import json
from pathlib import Path

import numpy as np

from fluid40_3d_check import LiftComparison


def insert(basis, winding):
    """Keep independent integer winding vectors in R^3."""
    if winding == (0, 0, 0) or len(basis) == 3:
        return
    if not basis:
        basis.append(winding)
        return
    a, b, c = basis[0]
    d, e, f = winding
    if len(basis) == 1:
        if (b*f - c*e, c*d - a*f, a*e - b*d) != (0, 0, 0):
            basis.append(winding)
        return
    g, h, i = basis[1]
    if a*(h*f - i*e) + b*(i*d - g*f) + c*(g*e - h*d) != 0:
        basis.append(winding)


def graph_topology(mask):
    """Rank image of graph 1-cycles in H_1(T^3), not its full graph Betti_1."""
    n = mask.shape[0]
    if mask.shape != (n, n, n):
        raise ValueError("use a cubic grid")
    active = mask.ravel().tolist()
    lifts = [None] * len(active)
    graph_rank = []
    sizes = []
    ambient = []
    for seed, enabled in enumerate(active):
        if not enabled or lifts[seed] is not None:
            continue
        x, rest = divmod(seed, n*n)
        y, z = divmod(rest, n)
        lifts[seed] = (x, y, z)
        queue = [seed]
        basis = []
        cursor = 0
        while cursor < len(queue):
            point = queue[cursor]
            cursor += 1
            x, rest = divmod(point, n*n)
            y, z = divmod(rest, n)
            a, b, c = lifts[point]
            for neighbor, lift in (
                (((x+1) % n * n+y)*n+z, (a+1, b, c)),
                (((x-1) % n * n+y)*n+z, (a-1, b, c)),
                ((x*n+(y+1) % n)*n+z, (a, b+1, c)),
                ((x*n+(y-1) % n)*n+z, (a, b-1, c)),
                ((x*n+y)*n+(z+1) % n, (a, b, c+1)),
                ((x*n+y)*n+(z-1) % n, (a, b, c-1)),
            ):
                if not active[neighbor]:
                    continue
                known = lifts[neighbor]
                if known is None:
                    lifts[neighbor] = lift
                    queue.append(neighbor)
                elif known != lift:
                    winding = tuple((left-right)//n for left, right in zip(lift, known))
                    insert(basis, winding)
                    insert(ambient, winding)
        sizes.append(len(queue))
        graph_rank.append(len(basis))
    count = sum(sizes)
    return {
        "coverage": count/len(active),
        "components": len(sizes),
        "largest_share_of_excursion": max(sizes)/count if count else 0.,
        "components_with_winding": sum(r > 0 for r in graph_rank),
        "ambient_winding_rank": len(ambient),
    }


def verify():
    mask = np.zeros((8, 8, 8), dtype=bool)
    assert graph_topology(mask)["components"] == 0
    mask[[7, 0, 1], 3:5, 3:5] = True
    blob = graph_topology(mask)
    assert blob["components"] == 1 and blob["ambient_winding_rank"] == 0
    mask[:, 4, 4] = True
    assert graph_topology(mask)["ambient_winding_rank"] == 1
    mask[0, :, 4] = True
    assert graph_topology(mask)["ambient_winding_rank"] == 2
    mask[0, 0, :] = True
    assert graph_topology(mask)["ambient_winding_rank"] == 3


class LiftWinding(LiftComparison):
    def diagnostics(self, coeff, time):
        gauss = np.exp(-.4**2*self.k2/2)
        filtered = self.physical(self.vorticity(coeff) * gauss)
        # A coarser measured sample grid, preserving the same filter width.
        score = np.sqrt(np.sum(filtered**2, axis=0))[::2, ::2, ::2]
        topology = {}
        for fraction in (.10, .20, .30):
            threshold = np.quantile(score, 1 - fraction)
            # Include ties, which occur in exact single-wave geometries.
            mask = score >= threshold - 1e-12*np.max(score)
            topology[str(fraction)] = graph_topology(mask)
        return {"time": time, "filter_length": .4, "spacing": 4*np.pi/self.size,
                "excursions": topology}


if __name__ == "__main__":
    verify()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=64)
    parser.add_argument("--time", type=float, default=0.)
    parser.add_argument("--initial", required=True, choices=(
        "tg", "phase", "mixed", "beltrami", "wave", "abc", "triad_plus", "triad_minus"
    ))
    args = parser.parse_args()
    targets = sorted({0., args.time})
    result = LiftWinding(args.size, 250, args.initial).run(.04, targets)
    result["initial"] = args.initial
    Path(__file__).with_name(f"fluid40_winding_{args.initial}_{args.size}.json").write_text(
        json.dumps(result, indent=2)+"\n", encoding="utf-8"
    )
    print(json.dumps(result), flush=True)
