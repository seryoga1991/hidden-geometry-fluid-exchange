"""Verify the finite signed-ring response and its continuum static limit."""

import json
from pathlib import Path

import numpy as np

from fluid42_feedback import GAMMA, STIFFNESS


def static_ratio(sites):
    indices = np.arange(sites)
    step = 2*np.pi/sites
    edge = np.zeros((sites, sites))
    edge[indices, (indices+1) % sites] = 1
    edge[indices, indices] = -1
    edge[-1, -1] = 1
    laplacian = edge.T@edge/step**2
    response = np.linalg.solve(GAMMA*np.eye(sites)+STIFFNESS*laplacian,
                               np.ones(sites))
    return {
        "sites": sites,
        "lowest_odd_eigenvalue": float(4*np.sin(np.pi/(2*sites))**2/step**2),
        "static_odd_even_ratio": float(GAMMA*np.mean(response)),
    }


if __name__ == "__main__":
    length = np.pi*np.sqrt(GAMMA/STIFFNESS)
    result = {
        "continuum_ratio": float(1-np.tanh(length)/length),
        "ring_refinement": [static_ratio(n) for n in (8,12,24,48,96,192,384)],
    }
    Path(__file__).with_name("fluid42_feedback_graph_refinement.json").write_text(
        json.dumps(result, indent=2)+"\n", encoding="utf-8",
    )
