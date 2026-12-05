"""Two release protocols at a stationary Burgers shock, in physical layer coordinates."""
import json
import math
from pathlib import Path


def record():
    masses = []
    right = []
    for j in range(24000):
        z = -12 + (j + 0.5) * 0.001
        masses.append(math.cosh(z) ** -4)
        right.append((1 + math.tanh(z)) / 2)
    total = math.fsum(masses)
    marginal = math.fsum(w * p for w, p in zip(masses, right)) / total
    shared = math.fsum(w * 2 * p * (1 - p) for w, p in zip(masses, right)) / total
    resampled = 2 * marginal * (1 - marginal)
    assert abs(shared - 2 / 5) < 1e-12 and abs(resampled - 1 / 2) < 1e-12
    return dict(marginal_right=marginal, shared_launch_split=shared,
                resampled_launch_split=resampled, normalized_marked_loss=shared / 2)


if __name__ == "__main__":
    report = json.dumps(record(), indent=2)
    Path(__file__).with_name("shock_pairs.json").write_text(report + "\n", encoding="utf-8")
    print(report)
