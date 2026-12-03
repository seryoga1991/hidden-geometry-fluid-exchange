"""Three-dimensional controls of helicity and filtered circulation transfer."""

import argparse
import json
from pathlib import Path

import numpy as np

from fluid39_3d_check import TaylorGreen


class LiftComparison(TaylorGreen):
    def __init__(self, size, reynolds, initial_flow):
        super().__init__(size, reynolds)
        self.initial_flow = initial_flow
        self.weight = np.full((1, 1, size // 2 + 1), 2.)
        self.weight[..., (0, -1)] = 1.

    def initial(self):
        tg = super().initial()
        if self.initial_flow == "tg":
            return tg
        if self.initial_flow == "phase":
            # The conjugate coefficient at negative k_z is implicit.
            tg[:, 1, 1, 1] *= 1j
            return tg
        if self.initial_flow in {"mixed", "beltrami"}:
            angle = np.pi/12 if self.initial_flow == "mixed" else 0
            curl_tg = self.vorticity(tg) / np.sqrt(3)
            plus = (tg + curl_tg) / np.sqrt(2)
            minus = (tg - curl_tg) / np.sqrt(2)
            return np.cos(angle)*plus + np.sin(angle)*minus

        coord = 2*np.pi*np.arange(self.size)/self.size
        x, y, z = np.meshgrid(coord, coord, coord, indexing="ij", sparse=True)
        if self.initial_flow == "wave":
            profile = np.cos(x+y+z) / np.sqrt(2)
            state = np.array([profile, -profile, np.zeros_like(profile)]) / np.sqrt(2)
            return self.transform(state) * self.keep
        if self.initial_flow == "abc":
            state = np.stack(np.broadcast_arrays(
                np.sin(z)+np.cos(y), np.sin(x)+np.cos(z), np.sin(y)+np.cos(x)
            )) / np.sqrt(12)
            return self.transform(state) * self.keep

        # Wavevectors p=(1,0,0), q=(0,1,1), and r=p+q.
        axial = np.sin(x+y+z)/np.sqrt(2)
        state = np.stack(np.broadcast_arrays(np.cos(y+z), np.cos(x)+axial, -axial))
        direction = 1 if self.initial_flow == "triad_plus" else -1
        return direction * self.transform(state) * self.keep / np.sqrt(6)

    def inner(self, a, b):
        return float(np.sum(self.weight * (a.conj()*b).real) / self.size**6)

    def gaussian_observation(self, coeff, transfer, length):
        gauss = np.exp(-length**2*self.k2/2)
        filtered = coeff * gauss
        stress_force = transfer * gauss - self.nonlinearity(filtered)
        # The gradient part of the unprojected force integrates to zero on loops.
        assert abs(self.inner(filtered, self.nonlinearity(filtered))) < 1e-12

        # Squares of side 2*length in every coordinate plane at every grid center.
        # Convolution by their area measure turns the curl into exact circulation.
        windows = np.sinc(self.k*length/np.pi)
        area = 4*length**2
        squares = area * windows[[1, 2, 0]] * windows[[2, 0, 1]]
        circulation = squares * self.vorticity(filtered)
        circulation_source = squares * self.vorticity(stress_force)
        return {
            "length": length,
            "energy_flux": -self.inner(filtered, stress_force),
            "rms_circulation": np.sqrt(self.inner(circulation, circulation)/3),
            "rms_circulation_source": np.sqrt(self.inner(circulation_source, circulation_source)/3),
        }

    def diagnostics(self, coeff, time):
        curl = self.vorticity(coeff)
        transfer = self.nonlinearity(coeff)
        speed_sq = self.inner(coeff, coeff)
        vorticity_sq = self.inner(curl, curl)
        helicity = self.inner(coeff, curl)
        initial = self.initial()
        exact_error = None
        if self.initial_flow in {"wave", "abc", "beltrami"}:
            predicted = initial * np.exp(-time*self.viscosity*self.k2)
            exact_error = np.sqrt(self.inner(coeff-predicted, coeff-predicted))
        edge = np.max(abs(self.k), axis=0) > self.size/4
        return {
            "time": time,
            "energy": speed_sq/2,
            "helicity": helicity,
            "relative_helicity": helicity / np.sqrt(speed_sq*vorticity_sq),
            "dissipation": self.viscosity*vorticity_sq,
            "edge_energy_fraction": self.inner(coeff, edge*coeff)/speed_sq,
            "kinetic_energy_advection_error": self.inner(coeff, transfer),
            "helicity_advection_error": self.inner(curl, transfer),
            "exact_velocity_error": exact_error,
            "observations": [self.gaussian_observation(coeff, transfer, length) for length in (.25, .40, .65)],
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=64)
    parser.add_argument("--reynolds", type=float, default=250)
    parser.add_argument("--step", type=float, default=.04)
    parser.add_argument("--time", type=float, default=6.)
    parser.add_argument("--initial", required=True, choices=(
        "tg", "phase", "mixed", "beltrami", "wave", "abc", "triad_plus", "triad_minus"
    ))
    args = parser.parse_args()
    targets = sorted(set((0., args.time, *(t for t in (2., 4., 6.) if t < args.time))))
    simulation = LiftComparison(args.size, args.reynolds, args.initial)
    result = simulation.run(args.step, targets)
    result["initial"] = args.initial
    tag = f"_{args.initial}_{args.size}_dt{args.step:g}".replace(".", "p")
    Path(__file__).with_name(f"fluid40_3d{tag}.json").write_text(
        json.dumps(result, indent=2)+"\n", encoding="utf-8"
    )
    print(json.dumps(result), flush=True)
