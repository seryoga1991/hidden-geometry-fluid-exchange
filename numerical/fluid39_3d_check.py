"""Exploratory decay of 3-D Taylor--Green flow and local lifted flux."""

import json
from pathlib import Path

import numpy as np


class TaylorGreen:
    def __init__(self, size, reynolds):
        self.size = size
        self.axes = (-3, -2, -1)
        self.grid = (size,) * 3
        full = np.fft.fftfreq(size) * size
        half = np.fft.rfftfreq(size) * size
        self.k = np.array(np.meshgrid(full, full, half, indexing="ij"))
        self.k2 = np.sum(self.k**2, axis=0)
        self.inv_k2 = np.zeros_like(self.k2)
        np.divide(1, self.k2, where=self.k2 > 0, out=self.inv_k2)
        self.keep = np.max(np.abs(self.k), axis=0) < size / 3
        self.reynolds = reynolds
        self.viscosity = reynolds**-1

    def transform(self, field):
        return np.fft.rfftn(field, axes=self.axes)

    def physical(self, coeff):
        return np.fft.irfftn(coeff, s=self.grid, axes=self.axes)

    def initial(self):
        coord = 2*np.pi*np.arange(self.size)/self.size
        x, y, z = np.meshgrid(coord, coord, coord, indexing="ij", sparse=True)
        u = np.sin(x) * np.cos(y) * np.cos(z)
        v = -np.cos(x) * np.sin(y) * np.cos(z)
        return self.transform(np.broadcast_arrays(u, v, np.zeros_like(u))) * self.keep

    @staticmethod
    def cross(a, b):
        a_x, a_y, a_z = a
        b_x, b_y, b_z = b
        return np.array([a_y*b_z - a_z*b_y, a_z*b_x - a_x*b_z, a_x*b_y - a_y*b_x])

    def vorticity(self, coeff):
        return 1j * self.cross(self.k, coeff)

    def nonlinearity(self, coeff):
        physical = self.physical(coeff)
        omega = self.physical(self.vorticity(coeff))
        product = self.transform(self.cross(physical, omega)) * self.keep
        return product - self.k * (np.sum(self.k * product, axis=0) * self.inv_k2)

    @staticmethod
    def share(score, values, fraction=0.1):
        count = round(score.size * fraction)
        selection = np.argpartition(score.ravel(), -count)[-count:]
        return float(np.sum(values.ravel()[selection]) / np.sum(values))

    def diagnostics(self, coeff, time, length=0.32):
        velocity = self.physical(coeff)
        vorticity = self.physical(self.vorticity(coeff))
        gauss = np.exp(-length**2*self.k2/2)
        filtered = self.physical(coeff * gauss)
        gradient = self.physical(1j * coeff[:, None] * self.k[None, :] * gauss)
        strain = (gradient + np.swapaxes(gradient, 0, 1)) / 2
        stress = self.physical(self.transform(velocity[:, None] * velocity[None, :]) * gauss)
        stress -= filtered[:, None] * filtered[None, :]
        flux = -np.einsum("ijxyz,ijxyz->xyz", strain, stress)
        positive = np.maximum(0, flux)
        assert np.sum(positive) > 0
        strain_size = np.sqrt(np.einsum("ijxyz,ijxyz->xyz", strain, strain))
        covariance_trace = np.einsum("iixyz->xyz", stress)
        for component in range(3):
            stress[component, component] -= covariance_trace/3
        covariance_size = np.sqrt(np.einsum("ijxyz,ijxyz->xyz", stress, stress))
        filtered_vort = self.physical(self.vorticity(coeff) * gauss)
        vort_size = np.sqrt(np.sum(filtered_vort**2, axis=0))
        direct = -np.mean(np.sum(filtered * self.physical(self.nonlinearity(coeff) * gauss), axis=0))
        assert abs(float(np.mean(flux)) - direct) < 2e-10
        return {
            "time": time,
            "filter_length": length,
            "energy": float(np.mean(np.sum(velocity**2, axis=0)) / 2),
            "dissipation": float(self.viscosity*np.mean(np.sum(vorticity**2, axis=0))),
            "mean_flux": float(np.mean(flux)),
            "direct_mean_flux": float(direct),
            "positive_flux_fraction_top_strain": self.share(strain_size, positive),
            "positive_flux_fraction_top_vorticity": self.share(vort_size, positive),
            "positive_flux_fraction_top_unsigned_strain_covariance": self.share(
                strain_size*covariance_size, positive
            ),
            "positive_flux_fraction_all_forward": float(np.mean(flux > 0)),
            "edge_energy_fraction": float(
                np.mean(np.sum(self.physical(coeff * (np.max(np.abs(self.k), axis=0) > self.size/4))**2, axis=0))
                / np.mean(np.sum(velocity**2, axis=0))
            ),
        }

    def run(self, time_step, measurement_times):
        coeff = self.initial()
        solution = []
        time = 0.0
        rate = -self.viscosity*self.k2
        propagator = np.exp(rate*time_step)
        half_step = np.exp(rate*time_step/2)
        for target in measurement_times:
            while time + time_step/2 < target:
                # Classical fourth-order integrating-factor Runge--Kutta.
                a = self.nonlinearity(coeff)
                b = self.nonlinearity(half_step*(coeff + time_step*a/2))
                c = self.nonlinearity(half_step*coeff + time_step*b/2)
                d = self.nonlinearity(propagator*coeff + time_step*half_step*c)
                coeff = (
                    propagator*(coeff + time_step*a/6)
                    + time_step*half_step*(b+c)/3
                    + time_step*d/6
                )
                time += time_step
            assert abs(time - target) < 1e-8
            solution.append(self.diagnostics(coeff, target))
        return {"grid": self.size, "reynolds": self.reynolds, "step": time_step,
                "diagnostics": solution}


if __name__ == "__main__":
    measurements = (2.0, 6.0, 8.0)
    cases = [(32, 25, .04), (40, 250, .04), (64, 250, .04), (64, 250, .02)]
    results = []
    for size, reynolds, step in cases:
        result = TaylorGreen(size, reynolds).run(step, measurements)
        results.append(result)
        Path(__file__).with_suffix(".json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(result), flush=True)
