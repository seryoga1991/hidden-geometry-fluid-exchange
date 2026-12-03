"""Forced triply periodic Navier–Stokes comparison at fixed sinusoidal forcing."""

import argparse
import json
from pathlib import Path

import numpy as np

from fluid39_3d_check import TaylorGreen


ROOT = Path(__file__).resolve().parent


class ForcedFlow(TaylorGreen):
    def __init__(self, size, reynolds, step, forcing_wave=4):
        super().__init__(size, reynolds)
        self.step = step
        self.force_wave = forcing_wave
        self.force = np.zeros_like(self.k, dtype=complex)
        self.force[0, 0, (forcing_wave, -forcing_wave), 0] = .5
        self.base = self.force / (self.viscosity * forcing_wave**2)
        self.weights = np.full((1, 1, size // 2 + 1), 2.)
        self.weights[..., (0, -1)] = 1.
        self.propagator = np.exp(-step*self.viscosity*self.k2)
        self.half_step = np.sqrt(self.propagator)
        self.kmax = int(np.max(np.abs(self.k) * self.keep))
        self.cutoffs = np.array([4, 5, 6, 8, 10, 12])
        self.regional_filter = np.exp(-.32**2*self.k2/2)
        self.transport_cutoffs = self.k2[None] <= self.cutoffs[:, None, None, None]**2

    def transform(self, field):
        return np.fft.rfftn(field, axes=self.axes, norm="forward")

    def physical(self, coeff):
        return np.fft.irfftn(coeff, s=self.grid, axes=self.axes, norm="forward")

    def inner(self, a, b):
        return float(np.sum(self.weights * (a.conj()*b).real))

    def seed_field(self, seed):
        rng = np.random.default_rng(seed)
        shape = (3, 12, 12, 12)
        tiny = np.fft.rfftn(rng.normal(size=shape), axes=self.axes, norm="forward")
        seed_field = np.zeros_like(self.force)
        modes = np.r_[0:5, -4:0]
        seed_field[np.ix_(np.arange(3), modes, modes, np.arange(5))] = (
            tiny[np.ix_(np.arange(3), modes, modes, np.arange(5))]
        )
        seed_field -= self.k * (np.sum(self.k * seed_field, axis=0)*self.inv_k2)
        seed_field *= (self.k2 > 0) & (self.k2 <= 16) & self.keep
        return seed_field / np.sqrt(self.inner(seed_field, seed_field))

    def advance_departure(self, w):
        """Integrating-factor RK4 in u−u_base so the zero state is exact."""
        dt, h, p = self.step, self.half_step, self.propagator
        a = self.nonlinearity(self.base+w)
        b = self.nonlinearity(self.base+h*(w+dt*a/2))
        c = self.nonlinearity(self.base+h*w+dt*b/2)
        d = self.nonlinearity(self.base+p*w+dt*h*c)
        return p*(w+dt*a/6) + dt*(h*(b+c)/3+d/6)

    def field_on_grid(self, coeff, size):
        frequencies = np.r_[0:size//2, -size//2:0]
        sample = coeff[np.ix_(np.arange(coeff.shape[0]), frequencies, frequencies, np.arange(size//2+1))].copy()
        # Restrict the field to a common resolved band before measuring it.
        sample[:, size//2] = 0
        sample[:, :, size//2] = 0
        sample[:, :, :, size//2] = 0
        return np.fft.irfftn(sample, s=(size,)*3, axes=self.axes, norm="forward")

    def sample(self, w, time, observation):
        u = self.base + w
        density = np.sum(abs(u)**2, axis=0) * self.weights
        speed = float(np.sum(density))
        omega = self.vorticity(u)
        dissipation = self.viscosity * float(np.sum(self.k2*density))
        injection = self.inner(u, self.force)
        nonlinear = self.nonlinearity(u)
        transfer = np.sum((u.conj()*nonlinear).real, axis=0) * self.weights
        cumulant = np.einsum("aijk,bijk,ijk->ab", self.k, self.k, density)
        direction_ratio = np.linalg.eigvalsh(cumulant)[0] / np.trace(cumulant)
        # The rotational nonlinear term contributes exactly <ω_i ω_j S_ij>
        # to the spatially integrated enstrophy equation.
        stretching = float(np.sum(self.k2*transfer))
        gauss = self.regional_filter
        subfilter_force = gauss*nonlinear - self.nonlinearity(gauss*u)
        stress_curl = self.vorticity(subfilter_force)
        windows = np.sinc(.32*self.k/np.pi)
        circulation_source = 4*.32**2 * windows[[1, 2, 0]] * windows[[2, 0, 1]] * stress_curl
        divergence = self.k[0]*u[0]+self.k[1]*u[1]+self.k[2]*u[2]
        fields = self.field_on_grid(gauss*omega, observation)
        signed = fields[2]
        magnitude = np.sqrt(np.sum(fields**2, axis=0))
        return {
            "time": time,
            "energy": speed/2,
            "input": injection,
            "dissipation": dissipation,
            "stretching": stretching,
            "spanwise_mode_energy": float(np.sum(density[self.k[2] != 0])/speed),
            "spanwise_velocity_energy": self.inner(u[2:3],u[2:3])/speed,
            "direction_ratio": float(direction_ratio),
            "departure": np.sqrt(self.inner(w,w) / self.inner(self.base,self.base)),
            "kinetic_flux": (-np.einsum("aijk,ijk->a", self.transport_cutoffs, transfer)).tolist(),
            "gaussian_flux": -self.inner(gauss*u, subfilter_force),
            "circulation_source_rms": np.sqrt(self.inner(circulation_source,circulation_source)/3),
            "advective_cancellation": float(np.sum(transfer)),
            "tail_dissipation_fraction": float(np.sum(density*self.k2*(np.max(np.abs(self.k), axis=0)>self.size/4))
                                               / np.sum(density*self.k2)),
            "eta_kmax": float(self.kmax*(self.viscosity**3/dissipation)**.25),
            "divergence_linf": float(np.max(np.abs(divergence))),
            "activity": np.sqrt(self.inner(nonlinear+self.force-self.viscosity*self.k2*u,
                                           nonlinear+self.force-self.viscosity*self.k2*u)),
        }, np.stack((signed, magnitude)).astype(np.float32)

    def run(self, time, interval, observation, seed, amplitude, label):
        steps = round(time/self.step)
        stride = round(interval/self.step)
        assert abs(steps*self.step-time) < 1e-8 and abs(stride*self.step-interval) < 1e-8
        initial = self.seed_field(seed) * (amplitude*np.sqrt(self.inner(self.base,self.base)))
        w = initial.copy()
        snapshots, fields = [], []
        filename = ROOT / f"fluid41_kolm_{label}"
        old_power = None
        work = 0.
        base_energy = self.inner(self.base + initial, self.base + initial)/2
        for index in range(steps+1):
            u = self.base+w
            power = self.inner(u, self.force) - self.viscosity * self.inner(u, self.k2*u)
            if old_power is not None:
                work += self.step*(old_power+power)/2
            old_power = power
            if index % stride == 0:
                row, score = self.sample(w, index*self.step, observation)
                row["energy_budget_error"] = row["energy"]-base_energy-work
                snapshots.append(row)
                fields.append(score)
                if index % (stride*5) == 0 or index == steps:
                    print(f"{label} t={row['time']:g} E={row['energy']:.5f} "
                          f"z={row['spanwise_mode_energy']:.3f} "
                          f"Pi8={row['kinetic_flux'][3]:.5f}", flush=True)
            if index < steps:
                w = self.advance_departure(w)
        result = {
            "label": label, "size": self.size, "step": self.step, "reynolds": self.reynolds,
            "forcing_wave": self.force_wave, "seed": seed, "initial_amplitude": amplitude,
            "measurement_grid": observation, "interval": interval, "cutoffs": self.cutoffs.tolist(),
            "snapshots": snapshots,
        }
        filename.with_suffix(".json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
        np.savez_compressed(filename.with_suffix(".npz"), score=np.stack(fields), initial=initial, final=w)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("label")
    parser.add_argument("--size", type=int, default=48)
    parser.add_argument("--reynolds", type=float, default=40.)
    parser.add_argument("--step", type=float, default=.04)
    parser.add_argument("--time", type=float, default=40.)
    parser.add_argument("--interval", type=float, default=1.)
    parser.add_argument("--observation", type=int, default=24)
    parser.add_argument("--seed", type=int, default=27)
    parser.add_argument("--amplitude", type=float, default=.02)
    parser.add_argument("--force-wave", type=int, default=4)
    args = parser.parse_args()
    simulation = ForcedFlow(args.size,args.reynolds,args.step,args.force_wave)
    simulation.run(args.time,args.interval,args.observation,args.seed,args.amplitude,args.label)
