"""Forced ABC flow on the periodic 3-torus with a matched exact equilibrium."""

import argparse
import json
from pathlib import Path

import numpy as np

from fluid39_3d_check import TaylorGreen
from fluid40_winding import graph_topology


ROOT = Path(__file__).parent
LENGTHS = (0.25, 0.4, 0.65)


class ABC(TaylorGreen):
    def __init__(self, size, reynolds, step):
        super().__init__(size, reynolds)
        coord = 2*np.pi*np.arange(size)/size
        x, y, z = np.meshgrid(coord, coord, coord, indexing="ij", sparse=True)
        self.coords = (x, y, z)
        shape = np.stack(np.broadcast_arrays(
            np.sin(z)+np.cos(y), np.sin(x)+np.cos(z), np.sin(y)+np.cos(x)
        ))
        self.base = self.transform(shape) * (self.k2 == 1)
        self.base_position = self.physical(self.base)
        self.step = step
        self.exp_half = np.exp(-self.viscosity*self.k2*step/2)
        self.exp_full = self.exp_half**2
        self.weights = np.full((1, 1, size//2+1), 2./size**6)
        self.weights[..., (0, -1)] *= .5
        self.shells = (1, 2, 3, 4, 5, 6, 8, 10, 12)
        self.modes_outside_shells = np.array([self.k2 > k**2 for k in self.shells])
        self.edge = np.max(np.abs(self.k), axis=0) >= .25*size
        assert self.norm(self.vorticity(self.base)-self.base) < 1e-14

    def norm(self, modes):
        return np.sqrt(np.sum(self.weights*np.sum(np.abs(modes)**2, axis=0)))

    def seed(self, seed):
        rng = np.random.default_rng(seed)
        wavevectors = ((1,1,0), (0,1,1), (1,0,1), (1,-1,0), (0,1,-1),
                       (1,0,-1), (1,1,-1), (1,-1,1), (-1,1,1), (1,1,1),
                       (2,1,-1), (1,2,-1), (-1,1,2), (2,0,0), (0,2,0), (0,0,2))
        field = np.zeros((3,)+self.grid)
        for wave in wavevectors:
            angle = sum(k*c for k, c in zip(wave, self.coords))
            direction = rng.normal(size=3)
            direction -= np.dot(wave, direction)*np.array(wave)/np.dot(wave, wave)
            field += (direction[:, None, None, None]
                      * np.cos(angle+rng.uniform(0, 2*np.pi)))
        return self.transform(field)*self.keep

    def advect(self, perturbation):
        # curl(b)=b and u cross u=0, so u cross curl(u)=u cross (curl(q)-q).
        # Evolving q=u-b enforces the exact residual at the analytically steady b.
        u = self.base_position + self.physical(perturbation)
        omega_minus_u = self.physical(self.vorticity(perturbation)-perturbation)
        product = self.transform(self.cross(u, omega_minus_u))*self.keep
        return product-self.k*np.sum(self.k*product, axis=0)*self.inv_k2

    def advance(self, q):
        h, e, ee = self.step, self.exp_half, self.exp_full
        a = self.advect(q)
        b = self.advect(e*(q+h*a/2))
        c = self.advect(e*q+h*b/2)
        d = self.advect(ee*q+h*e*c)
        return ee*(q+h*a/6)+h*e*(b+c)/3+h*d/6

    def spectra(self, q):
        u = self.base+q
        energy = self.weights*np.sum(abs(u)**2, axis=0)/2
        power = self.viscosity*np.sum(self.weights*np.sum((u.conj()*self.base).real, axis=0))
        loss = 2*self.viscosity*self.k2*energy
        return energy, power, loss

    def measure(self, q, time, growth):
        u = self.base+q
        advective = self.advect(q)
        omega = self.vorticity(u)
        spectral = self.weights*np.sum((u.conj()*advective).real, axis=0)
        injection_spectrum = self.viscosity*self.weights*np.sum((u.conj()*self.base).real, axis=0)
        energy, input_power, loss = self.spectra(q)
        total_e, total_d = energy.sum(), loss.sum()
        absolute_transfer = np.sum(abs(spectral))
        residual = float(np.sum(spectral))/max(absolute_transfer, 1.)
        speed = self.physical(u)
        eta = (self.viscosity**3/total_d)**.25
        # Keep observation spacing fixed as the solver grid is refined.
        # For both 32 and 48, a 16-point observation grid is an exact sampling subgrid.
        topo_filter = np.exp(-.4**2*self.k2/2)
        filtered = self.physical(omega*topo_filter)
        thin = self.size//16
        field = np.sqrt(np.sum(filtered**2, axis=0))[::thin, ::thin, ::thin]
        topo = {}
        for fraction in (.1, .2, .3):
            threshold = np.quantile(field, 1-fraction)
            topo[str(fraction)] = graph_topology(field >= threshold-1e-12*field.max())
        return {
            "time": time, "energy": total_e, "input": input_power, "loss": total_d,
            "advective_cancellation": residual,
            "velocity_divergence_rms": self.norm(np.sum(self.k*u, axis=0)[None, ...]),
            "relative_departure": self.norm(q)/np.sqrt(3),
            "relative_eulerian_activity": self.norm(advective-self.viscosity*self.k2*q)/np.sqrt(3),
            "energy_above_forcing_fraction": energy[self.k2>1].sum()/total_e,
            "vertical_velocity_energy_fraction": np.mean(speed[2]**2)/(2*total_e),
            "z_dependent_energy_fraction": energy[self.k[2]!=0].sum()/total_e,
            "non_axis_energy_fraction": energy[np.count_nonzero(self.k, axis=0)>1].sum()/total_e,
            "relative_helicity": np.sum(self.weights*np.sum((u.conj()*omega).real, axis=0))
                                /np.sqrt(2*total_e*total_d/self.viscosity),
            "shadow_growth_since_last_rescale": growth,
            "conservative_kmax_eta": ((self.size-1)//3)*eta,
            "edge_dissipation_fraction": loss[self.edge].sum()/total_d,
            "edge_energy_fraction": energy[self.edge].sum()/total_e,
            "gaussian_flux": [float(-np.sum(np.exp(-ell**2*self.k2)*spectral))
                              for ell in LENGTHS],
            "shell_flux": [float(spectral[m].sum()) for m in self.modes_outside_shells],
            "shell_high_budget_injection": [float(injection_spectrum[m].sum())
                                             for m in self.modes_outside_shells],
            "shell_high_budget_dissipation": [float(loss[m].sum()) for m in self.modes_outside_shells],
            "shell_high_budget_energy": [float(energy[m].sum()) for m in self.modes_outside_shells],
            "winding": topo,
        }

    def run(self, seed, amplitude, final, burn, shadow):
        q = self.seed(seed)
        q *= amplitude*np.sqrt(3)/self.norm(q)
        separation, perturbation = 1e-7, self.seed(seed+193)
        q_shadow = q + separation*perturbation/self.norm(perturbation)
        prev_e, prev_input, prev_loss = self.spectra(q)
        prev_power = prev_input-prev_loss.sum()
        budget = 0.
        history = []
        block_clock = round(1./self.step)
        for i in range(round(final/self.step)+1):
            growth = None
            if shadow and i and i % block_clock == 0:
                diff = q_shadow-q
                size = self.norm(diff)
                growth = float(np.log(size/separation)/(self.step*block_clock))
                q_shadow = q + diff*(separation/size)
            if i % block_clock == 0:
                row = self.measure(q, i*self.step, growth)
                row["energy_budget_since_start"] = budget
                history.append(row)
                if i % (10*block_clock) == 0:
                    print(f"{i*self.step:.1f} E={row['energy']:.5g} flux={row['shell_flux'][2]:.5g}"
                          f" growth={growth} dep={row['relative_departure']:.5g}", flush=True)
            if i == round(final/self.step):
                break
            q = self.advance(q)
            if shadow:
                q_shadow = self.advance(q_shadow)
            current_e, current_input, current_loss = self.spectra(q)
            power = current_input-current_loss.sum()
            budget += self.step*(power+prev_power)/2
            prev_power = power
        return {"size": self.size, "reynolds": self.reynolds, "step": self.step, "seed": seed,
                "amplitude": amplitude, "burn": burn, "final": final,
                "shells": self.shells, "gaussian_lengths": LENGTHS, "history": history}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=32, choices=(32, 48, 64))
    parser.add_argument("--reynolds", type=float, default=35.)
    parser.add_argument("--step", type=float, default=.05)
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--amplitude", type=float, default=.06)
    parser.add_argument("--final", type=float, default=95.)
    parser.add_argument("--burn", type=float, default=45.)
    parser.add_argument("--shadow", action="store_true")
    parser.add_argument("--case", required=True)
    args = parser.parse_args()
    result = ABC(args.size, args.reynolds, args.step).run(
        args.seed, args.amplitude, args.final, args.burn, args.shadow,
    )
    (ROOT/f"fluid41_abc_{args.case}.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
