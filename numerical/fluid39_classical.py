"""Ordinary-clock Kolmogorov flow and a nested-region stress diagnostic."""

import argparse
import json
from pathlib import Path

import numpy as np


class Flow:
    def __init__(self, nx, ny, aspect, reynolds, step, wall, rough=False, height=1.):
        self.nx = nx
        self.ny = ny
        self.aspect = aspect
        self.reynolds = reynolds
        self.height = height
        self.step = step
        self.wall = wall
        self.rough = rough
        self.viscosity = 1 / reynolds
        self.x_modes = np.fft.fftfreq(nx) * nx
        self.y_modes = np.fft.rfftfreq(ny) * ny
        self.kx = self.x_modes[:, None] / aspect
        self.ky = self.y_modes[None, :] / height
        self.k_squared = self.kx**2 + self.ky**2
        self.inverse_k = np.divide(
            1, self.k_squared, out=np.zeros_like(self.k_squared), where=self.k_squared > 0
        )
        self.kept = (abs(self.x_modes[:, None]) < nx / 3) & (self.y_modes[None, :] < ny / 3)
        self.kept[0, 0] = False
        self.weights = np.full((1, ny // 2 + 1), 2.)
        self.weights[0, [0, -1]] = 1

        y = 2 * np.pi * height * np.arange(ny) / ny
        sinusoidal_force = np.broadcast_to(np.cos(4 * y), (nx, ny))
        laminar_force = self.transform(np.broadcast_to(4 * np.sin(4 * y), (nx, ny)))
        self.base = laminar_force / (16 * self.viscosity)
        if rough:
            x_phase = 6 * np.pi * np.arange(nx) / nx
            lower = .30 * np.pi * height + .25 * np.cos(x_phase)
            upper = 1.70 * np.pi * height + .25 * np.cos(x_phase + 1.2)
            distance = np.minimum(y[None] - lower[:, None], upper[:, None] - y[None])
            self.mask = .5 * (1 - np.tanh(distance / .12))
            self.penalty = .12
            self.analysis_region = distance > .36
            self.force = self.kept * (-1j * self.ky) * self.transform((1 - self.mask) * sinusoidal_force)
            self.base = self.base * 0.1
        else:
            self.analysis_region = np.broadcast_to(y < np.pi * height, (nx, ny)) if wall else np.ones((nx, ny), dtype=bool)
            self.force = laminar_force
        self.distance_masks = []
        if wall:
            wall_distance = np.minimum(y, np.pi * height - y) / (np.pi / 2)
            for lower, upper in ((0, .5), (.5, 1), (1, 2), (2, 4), (4, np.inf)):
                section = self.analysis_region & (wall_distance[None] >= lower) & (wall_distance[None] < upper)
                if np.sum(section) >= .02 * np.sum(self.analysis_region):
                    self.distance_masks.append((lower, upper, section))
        self.diagnostic_grid = None

        linear = -step * self.viscosity * self.k_squared
        self.exponential = np.exp(linear)
        self.half_exponential = np.exp(linear / 2)
        nodes = np.exp(1j * np.pi * (np.arange(24) + .5) / 24)
        points = linear[:, :, None] + nodes
        values = np.exp(points)
        self.middle = step * np.mean((np.exp(points / 2) - 1) / points, axis=-1).real
        self.weight_a = step * np.mean(
            (-4 - points + values * (4 - 3 * points + points**2)) / points**3, axis=-1
        ).real
        self.weight_b = step * np.mean(
            (2 + points + values * (-2 + points)) / points**3, axis=-1
        ).real
        self.weight_c = step * np.mean(
            (-4 - 3 * points - points**2 + values * (4 - points)) / points**3, axis=-1
        ).real

    def transform(self, field):
        return np.fft.rfft2(field, axes=(-2, -1), norm="forward")

    def untransform(self, modes):
        return np.fft.irfft2(modes, s=(self.nx, self.ny), axes=(-2, -1), norm="forward")

    def project(self, modes):
        if self.wall:
            # Odd vorticity under y reflection gives u_y=0 and ∂_y u_x=0.
            modes = (modes - modes[:, (-np.arange(self.nx)) % self.nx, :].conj()) / 2
        return modes * self.kept

    def nonlinear(self, modes, return_drag=False):
        velocity_x = self.untransform(1j * self.ky * self.inverse_k * modes)
        velocity_y = self.untransform(-1j * self.kx * self.inverse_k * modes)
        gradient_x = self.untransform(1j * self.kx * modes)
        gradient_y = self.untransform(1j * self.ky * modes)
        transport = self.project(self.transform(-velocity_x * gradient_x - velocity_y * gradient_y))
        if self.rough:
            drag_x = self.transform(-self.mask * velocity_x / self.penalty)
            drag_y = self.transform(-self.mask * velocity_y / self.penalty)
            drag = self.project(1j * self.kx * drag_y - 1j * self.ky * drag_x)
        else:
            drag = 0
        return (transport, drag) if return_drag else transport + drag

    def drag_power(self, modes):
        if not self.rough:
            return 0.
        u_x = self.untransform(1j * self.ky * self.inverse_k * modes)
        u_y = self.untransform(-1j * self.kx * self.inverse_k * modes)
        return float(np.mean(self.mask * (u_x**2 + u_y**2)) / self.penalty)

    def advance(self, modes):
        n0 = self.nonlinear(modes) + self.force
        a = self.half_exponential * modes + self.middle * n0
        na = self.nonlinear(a) + self.force
        b = self.half_exponential * modes + self.middle * na
        nb = self.nonlinear(b) + self.force
        c = self.half_exponential * a + self.middle * (2 * nb - n0)
        nc = self.nonlinear(c) + self.force
        return self.project(
            self.exponential * modes + self.weight_a * n0
            + 2 * self.weight_b * (na + nb) + self.weight_c * nc
        )

    def norm(self, modes):
        return np.sqrt(np.sum(self.weights * self.inverse_k * abs(modes)**2, axis=(-2, -1)))

    def lift(self, modes, cutoff):
        """Moments of a positive spatial filter on the measured chart."""
        if self.diagnostic_grid is None:
            self.diagnostic_grid = Flow(
                self.nx * 3 // 2, self.ny * 3 // 2,
                self.aspect, self.reynolds, self.step, self.wall, self.rough, self.height,
            )
        fine = self.diagnostic_grid
        overintegrated = np.zeros((fine.nx, fine.ny // 2 + 1), dtype=complex)
        half = self.nx // 2
        width = self.ny // 2 + 1
        overintegrated[:half, :width] = modes[:half]
        overintegrated[-half:, :width] = modes[-half:]
        return fine.lift_on_grid(overintegrated, cutoff)

    def lift_on_grid(self, modes, cutoff):
        energy_scale = 1 / cutoff
        velocity_modes = np.stack((
            1j * self.ky * self.inverse_k * modes,
            -1j * self.kx * self.inverse_k * modes,
        ))
        fields = self.untransform(np.concatenate((velocity_modes, modes[None])))
        current_modes = self.transform(fields[:2] * fields[2])

        def filter_at(scale):
            return np.exp(-scale**2 * self.k_squared / 2)

        filter_coarse = filter_at(energy_scale)
        filter_fine = filter_at(energy_scale / 2)
        filter_extra = filter_at(energy_scale * np.sqrt(3) / 2)
        coarse_fields = self.untransform(self.transform(fields) * filter_coarse)
        fine_fields = self.untransform(self.transform(fields) * filter_fine)
        coarse_product = coarse_fields[:2] * coarse_fields[2]
        stress = self.untransform(current_modes * filter_coarse) - coarse_product
        between = self.untransform(
            self.transform(fine_fields[:2] * fine_fields[2]) * filter_extra
        ) - coarse_product
        gradient = self.untransform(
            np.stack((1j * self.kx * modes, 1j * self.ky * modes)) * filter_coarse
        )
        flux = -np.sum(gradient * stress, axis=0)
        band_flux = -np.sum(gradient * between, axis=0)
        strain_xx = self.untransform(1j * self.kx * velocity_modes[0] * filter_coarse)
        strain_xy = self.untransform(
            0.5j * (self.ky * velocity_modes[0] + self.kx * velocity_modes[1]) * filter_coarse
        )
        gradient_strength = np.sum(gradient**2, axis=0)
        compression = (
            -strain_xx * (gradient[0]**2 - gradient[1]**2)
            - 2 * strain_xy * gradient[0] * gradient[1]
        )
        field_modes = np.concatenate((velocity_modes, modes[None])) * filter_coarse
        hessian = self.untransform(np.stack((
            -self.kx**2 * field_modes,
            -self.kx * self.ky * field_modes,
            -self.ky**2 * field_modes,
        )))
        correction = energy_scale**4 / 2 * np.sum(
            np.array([1., 2., 1.])[:, None, None, None] * hessian[:, :2] * hessian[:, 2, None],
            axis=0,
        )
        leading_flux = energy_scale**2 * compression
        corrected_flux = leading_flux - np.sum(gradient * correction, axis=0)
        normalization = np.linalg.norm(flux[self.analysis_region])
        first_error = float(np.linalg.norm((flux - leading_flux)[self.analysis_region]) / normalization)
        second_error = float(np.linalg.norm((flux - corrected_flux)[self.analysis_region]) / normalization)
        indicators = {
            "gradient_fraction": concentration(flux[self.analysis_region], gradient_strength[self.analysis_region]),
            "vorticity_fraction": concentration(flux[self.analysis_region], abs(coarse_fields[2])[self.analysis_region]),
            "compression_fraction": concentration(flux[self.analysis_region], compression[self.analysis_region]),
        }
        return {
            "flux": flux, "omega": fields[2], "compression": compression,
            "volume_flux": float(np.mean(flux[self.analysis_region])),
            "between_flux": float(np.mean(band_flux[self.analysis_region])),
            "first_error": first_error, "second_error": second_error,
            "wall_profiles": [
                {"distance_lower": lower, "distance_upper": upper,
                 "flux": float(np.mean(flux[section])),
                 "compression_fraction": concentration(flux[section], compression[section])}
                for lower, upper, section in self.distance_masks
            ],
            **indicators,
        }


def concentration(signed_flux, indicator):
    positive = np.maximum(0, signed_flux)
    if positive.sum() < 1e-14:
        return None
    flattened = indicator.ravel()
    count = len(flattened) // 10
    top = np.argpartition(flattened, -count)[-count:]
    return float(positive.ravel()[top].sum() / positive.sum())


def initial_modes(flow, rng):
    """Use the same finite trigonometric seed at every numerical resolution."""
    x = 2 * np.pi * np.arange(flow.nx)[:, None] / flow.nx
    y = 2 * np.pi * np.arange(flow.ny)[None, :] / flow.ny
    field = np.zeros((flow.nx, flow.ny))
    for mx in range(7):
        for my in range(-6, 7):
            if mx == 0 and my <= 0:
                continue
            phase = mx * x + my * y
            cosine, sine = rng.standard_normal(2)
            weight = np.exp(-((mx / flow.aspect)**2 + (my / flow.height)**2) / 18)
            field += weight * (cosine * np.cos(phase) + sine * np.sin(phase))
    return flow.project(flow.transform(field)[None])


def run_case(name, reynolds, aspect, wall, seed, nx, ny, step, stop, burn,
             rough=False, multiscale=False, height=1.):
    flow = Flow(nx, ny, aspect, reynolds, step, wall, rough, height)
    rng = np.random.default_rng(seed)
    perturbation = initial_modes(flow, rng)
    q = flow.base[None] + perturbation * (.02 * flow.norm(flow.base) / flow.norm(perturbation))
    shadow = initial_modes(flow, rng)
    separation = 1e-7
    modes = np.concatenate((q, q + shadow * (separation / flow.norm(shadow))))

    energy_weights = flow.weights * flow.inverse_k
    force_shell = (1, 2, 4, 6, 8, 10, 12, 16)
    cutoff_masks = np.array([flow.k_squared <= k**2 for k in force_shell])
    sample_stride = round(1 / step)
    measure_stride = 2 * sample_stride
    snapshots = []
    lyapunov = []
    max_conservation_error = 0.
    snapshots_lift = []
    scale_diagnostics = {cutoff: [] for cutoff in (4, 8, 16)}
    wall_profiles = []
    cumulative_work = 0.
    initial = modes[0]
    previous_power = float(np.sum(energy_weights * np.real(initial.conj() * flow.force))
                           - flow.viscosity * np.sum(flow.weights * abs(initial)**2)
                           - flow.drag_power(initial))
    for iteration in range(1, round(stop / step) + 1):
        modes = flow.advance(modes)
        sample = modes[0]
        spectrum = abs(sample)**2
        injection = float(np.sum(energy_weights * np.real(sample.conj() * flow.force)))
        dissipation = float(flow.viscosity * np.sum(flow.weights * spectrum))
        drag_power = flow.drag_power(sample)
        power = injection - dissipation - drag_power
        cumulative_work += step * (power + previous_power) / 2
        previous_power = power
        if iteration % sample_stride == 0:
            difference = modes[1] - modes[0]
            distance = flow.norm(difference)
            if iteration * step >= burn:
                lyapunov.append(float(np.log(distance / separation) / (sample_stride * step)))
            modes[1] = modes[0] + difference * (separation / distance)
        if iteration % measure_stride != 0:
            continue
        time = iteration * step
        transport_batch, drag_batch = flow.nonlinear(sample[None], return_drag=True)
        transport = transport_batch[0]
        drag = drag_batch[0] if rough else 0
        transfer = flow.weights * np.real(sample.conj() * transport)
        energy_transfer = flow.inverse_k * transfer
        max_conservation_error = max(
            max_conservation_error,
            abs(np.sum(transfer)) / max(1, np.sum(abs(transfer))),
            abs(np.sum(energy_transfer)) / max(1, np.sum(abs(energy_transfer))),
        )
        energy = float(np.sum(energy_weights * spectrum) / 2)
        enstrophy = float(np.sum(flow.weights * spectrum) / 2)
        rate = transport + drag + flow.force - flow.viscosity * flow.k_squared * sample
        activity = float(flow.norm(rate))
        lifted = flow.lift(sample, 8)
        if lifted["wall_profiles"] and time >= burn:
            wall_profiles.append(lifted["wall_profiles"])
        if time >= burn and multiscale:
            for cutoff in scale_diagnostics:
                scaled_lift = lifted if cutoff == 8 else flow.lift(sample, cutoff)
                scale_diagnostics[cutoff].append({
                    key: scaled_lift[key]
                    for key in ("volume_flux", "between_flux", "first_error", "second_error",
                                "compression_fraction")
                })
        row = {
            "time": time, "energy": energy, "enstrophy": enstrophy, "injection": injection,
            "dissipation": dissipation, "drag_power": drag_power, "activity": activity,
            "cumulative_work": cumulative_work,
            "energy_flux": (-(cutoff_masks.reshape(len(force_shell), -1) @ energy_transfer.ravel())).tolist(),
            "enstrophy_flux": (-(cutoff_masks.reshape(len(force_shell), -1) @ transfer.ravel())).tolist(),
            "lift_flux": lifted["volume_flux"], "lift_between": lifted["between_flux"],
        }
        for key in ("gradient_fraction", "vorticity_fraction", "compression_fraction"):
            row[key] = lifted[key]
        snapshots.append(row)
        if time >= burn and (not snapshots_lift or lifted["volume_flux"] > snapshots_lift[0]):
            snapshots_lift = (lifted["volume_flux"], time, lifted["omega"], lifted["flux"], lifted["compression"])

    statistics = [row for row in snapshots if row["time"] >= burn]
    means = {
        key: float(np.mean([row[key] for row in statistics]))
        for key in ("energy", "enstrophy", "injection", "dissipation", "drag_power",
                    "activity", "lift_flux", "lift_between")
    }
    for key in ("gradient_fraction", "vorticity_fraction", "compression_fraction"):
        values = [row[key] for row in statistics if row[key] is not None]
        means[key] = float(np.mean(values)) if values else None
    means["energy_flux"] = np.mean([item["energy_flux"] for item in statistics], axis=0).tolist()
    means["enstrophy_flux"] = np.mean([item["enstrophy_flux"] for item in statistics], axis=0).tolist()
    means["energy_budget_residual"] = float(
        (statistics[-1]["energy"] - statistics[0]["energy"]
         - (statistics[-1]["cumulative_work"] - statistics[0]["cumulative_work"]))
        / (statistics[-1]["time"] - statistics[0]["time"])
    )
    snapshots_exponent = [float(np.mean(block)) for block in np.array_split(lyapunov, 4) if len(block)]
    scale_means = {
        cutoff: {key: float(np.mean([row[key] for row in rows if row[key] is not None]))
                 for key in rows[0] if any(row[key] is not None for row in rows)}
        for cutoff, rows in scale_diagnostics.items() if rows
    }
    mean_wall_profiles = [
        {
            "distance_lower": band[0]["distance_lower"],
            "distance_upper": band[0]["distance_upper"],
            "flux": float(np.mean([row["flux"] for row in band])),
            "compression_fraction": float(np.mean([row["compression_fraction"] for row in band
                                                   if row["compression_fraction"] is not None])),
        }
        for band in zip(*wall_profiles) if any(row["compression_fraction"] is not None for row in band)
    ]
    return {
        "name": name, "reynolds": reynolds, "aspect": aspect, "height": height,
        "wall": wall, "rough": rough, "seed": seed,
        "nx": nx, "ny": ny, "dt": step, "stop": stop, "burn": burn,
        "shells": force_shell, "mean": means,
        "lyapunov": float(np.mean(lyapunov)), "lyapunov_blocks": snapshots_exponent,
        "max_conservation_error": max_conservation_error, "scale_diagnostics": scale_means,
        "wall_profiles": mean_wall_profiles,
        "samples": snapshots,
    }, snapshots_lift, flow.diagnostic_grid.analysis_region


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", required=True)
    parser.add_argument("--reynolds", type=float, required=True)
    parser.add_argument("--aspect", type=float, default=1)
    parser.add_argument("--height", type=float, default=1)
    boundary = parser.add_mutually_exclusive_group()
    boundary.add_argument("--wall", action="store_true")
    boundary.add_argument("--rough", action="store_true")
    parser.add_argument("--seed", type=int, default=27)
    parser.add_argument("--nx", type=int, default=64)
    parser.add_argument("--ny", type=int, default=64)
    parser.add_argument("--step", type=float, default=.025)
    parser.add_argument("--stop", type=float, default=160)
    parser.add_argument("--burn", type=float, default=70)
    parser.add_argument("--multiscale", action="store_true")
    args = parser.parse_args()
    result, lift, region = run_case(
        args.case, args.reynolds, args.aspect, args.wall, args.seed,
        args.nx, args.ny, args.step, args.stop, args.burn, args.rough, args.multiscale, args.height,
    )
    path = Path(__file__).with_name(f"fluid39_{args.case}")
    path.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    _, time, omega, flux, compression = lift
    np.savez_compressed(
        path.with_suffix(".npz"), time=time, omega=omega, flux=flux, compression=compression, region=region
    )
    print(json.dumps({key: value for key, value in result.items() if key != "samples"}))


if __name__ == "__main__":
    main()
