"""Reproduce the exact circular-pipe control and the public DNS-A power budget."""

import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
RE = 5300
RE_TAU = 180.3
FRICTION = .03700
DATA = ROOT / "fluid41_pipe_retau180.dat"
SOURCE = "https://newton.dma.uniroma1.it/pipe/stat/Pipe_profiles_Retau180.dat"


def volume_mean(profile, wall_distance):
    """Area weighting in a circle with R=1 and y measured from the wall."""
    integrate = getattr(np, "trapezoid", None)
    if integrate is None:
        integrate = np.trapz
    return float(integrate(2 * (1 - wall_distance) * profile, x=wall_distance))


def analyze(dns, intervals):
    # Fill the no-slip wall and missing center. The center has zero area weight.
    inner_y = dns[:, 0]
    samples = np.r_[0., inner_y, RE_TAU] / RE_TAU
    positions = np.linspace(0., 1., intervals + 1)
    radius = 1 - positions
    mean = np.interp(positions, samples, np.r_[0., dns[:, 1], dns[-1, 1]])
    stress = np.interp(positions, samples, np.r_[0., dns[:, 6], 0.])
    variance = np.stack([
        np.interp(positions, samples, np.r_[0., values, values[-1]])
        for values in dns[:, 3:6].T
    ])
    gradient = radius - stress
    budget_units = RE / 2 * (FRICTION / 8)**2
    gradient_check = np.gradient(dns[:, 1], inner_y, edge_order=2)
    published_radius = 1 - inner_y / RE_TAU
    momentum_error = gradient_check + dns[:, 6] - published_radius
    power = FRICTION / 4
    production = budget_units * volume_mean(stress * gradient, positions)
    mean_dissipation = budget_units * volume_mean(gradient**2, positions)
    exact_bulk_from_stress = RE_TAU * volume_mean(radius * gradient / 2, positions)
    k = (FRICTION / 8) * volume_mean(variance.sum(axis=0) / 2, positions)
    return {
        "bulk_velocity_from_published_velocity_over_nominal": np.sqrt(FRICTION/8)*volume_mean(mean, positions),
        "bulk_velocity_from_momentum_gradient_over_nominal": np.sqrt(FRICTION/8)*exact_bulk_from_stress,
        "center_velocity_from_innermost_reported_cell_over_bulk": float(dns[-1, 1]*np.sqrt(FRICTION/8)),
        "stress_units": "U_b^2",
        "peak_shear_stress": float(max(dns[:, 6]) * (FRICTION / 8)),
        "peak_shear_stress_at_y_plus": float(inner_y[np.argmax(dns[:, 6])]),
        "production_peak_in_wall_units": float(np.max(stress * gradient)),
        "production_peak_at_y_plus": float(positions[np.argmax(stress * gradient)] * RE_TAU),
        "turbulent_kinetic_energy_over_bulk_speed_squared": k,
        "volume_mean_component_variance_over_bulk_speed_squared": [
            FRICTION / 8 * volume_mean(component, positions) for component in variance
        ],
        "power_units": "U_b^3/R",
        "total_injection": power,
        "mean_flow_viscous_loss": mean_dissipation,
        "mean_to_fluctuations": production,
        "mean_budget_relative_residual": abs(power - production - mean_dissipation) / power,
        "mean_to_fluctuations_as_fraction_of_injection": production / power,
        "momentum_gradient_max_point_error_in_units_of_wall_stress": float(abs(momentum_error).max()),
        "wall_distance_over_R": positions[::intervals // 500].tolist(),
        "mean_profile_over_Ub": (np.sqrt(FRICTION / 8) * mean)[::intervals // 500].tolist(),
        "shear_profile_in_wall_units": stress[::intervals // 500].tolist(),
        "production_profile_in_wall_units": (stress * gradient)[::intervals // 500].tolist(),
    }


def main():
    dns = np.loadtxt(DATA)
    assert dns.shape == (66, 8)
    assert np.all(np.diff(dns[:, 0]) > 0) and np.all(dns[:, 6] >= 0)
    laminar = {
        "friction": 64 / RE,
        "friction_reynolds": float(np.sqrt(2 * RE)),
        "center_velocity_over_bulk": 2.,
        "total_injection": 16 / RE,
        "mean_flow_viscous_loss": 16 / RE,
        "mean_to_fluctuations": 0.,
        "turbulent_kinetic_energy_over_bulk_speed_squared": 0.,
    }
    coarse = analyze(dns, 2000)
    fine = analyze(dns, 16000)
    for key in ("mean_to_fluctuations", "mean_flow_viscous_loss", "turbulent_kinetic_energy_over_bulk_speed_squared"):
        assert abs(fine[key] - coarse[key]) < 2e-8
    assert fine["mean_budget_relative_residual"] < 0.025
    result = {
        "source": SOURCE, "data_license": "CC BY 4.0", "bulk_reynolds": RE,
        "laminar_exact": laminar, "turbulent_dns": {
            "friction": FRICTION, "friction_reynolds": RE_TAU, **fine,
        },
        "darcy_friction_ratio": FRICTION / laminar["friction"],
    }
    path = ROOT / "fluid41_pipe_accounting.json"
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in result["turbulent_dns"].items()
                      if not isinstance(value, list)}, indent=2))


if __name__ == "__main__":
    main()
