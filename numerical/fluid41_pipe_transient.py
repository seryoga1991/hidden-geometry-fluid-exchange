"""Instantaneous laminar, Reynolds-stress, and storage contributions to pipe drag."""

import json
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

from fluid41_pipe_openflow import PipeSnapshot, radial_derivative_matrix


ROOT = Path(__file__).resolve().parent
CASES = (
    ("turbulent", "fluid41_pipe_openflow5300.tgz",
     "https://www.openpipeflow.org/index.php?title=File:Re5300.Retau180.5D.tgz"),
    ("puff", "fluid41_pipe_puff_public.tgz",
     "https://www.openpipeflow.org/index.php?title=File:Re1900a0.0625.tgz"),
)


def mean_profiles(state):
    """Reduce the native spectral state over azimuth and streamwise position."""
    mean_velocity = 1-state.radius**2 + state.raw[2, :, 0].real
    mean_radial = state.raw[0, :, 0].real
    # Each nonzero stored Fourier mode represents a conjugate pair.
    stress = 2*np.einsum("ij,ij->i", state.raw[0, :, 1:], state.raw[2, :, 1:].conj()).real
    assert max(abs(mean_radial)) < 1e-8
    center_even_fit = np.polynomial.polynomial.polyfit(state.radius[:5]**2, mean_velocity[:5], deg=2)
    return (np.r_[0., state.radius], np.r_[center_even_fit[0], mean_velocity], np.r_[0., stress])


def compare(radius, mean, stress, reynolds, width):
    derivative = radial_derivative_matrix(radius, width)
    visc = 1/reynolds
    mean_r = derivative @ mean
    g = -2*visc*mean_r[-1]
    f_wall = 16*g
    momentum = radius * (visc*mean_r - stress)
    acceleration = np.zeros_like(radius)
    acceleration[1:] = g + (derivative @ momentum)[1:]/radius[1:]
    # The unmeasured axial point has zero area weight.
    trap = np.trapz
    native_bulk = trap(2*radius*mean, radius)
    stress_native = 128*trap(radius**2*stress, radius)
    storage_native = 32*trap(2*radius*(1-radius**2)*acceleration, radius)
    bulk_accel_native = trap(2*radius*acceleration, radius)

    nodes, gauss_weights = np.polynomial.legendre.leggauss(8)
    a, b = radius[:-1, None], radius[1:, None]
    rg = (a+b)/2 + (b-a)*nodes/2
    wg = (b-a)*gauss_weights/2
    velocity_spline = CubicSpline(radius, mean, bc_type=((1, 0.), (1, mean_r[-1])))
    stress_spline = CubicSpline(radius, stress, bc_type=((2, 0.), (1, 0.)))
    def integral(field):
        return float(np.sum(field*wg))
    rg_stress = stress_spline(rg)
    rg_grad = velocity_spline(rg, 1)
    rg_accel = g + visc*(velocity_spline(rg, 2) + rg_grad/rg) - stress_spline(rg, 1) - rg_stress/rg
    smooth_bulk = integral(2*rg*velocity_spline(rg))
    stress_smooth = 128*integral(rg**2*rg_stress)
    storage_smooth = 32*integral(2*rg*(1-rg**2)*rg_accel)
    bulk_accel_smooth = integral(2*rg*rg_accel)
    return {
        "wall_derivative_stencil": width,
        "darcy_wall": float(f_wall),
        "darcy_poiseuille_at_nominal_bulk": 64/reynolds,
        "native_trapezoid": {
            "bulk_over_Ub": float(2*native_bulk),
            "bulk_acceleration_code_units": float(bulk_accel_native),
            "darcy_viscous": float(128*visc*native_bulk),
            "darcy_reynolds_stress": float(stress_native),
            "darcy_storage_from_mean_equation": float(storage_native),
            "darcy_storage_from_wall_balance": float(f_wall-128*visc*native_bulk-stress_native),
            "darcy_balance_residual": float(f_wall-128*visc*native_bulk-stress_native-storage_native),
        },
        "spline_gauss": {
            "bulk_over_Ub": 2*smooth_bulk,
            "bulk_acceleration_code_units": bulk_accel_smooth,
            "darcy_viscous": 128*visc*smooth_bulk,
            "darcy_reynolds_stress": stress_smooth,
            "darcy_storage_from_mean_equation": storage_smooth,
            "darcy_storage_from_wall_balance": float(f_wall-128*visc*smooth_bulk-stress_smooth),
            "darcy_balance_residual": float(f_wall-128*visc*smooth_bulk-stress_smooth-storage_smooth),
        },
    }


def run():
    outcomes = []
    for label, archive, source in CASES:
        state = PipeSnapshot(ROOT / archive)
        radius, mean, stress = mean_profiles(state)
        widths = [compare(radius, mean, stress, state.reynolds, w) for w in (7, 9)]
        steady = compare(radius, 1-radius**2, np.zeros_like(stress), state.reynolds, 9)
        assert abs(steady["darcy_wall"] - 64/state.reynolds) < 1e-11
        assert abs(steady["spline_gauss"]["darcy_storage_from_mean_equation"]) < 1e-11
        for width in widths:
            assert abs(width["spline_gauss"]["darcy_balance_residual"]) < 1e-11
            assert abs(width["native_trapezoid"]["bulk_over_Ub"] - 1) < .003
        outcomes.append({
            "case": label, "source": source, "Re_b": state.reynolds,
            "archive_time": state.time, "pipe_length_over_R": state.length,
            "control_exact": steady, "snapshot": widths,
        })
    return outcomes


if __name__ == "__main__":
    results = run()
    Path(__file__).with_suffix(".json").write_text(json.dumps(results, indent=2)+"\n", encoding="utf-8")
    for case in results:
        print(case["case"], case["Re_b"])
        print(json.dumps(case["snapshot"], indent=2))
