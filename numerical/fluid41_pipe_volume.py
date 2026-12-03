"""Volume diagnostics on a full Re=5300 published Openpipeflow snapshot."""

import json
from pathlib import Path

import numpy as np

from fluid41_pipe_openflow import PipeSnapshot, cartesian_disk, radial_derivative_matrix
from fluid41_topology import measure_mask
from fluid40_homology import excursion_topology


ROOT = Path(__file__).resolve().parent
SOURCE = "https://www.openpipeflow.org/index.php?title=File:Re5300.Retau180.5D.tgz"
FRACTIONS = (.1, .2, .3, .5)


def volume_mean(profile, radius):
    weight = 2*radius
    return np.trapz(profile*weight, radius, axis=-1)


def physics(pipe, steady, width):
    nz, ntheta = 3*pipe.nk, 3*pipe.nm
    state = pipe.spectrum(nz, ntheta, total=not steady)
    if steady:
        state[:] = 0
        state[2, :, 0, 0] = 1 - pipe.radius**2
    differentiation = radial_derivative_matrix(pipe.radius, width)
    dr = (differentiation @ state.reshape(3, pipe.radius.size, -1)).reshape(state.shape)
    kz, azimuth = pipe.wavenumbers(nz, ntheta)
    profiles = {key: [] for key in ("bulk", "energy", "fluctuation", "dissipation", "stretching",
                                    "divergence", "vorticity", "advective", "helicity")}
    flux_profiles = []
    cutoffs = np.array((2, 4, 8, 12, 16, 24))
    axial_modes = abs((np.fft.fftfreq(nz)*nz).round())
    for i, radius in enumerate(pipe.radius):
        coeff = state[:, i]
        u = pipe.physical(coeff, ntheta)
        velocity_radial = pipe.physical(dr[:, i], ntheta)
        velocity_azimuthal = pipe.physical(1j*azimuth[0]*coeff, ntheta)
        velocity_azimuthal[0] -= u[1]
        velocity_azimuthal[1] += u[0]
        velocity_azimuthal /= radius
        velocity_axial = pipe.physical(1j*kz[0]*coeff, ntheta)
        gradient = np.stack((velocity_radial, velocity_azimuthal, velocity_axial), axis=1)
        w = np.stack((gradient[2, 1]-gradient[1, 2], gradient[0, 2]-gradient[2, 0],
                      gradient[1, 0]-gradient[0, 1]))
        nonlinear = -np.einsum("ijzt,jzt->izt", gradient, u)
        advective_power = np.mean(np.sum(u*nonlinear, axis=0))
        transfers = np.mean(np.sum(
            (np.fft.fft(u, axis=-2, norm="forward").conj()
             * np.fft.fft(nonlinear, axis=-2, norm="forward")).real,
            axis=0,
        ), axis=-1)
        np.testing.assert_allclose(transfers.sum(), advective_power, atol=1e-12)
        flux_profiles.append([-transfers[axial_modes <= k].sum() for k in cutoffs])
        profiles["bulk"].append(np.mean(u[2]))
        profiles["energy"].append(.5*np.mean(np.sum(u**2, axis=0)))
        profiles["fluctuation"].append(.5*np.mean(np.sum((u-u.mean(axis=(1, 2), keepdims=True))**2, axis=0)))
        profiles["dissipation"].append(np.mean(np.sum(gradient**2, axis=(0, 1))) / pipe.reynolds)
        profiles["stretching"].append(np.einsum("ijzt,izt,jzt->", gradient, w, w)/(nz*ntheta))
        profiles["divergence"].append(np.mean(np.trace(gradient, axis1=0, axis2=1)**2))
        profiles["vorticity"].append(np.mean(np.sum(w**2, axis=0)))
        profiles["advective"].append(advective_power)
        profiles["helicity"].append(np.mean(np.sum(u*w, axis=0)))
    integrated = {key: float(volume_mean(values, pipe.radius)) for key, values in profiles.items()}
    wall_shear = float(-dr[2, -1, 0, 0].real / pipe.reynolds)
    return {
        "working_grid": [pipe.radius.size, nz, ntheta], "radial_derivative_width": width,
        "bulk_speed_over_Ub": 2*integrated["bulk"],
        "kinetic_energy_over_Ub2": 4*integrated["energy"],
        "fluctuation_kinetic_energy_over_Ub2": 4*integrated["fluctuation"],
        "viscous_loss_over_Ub3_per_R": 8*integrated["dissipation"],
        "input_over_Ub3_per_R": 8*wall_shear,
        "Darcy_friction": 32*wall_shear,
        "friction_Reynolds": float(np.sqrt(wall_shear)*pipe.reynolds),
        "vortex_stretching_over_Ub3_per_R3": 8*integrated["stretching"],
        "helicity_over_Ub2_per_R": 4*integrated["helicity"],
        "relative_divergence_rms": float(np.sqrt(integrated["divergence"]/integrated["vorticity"])),
        "advective_global_error_over_Ub3_per_R": 8*integrated["advective"],
        "axial_cutoff_harmonics": cutoffs.tolist(),
        "axial_energy_flux_over_Ub3_per_R": (8*volume_mean(np.asarray(flux_profiles).T, pipe.radius)).tolist(),
    }


def measure(score, disk):
    levels = np.quantile(score[disk], 1-np.asarray(FRACTIONS))
    result = []
    for target, level in zip(FRACTIONS, levels):
        selected = disk[..., None] & (score >= level)
        # A guard layer prevents wrap in x and y. Only the axial seam is joined.
        guarded = np.pad(selected, ((1, 1), (1, 1), (0, 0)))
        obs = measure_mask(guarded, characters=((0, 0, 1),))
        obs["coverage"] = float(selected.sum() / (disk.sum()*score.shape[-1]))
        obs["target_fraction"] = target
        result.append(obs)
    return result


def shell_comparison(scalar, disk_field, disk, radius, shell_radius=.95):
    """Compare nested observations at precisely the same absolute threshold."""
    upper = np.searchsorted(radius, shell_radius)
    span = (shell_radius-radius[upper-1])/(radius[upper]-radius[upper-1])
    shell = (scalar[upper-1]*(1-span) + scalar[upper]*span).T
    fractions = (.1, .2, .3)
    thresholds = np.quantile(shell, 1-np.asarray(fractions))
    shell_stats = excursion_topology(shell, thresholds, twist=(0, 1))
    result = []
    for i, (fraction, threshold) in enumerate(zip(fractions, thresholds)):
        selected = disk[..., None] & (disk_field >= threshold)
        guarded = np.pad(selected, ((1, 1), (1, 1), (0, 0)))
        volume = measure_mask(guarded, characters=((0, 0, 1),))
        result.append({
            "target_shell_fraction": fraction, "threshold": float(threshold),
            "unfiltered_shell_r_over_R": shell_radius,
            "shell_coverage": shell_stats["areas"][i],
            "shell_axial_wrap": shell_stats["wraps_y"][i],
            "shell_axial_compatible_fraction": shell_stats["compatible_fraction"][i],
            "volume_coverage": float(selected.sum()/(disk.sum()*disk_field.shape[-1])),
            "volume_axial_wrap": bool(volume["ambient_winding_rank"]),
            "volume_axial_compatible_fraction": volume["compatible_fraction"]["z"],
        })
    return result


def topology(pipe):
    ntheta = 192
    result = []
    for size, nz in ((36, 144), (48, 192), (64, 240)):
        state = pipe.spectrum(nz, ntheta)
        curl = pipe.physical(pipe.curl(state, ntheta), ntheta)
        speed = pipe.physical(state[2], ntheta)
        fluctuation = speed - speed.mean(axis=(1, 2), keepdims=True)
        fields = {}
        matched_shell = {}
        for label, scalar in (
            ("laminar_vorticity_magnitude", 2*pipe.radius[:, None, None]*np.ones_like(speed)),
            ("vorticity_magnitude", np.sqrt(np.sum(curl**2, axis=0))),
            ("fast_axial_fluctuation", fluctuation),
            ("slow_axial_fluctuation", -fluctuation),
        ):
            disk_field, disk = cartesian_disk(scalar, pipe.radius, size)
            fields[label] = measure(disk_field, disk)
            if label != "laminar_vorticity_magnitude":
                matched_shell[label] = shell_comparison(scalar, disk_field, disk, pipe.radius)
        result.append({"grid": [size, size, nz], "fields": fields, "matched_shell": matched_shell})
    return result


def main():
    case = PipeSnapshot(ROOT / "fluid41_pipe_openflow5300.tgz")
    turbulent = physics(case, False, 9)
    derivative_check = physics(case, False, 7)
    steady = physics(case, True, 9)
    assert abs(steady["Darcy_friction"] - 64/case.reynolds) < 1e-11
    assert abs(steady["vortex_stretching_over_Ub3_per_R3"]) < 1e-11
    assert np.array_equal(steady["axial_energy_flux_over_Ub3_per_R"], np.zeros(6))
    result = {
        "source": SOURCE, "state": case.name, "time": case.time, "Re_b": case.reynolds,
        "length_over_R": case.length, "steady": steady, "turbulent": turbulent,
        "radial_derivative_check": derivative_check, "topology": topology(case),
    }
    Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key != "topology"}, indent=2))


if __name__ == "__main__":
    main()
