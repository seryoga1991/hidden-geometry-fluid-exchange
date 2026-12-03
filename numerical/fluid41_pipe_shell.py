"""Measure winding of publicly archived axial-velocity data on a pipe shell."""

import gzip
import json
import struct
from pathlib import Path

import numpy as np

from fluid40_homology import excursion_topology


ROOT = Path(__file__).resolve().parent
RE = 17000
RE_TAU = 495.6
FRICTION = .02719
RADIUS = .98228586
AXIAL_LENGTH = 15.
SOURCE = "https://newton.dma.uniroma1.it/pipe/planes/Retau500/Uz_wallparallel_yp9_Retau500.q.gz"
FRACTIONS = (.1, .2, .3, .5, .7, .9)


def decode_archive(path):
    with gzip.open(path, "rb") as stream:
        raw = stream.read()
    header_len = struct.unpack_from("<i", raw)[0]
    assert header_len == 16
    ntheta_plus, nr, nz, nfield = struct.unpack_from("<4i", raw, 4)
    assert (ntheta_plus, nr, nz, nfield) == (769, 1, 768, 1)
    assert struct.unpack_from("<i", raw, 20)[0] == header_len
    expected_bytes = 4 * ntheta_plus * nz
    assert struct.unpack_from("<i", raw, 24)[0] == expected_bytes
    assert struct.unpack_from("<i", raw, 28 + expected_bytes)[0] == expected_bytes
    assert len(raw) == 32 + expected_bytes
    shell = np.frombuffer(raw, dtype="<f4", count=ntheta_plus*nz, offset=28).reshape(nz, ntheta_plus)
    assert np.array_equal(shell[:, -1], shell[:, 0])
    assert np.all(np.isfinite(shell))
    # Axis 0 is azimuth, axis 1 is the periodic streamwise coordinate.
    return shell[:, :-1].T.astype(np.float64)


def summarize(field):
    levels = np.quantile(field, 1 - np.array(FRACTIONS))
    axial = excursion_topology(field, levels, twist=(0, 1))
    azimuthal = excursion_topology(field, levels, twist=(1, 0))
    return [{
        "target_fraction": fraction,
        "coverage": axial["areas"][i],
        "threshold": float(levels[i]),
        "beta0": axial["beta0"][i],
        "beta1": axial["beta1"][i],
        "beta2": axial["beta2"][i],
        "shell_winding_rank": axial["winding_rank"][i],
        "wraps_theta": axial["wraps_x"][i],
        "wraps_z": axial["wraps_y"][i],
        "axial_compatible_fraction": axial["compatible_fraction"][i],
        "azimuthal_compatible_fraction": azimuthal["compatible_fraction"][i],
    } for i, fraction in enumerate(FRACTIONS)]


def filtered_fields(shell, ell_plus):
    ntheta, nz = shell.shape
    ell = ell_plus / RE_TAU
    ktheta = 2*np.pi*np.fft.fftfreq(ntheta, 2*np.pi*RADIUS/ntheta)[:, None]
    kz = 2*np.pi*np.fft.rfftfreq(nz, AXIAL_LENGTH/nz)[None, :]
    fluctuation = np.fft.rfft2(shell - shell.mean())
    gaussian = np.exp(-ell**2*(ktheta**2 + kz**2)/2)
    filtered = fluctuation*gaussian
    field = np.fft.irfft2(filtered, s=shell.shape, axes=(0, 1))
    azimuthal_gradient = np.fft.irfft2(1j*ktheta*filtered, s=shell.shape, axes=(0, 1)).real
    return field, abs(azimuthal_gradient)


def run():
    shell = decode_archive(ROOT / "fluid41_pipe_shell_Retau500.q.gz")
    laminar = 2 * (1 - RADIUS**2) / np.sqrt(FRICTION/8)
    uniform = summarize(np.full((192, 192), laminar))
    assert all(row["coverage"] == 1 and row["shell_winding_rank"] == 2
               and row["axial_compatible_fraction"] == 0 for row in uniform)
    runs = []
    for ell_plus in (10., 20., 40.):
        field, gradient = filtered_fields(shell, ell_plus)
        for size in (96, 192):
            stride = shell.shape[0] // size
            sample = field[::stride, ::stride]
            gradient_sample = gradient[::stride, ::stride]
            runs.append({
                "grid": size, "filter_ell_plus": ell_plus,
                "signed_fluctuation_rms_over_utau": float(np.sqrt(np.mean(sample**2))),
                "positive": summarize(sample),
                "negative": summarize(-sample),
                "azimuthal_gradient_magnitude": summarize(gradient_sample),
            })
    result = {
        "source": SOURCE, "data_license": "CC BY 4.0", "shape": list(shell.shape),
        "R_e_b": RE, "R_e_tau": RE_TAU, "Darcy_friction": FRICTION, "y_plus": (1-RADIUS)*RE_TAU,
        "r_over_R": RADIUS, "axial_length_over_R": AXIAL_LENGTH,
        "published_snapshot_axial_mean_over_Ub": float(shell.mean() * np.sqrt(FRICTION/8)),
        "published_snapshot_axial_std_over_Ub": float(shell.std() * np.sqrt(FRICTION/8)),
        "published_snapshot_axial_min_over_Ub": float(shell.min() * np.sqrt(FRICTION/8)),
        "published_snapshot_axial_max_over_Ub": float(shell.max() * np.sqrt(FRICTION/8)),
        "laminar_axial_velocity_over_Ub": laminar * np.sqrt(FRICTION/8),
        "laminar_fluctuation_rms_over_Ub": 0.0, "laminar_total_velocity_topology": uniform,
        "observations": runs,
    }
    return result


if __name__ == "__main__":
    result = run()
    Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if not isinstance(value, list)}, indent=2))
