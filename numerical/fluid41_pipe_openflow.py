"""Read Openpipeflow public NetCDF restart states and reconstruct real fields."""

import io
import tarfile
from pathlib import Path

import numpy as np
from scipy.io import netcdf_file


def radial_derivative_matrix(radius, width=9):
    """Local polynomial first derivative on the nonuniform radial grid."""
    radius = np.asarray(radius)
    if width % 2 == 0 or width > radius.size:
        raise ValueError("use an odd stencil width at most the number of radial points")
    derivative = np.zeros((radius.size, radius.size))
    for row in range(radius.size):
        begin = max(0, min(row - width // 2, radius.size - width))
        indices = np.arange(begin, begin + width)
        delta = radius[indices] - radius[row]
        scale = np.max(abs(delta))
        moment = (delta[None, :] / scale)**np.arange(width)[:, None]
        wanted = np.zeros(width)
        wanted[1] = 1 / scale
        derivative[row, indices] = np.linalg.solve(moment, wanted)
    return derivative


class PipeSnapshot:
    """Velocity units are twice bulk speed. The radius is one."""

    def __init__(self, path):
        path = Path(path)
        with tarfile.open(path, "r:*") as archive:
            states = [item for item in archive.getmembers()
                      if item.isfile() and item.name.endswith((".cdf.dat", ".cdf.in"))]
            if len(states) != 1:
                raise ValueError("expected an archive with exactly one NetCDF state")
            data = archive.extractfile(states[0]).read()
            self.name = states[0].name
        with netcdf_file(io.BytesIO(data), mode="r", mmap=False) as file:
            self.time = float(file.t)
            self.reynolds = float(file.Re)
            self.alpha = float(file.alpha)
            self.length = 2*np.pi / self.alpha
            self.radius = np.array(file.variables["r"].data, dtype=float)
            variables = [file.variables[key] for key in ("Ur", "Ut", "Uz")]
            self.nk, self.nm, self.symmetry = (int(getattr(variables[0], attr)) for attr in ("K", "M", "Mp"))
            harmonics = (2*self.nk-1)*(self.nm-1)+self.nk
            assert all(v.shape == (2, harmonics, self.radius.size) for v in variables)
            self.raw = np.stack([
                v.data[0].T + 1j*v.data[1].T
                for v in variables
            ])
        assert np.all(np.diff(self.radius) > 0) and abs(self.radius[-1] - 1) < 1e-14

    def spectrum(self, nz, ntheta, total=True):
        """Array (component, r, k_z, m_theta) for an axial/azimuthal irfft2."""
        state = np.zeros((3, self.radius.size, nz, ntheta//2+1), dtype=complex)
        axial = min(self.nk-1, (nz-1)//2)
        indices = np.arange(1, axial+1)
        state[:, :, :axial+1, 0] = self.raw[:, :, :axial+1]
        state[:, :, -indices, 0] = self.raw[:, :, indices].conj()
        offsets = np.arange(-axial, axial+1)
        for m in range(1, min(self.nm-1, (ntheta-1)//(2*self.symmetry))+1):
            slot = (2*self.nk-1)*m
            state[:, :, offsets % nz, m*self.symmetry] = self.raw[:, :, slot+offsets]
        if total:
            state[2, :, 0, 0] += 1 - self.radius**2
        return state

    def physical(self, spectrum, ntheta):
        return np.fft.irfft2(spectrum, s=(spectrum.shape[-2], ntheta), axes=(-2, -1), norm="forward")

    def wavenumbers(self, nz, ntheta):
        axial = self.alpha * (np.fft.fftfreq(nz)*nz).round()[None, :, None]
        azimuth = np.arange(ntheta//2+1)[None, None, :]
        return axial, azimuth

    def derivatives(self, state, ntheta, width=9):
        d = radial_derivative_matrix(self.radius, width)
        dr = (d @ state.reshape(3, self.radius.size, -1)).reshape(state.shape)
        kz, azimuth = self.wavenumbers(state.shape[-2], ntheta)
        return dr, 1j*azimuth*state, 1j*kz*state

    def curl(self, state, ntheta, width=9):
        dr, dtheta, dz = self.derivatives(state, ntheta, width)
        inverse_r = (1/self.radius)[:, None, None]
        return np.stack((
            inverse_r*dtheta[2] - dz[1],
            dz[0] - dr[2],
            dr[1] + inverse_r*(state[1] - dtheta[0]),
        ))


def cartesian_disk(field, radius, size):
    """Interpolate scalar field (r,z,theta) to a voxel grid in a solid periodic pipe."""
    coord = 2*(np.arange(size)+.5)/size-1
    x, y = np.meshgrid(coord, coord, indexing="ij")
    distance = np.hypot(x, y)
    inside = distance <= 1
    r = np.clip(distance[inside], radius[0], radius[-1])
    upper = np.searchsorted(radius, r, side="right").clip(1, len(radius)-1)
    lower = upper - 1
    radial_ratio = ((r - radius[lower]) / (radius[upper] - radius[lower]))[:, None]
    theta_cells = np.mod(np.arctan2(y[inside], x[inside]), 2*np.pi) * field.shape[-1]/(2*np.pi)
    theta0 = np.floor(theta_cells).astype(int) % field.shape[-1]
    theta1 = (theta0+1) % field.shape[-1]
    theta_ratio = (theta_cells - np.floor(theta_cells))[:, None]
    near = field[lower, :, theta0]*(1-theta_ratio) + field[lower, :, theta1]*theta_ratio
    far = field[upper, :, theta0]*(1-theta_ratio) + field[upper, :, theta1]*theta_ratio
    measured = np.zeros((*x.shape, field.shape[1]))
    measured[inside] = near*(1-radial_ratio) + far*radial_ratio
    return measured, inside
