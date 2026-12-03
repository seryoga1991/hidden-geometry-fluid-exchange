"""Measure localization and an axial-winding obstruction in a public pipe puff."""

import json
from pathlib import Path

import numpy as np

from fluid41_pipe_openflow import PipeSnapshot, cartesian_disk


ROOT = Path(__file__).resolve().parent


def shortest_fraction_width(energy, fraction):
    cumulative = np.r_[0., np.cumsum(np.tile(energy, 2))]
    start = np.arange(len(energy))
    stop = np.searchsorted(cumulative, cumulative[start] + fraction*np.sum(energy))
    return int(np.min(stop-start))


def main():
    pipe = PipeSnapshot(ROOT / "fluid41_pipe_puff_public.tgz")
    nz, ntheta = 768, 48
    departure = pipe.spectrum(nz, ntheta, total=False)
    velocity = pipe.physical(departure, ntheta)
    density = np.sum(velocity**2, axis=0).mean(axis=-1)
    radial = pipe.radius
    energy = 4*np.trapz(radial[:, None]*density, radial, axis=0)
    circulation = pipe.curl(departure, ntheta)
    # Vorticity difference in units U_b/R.
    vort = 2*np.sqrt(np.sum(pipe.physical(circulation, ntheta)**2, axis=0))
    readings = []
    for disk_size, stride in ((32,2),(48,1)):
        box, disk = cartesian_disk(vort[:, ::stride], radial, disk_size)
        measured = box[disk]
        for target in (.1,.2,.3,.5):
            threshold = np.quantile(measured, 1-target)
            selected = measured >= threshold
            # A single empty cross-section intersects every path of nonzero axial degree.
            counts = np.sum(selected, axis=0)
            readings.append({
                "grid": [disk_size, disk_size, nz//stride],
                "target_fraction": target,
                "threshold": float(threshold),
                "empty_axial_slices": int(np.count_nonzero(counts == 0)),
                "axial_winding_excluded": bool(np.any(counts == 0)),
            })
    rms_cdf = np.sqrt(np.mean(vort**2))
    result = {
        "snapshot": pipe.name,
        "archive_time": pipe.time,
        "bulk_reynolds": pipe.reynolds,
        "length_in_R": pipe.length,
        "grid_azimuth_radial_axial": [ntheta, radial.size, nz],
        "bulk_departure_energy": float(np.mean(energy)),
        "peak_departure_energy": float(np.max(energy)),
        "mean_departure_energy_lowest_half_of_axial_sections": float(np.mean(np.sort(energy)[:nz//2])),
        "vorticity_departure_rms_on_native_unweighted_samples": float(rms_cdf),
        "axial_participation_length": float((np.mean(energy)**2/np.mean(energy**2))*pipe.length),
        "shortest_interval_with_90_percent_energy": float(
            shortest_fraction_width(energy,.90)*pipe.length/nz),
        "maximum_wall_departure_speed_in_Ub": float(2*np.max(abs(velocity[:,-1]))),
        "axial_energy_profile": energy.tolist(),
        "departure_vorticity_excursions": readings,
    }
    (ROOT / "fluid41_pipe_puff.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print(json.dumps({key: value for key,value in result.items() if key != "axial_energy_profile"}, indent=2))


if __name__ == "__main__":
    main()
