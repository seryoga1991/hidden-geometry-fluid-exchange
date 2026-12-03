"""Compare where mean-flow work occurs with a hard axial sign comparison."""

import json
from pathlib import Path

import numpy as np

from fluid41_pipe_openflow import PipeSnapshot, cartesian_disk, radial_derivative_matrix
from fluid41_pipe_volume import physics
from fluid41_topology import measure_mask


ROOT = Path(__file__).resolve().parent


def fraction(weights, mask):
    return float(np.sum(weights[mask]) / np.sum(weights))


def compare(pipe, nxy, nz):
    ntheta = 192
    spectrum = pipe.spectrum(nz, ntheta)
    curl = pipe.physical(pipe.curl(spectrum,ntheta),ntheta)
    vorticity = np.sqrt(np.sum(curl**2,axis=0))
    velocity = pipe.physical(spectrum,ntheta)
    radial = velocity[0] - np.mean(velocity[0],axis=(1,2),keepdims=True)
    axial = velocity[2] - np.mean(velocity[2],axis=(1,2),keepdims=True)
    shear = radial_derivative_matrix(pipe.radius) @ spectrum[2,:,0,0].real
    production = -8*radial*axial*shear[:,None,None]
    score, disk = cartesian_disk(vorticity,pipe.radius,nxy)
    work, _ = cartesian_disk(production,pipe.radius,nxy)
    p = work[disk]
    positive = np.maximum(0,p)
    negative = np.maximum(0,-p)
    result = []
    for selected_fraction in (.1,.2,.3,.5):
        threshold = np.quantile(score[disk],1-selected_fraction)
        mask = disk[...,None] & (score >= threshold)
        guarded = np.pad(mask, ((1,1),(1,1),(0,0)))
        measured = measure_mask(guarded,characters=((0,0,1),),return_eligible=True)
        compatible = measured["compatible_mask"]["z"][1:-1,1:-1]
        assert np.all(compatible <= mask)
        selected = mask[disk]
        consistent = compatible[disk]
        np.testing.assert_allclose(consistent.sum()/selected.sum(),measured["compatible_fraction"]["z"])
        result.append({
            "selected_fraction": selected_fraction,
            "compatible_fraction_of_selected": measured["compatible_fraction"]["z"],
            "selected_fraction_of_total_positive_work": fraction(positive,selected),
            "compatible_fraction_of_total_positive_work": fraction(positive,consistent),
            "selected_fraction_of_total_negative_work": fraction(negative,selected),
            "compatible_fraction_of_total_negative_work": fraction(negative,consistent),
            "signed_work_selected": float(np.sum(p[selected])/p.size),
            "signed_work_compatible": float(np.sum(p[consistent])/p.size),
        })
    return {
        "grid": [nxy,nxy,nz], "mean_signed_production_over_Ub3_per_R": float(np.mean(p)),
        "mean_positive_production_over_Ub3_per_R": float(np.mean(positive)),
        "mean_negative_magnitude_over_Ub3_per_R": float(np.mean(negative)),
        "observations": result,
    }


class ReflectedPipe(PipeSnapshot):
    def spectrum(self, nz, ntheta, total=True):
        state = super().spectrum(nz,ntheta,total)
        reflected = state[:,:,(-np.arange(nz)) % nz,:].copy()
        reflected[:2] *= -1
        return reflected


def main():
    source = ROOT / "fluid41_pipe_openflow5300.tgz"
    pipe = PipeSnapshot(source)
    reflected = physics(ReflectedPipe(source),False,9)
    original = json.loads((ROOT / "fluid41_pipe_volume.json").read_text(encoding="utf-8"))["turbulent"]
    flux = "axial_energy_flux_over_Ub3_per_R"
    stretch = "vortex_stretching_over_Ub3_per_R3"
    np.testing.assert_allclose(reflected[flux],-np.array(original[flux]),atol=1e-12)
    np.testing.assert_allclose(reflected[stretch],-original[stretch],atol=1e-11)
    output = {
        "production_overlap": [compare(pipe,size,nz) for size,nz in ((48,192),(64,240))],
        "kinematic_reflection": {key: reflected[key] for key in (flux,stretch,"Darcy_friction")},
    }
    Path(__file__).with_suffix(".json").write_text(json.dumps(output,indent=2)+"\n", encoding="utf-8")
    print(json.dumps(output,indent=2))


if __name__ == "__main__":
    main()
