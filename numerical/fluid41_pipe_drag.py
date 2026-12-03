"""Reynolds-stress contribution to drag and production in public pipe DNS profiles."""

import json
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator


ROOT = Path(__file__).resolve().parent
CASES = (
    (180,5300,180.3,.03700), (500,17000,495.6,.02719),
    (1140,44000,1132.2,.02119), (2000,82500,1972.,.01828),
    (3000,133000,3026.8,.01657), (6000,285000,6006.4,.01421),
    (12000,612000,12054.5,.01242),
)


def mean_weights(y, density, boundaries):
    cumulative = np.r_[0., np.cumsum(np.diff(y)*(density[:-1]+density[1:])/2)]
    return {
        "integral": float(cumulative[-1]),
        "fraction_within": [float(x/cumulative[-1])
                            for x in np.interp(boundaries,y,cumulative)],
        "half_integral_at_y_over_R": float(np.interp(cumulative[-1]/2,cumulative,y)),
    }


def evaluate(tag, reynolds, friction_reynolds, friction):
    profile = np.loadtxt(ROOT / f"fluid41_pipe_retau{tag}.dat",comments=("#","%"))
    r_times_wall_stress = friction / 8
    bulk_conversion = np.sqrt(r_times_wall_stress)
    sample_distances = np.r_[0., profile[:,0]/friction_reynolds, 1.]
    y = np.linspace(0,1,80001)
    radius = 1-y
    stress = np.interp(y,sample_distances,np.r_[0.,profile[:,6],0.])
    mean_interpolator = PchipInterpolator(sample_distances,np.r_[0.,profile[:,1],profile[-1,1]])
    reported_velocity = bulk_conversion*mean_interpolator(y)
    shear = mean_interpolator.derivative()(y)/friction_reynolds
    stress_shear = radius-stress
    velocity_from_stress = friction_reynolds*bulk_conversion*np.r_[
        0.,np.cumsum(np.diff(y)*(stress_shear[:-1]+stress_shear[1:])/2),
    ]
    bounds = [15/friction_reynolds,30/friction_reynolds,.10,.20]
    add_friction = mean_weights(y,32*r_times_wall_stress*radius**2*stress,bounds)
    power_scale = reynolds/2*r_times_wall_stress**2
    production = mean_weights(y,2*radius*stress*shear*power_scale,bounds)
    production_from_stress_difference = float(np.trapz(2*radius*stress*stress_shear*power_scale,x=y))
    dissipate_mean = float(np.trapz(2*radius*shear**2*power_scale,x=y))
    bulk_from_profile = float(np.trapz(2*radius*reported_velocity,x=y))
    bulk_from_stress = float(np.trapz(2*radius*velocity_from_stress,x=y))
    return {
        "archive_case": tag, "Re_b": reynolds, "Re_tau": friction_reynolds,
        "Darcy_friction": friction, "laminar_Darcy_friction": 64/reynolds,
        "reconstructed_friction": 64/reynolds + add_friction["integral"],
        "extra_friction": add_friction, "production": production,
        "production_fraction_of_input": production["integral"]/(friction/4),
        "production_from_subtracted_momentum_profile": production_from_stress_difference,
        "mean_flow_viscous_dissipation": dissipate_mean,
        "peak_production_y_plus": float(y[np.argmax(stress*shear)]*friction_reynolds),
        "bulk_from_archived_velocity": bulk_from_profile,
        "bulk_from_momentum_gradient": bulk_from_stress,
        "near_wall_production_exponent": float(np.polyfit(
            np.log(profile[:5,0]),
            np.log(profile[:5,6]*mean_interpolator.derivative()(sample_distances[1:6])/friction_reynolds),
            1,
        )[0]),
    }


def main():
    rows = [evaluate(*case) for case in CASES]
    odd = np.arange(1,402,2,dtype=float)
    n,m = odd[:,None],odd[None,:]
    square_torsion_over_area = float(64/np.pi**6*np.sum(1/(n*n*m*m*(n*n+m*m))))
    result = {
        "thresholds_for_fractions": ["y+ ≤ 15","y+ ≤ 30","y/R ≤ 0.10","y/R ≤ 0.20"],
        "profiles": rows,
        "equal_area_square_to_circle_laminar_pressure_gradient": 1/(8*np.pi*square_torsion_over_area),
    }
    Path(__file__).with_suffix(".json").write_text(json.dumps(result,indent=2)+"\n", encoding="utf-8")
    for row in rows:
        print(row)
    print("square to circle laminar gradient",result["equal_area_square_to_circle_laminar_pressure_gradient"])


if __name__ == "__main__":
    main()
