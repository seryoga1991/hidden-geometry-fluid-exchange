"""Compare same-endpoint forces in the stationary reciprocal periodic shear.

Evaluate finite-viscosity covariances, the analytic crossover curve and
Gaussian-mixture measurement probabilities. Units set coupling, bath damping
and bath temperature to one. Only NumPy and SciPy are required.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.linalg import expm, solve_sylvester
from scipy.special import erfc, gammainc, gamma


def stationary_covariance(generator, noise, step=0.5):
    """Solve M C + C M.T = -noise via a Cayley transform and doubling."""
    identity = np.eye(len(generator))
    denominator = identity - step * generator
    power = np.linalg.solve(denominator, identity + step * generator)
    transformed_noise = np.linalg.solve(denominator, noise)
    covariance = 2 * step * np.linalg.solve(denominator, transformed_noise.T).T
    for _ in range(40):
        covariance += power @ covariance @ power.T
        power = power @ power
        if np.linalg.norm(power) < 1e-12:
            return (covariance + covariance.T) / 2
    raise RuntimeError("The stationary covariance did not converge")


def limiting_power(scaled_lag, nodes=8192):
    # Dimensionless Chapter 38 case g=alpha=bath temperature=1, complex port.
    y = (np.arange(nodes)+.5)*(2*np.pi/nodes)
    cosine = abs(np.cos(y))
    spectrum = 4*cosine**2 / ((cosine+1)**2 + (np.sin(y)*cosine)**2)
    abscissa = (2/3)*scaled_lag**3*cosine**2
    avg_exp = np.ones_like(abscissa)
    resolved = abscissa > 1e-7
    avg_exp[resolved] = gamma(1/3)*gammainc(1/3, abscissa[resolved])/(3*abscissa[resolved]**(1/3))
    avg_exp[~resolved] -= abscissa[~resolved]/4
    return float(.5*np.mean(spectrum*(1-avg_exp)))


def split(viscosity, cutoff, scaled_lags):
    """Split the variance into direct, incoming, and signed cross terms."""
    modes = np.arange(-cutoff, cutoff+1)
    derivative2 = 1+modes**2
    n = len(modes)
    advection = (np.diag(np.ones(n-1),1)-np.diag(np.ones(n-1),-1))/2
    drift = np.zeros((n+1,n+1))
    drift[:-1,:-1] = advection-np.diag(viscosity*derivative2)
    drift[cutoff,-1] = 1.
    drift[-1,cutoff] = -1.
    drift[-1,-1] = -1.
    fluid = drift[:-1,:-1].copy()
    noise = np.zeros_like(drift)
    noise[-1,-1] = 4
    cov = stationary_covariance(drift,noise)
    fluid_cov = cov[:-1,:-1]
    power = viscosity*np.dot(derivative2, np.diag(fluid_cov))
    assert abs(power - cov[cutoff,-1]) < 1e-9
    cross_start = cov[:,:-1]
    cross_integral = solve_sylvester(drift,fluid.T,-cross_start)
    residual = drift@cross_integral+cross_integral@fluid.T+cross_start
    assert np.linalg.norm(residual) < 1e-7*max(1,np.linalg.norm(cross_start))
    rows = []
    for label, lag in [("fixed",1.)]+[(float(v),float(v)/viscosity**(1/3)) for v in scaled_lags]:
        evolution = expm(lag*fluid)
        full = expm(lag*drift)
        incoming_int = np.trace(fluid_cov-evolution@fluid_cov@evolution.T)/2
        cross = (cross_integral-full@cross_integral@evolution.T)[:-1,:]
        corr_with_total = viscosity*np.dot(derivative2,np.diag(cross))
        direct_int = lag*power + incoming_int - 2*corr_with_total
        src, old = direct_int/lag, incoming_int/lag
        assert src > -1e-9 and old >= 0
        assert abs(np.sqrt(power)-np.sqrt(old)) <= np.sqrt(max(0,src))+1e-9
        rows.append(dict(label=label,lag=lag,force_only=src,upstream_only=old,
                         cross_contribution=power-src-old,total=power))
    return dict(nu=viscosity,cutoff=cutoff,rows=rows)


def open_measurement(scale=2., samples=60000, intervals=128, seed=314159):
    """Limit Gaussian mixture via exact Brownian/integrated-Brownian increments."""
    rng = np.random.default_rng(seed)
    cosine = abs(np.cos(rng.uniform(0,2*np.pi,size=samples)))
    spectrum = 4*cosine**2/((cosine+1)**2+(1-cosine**2)*cosine**2)
    brownian = np.zeros(samples)
    integrated = np.zeros(samples)
    phase_weight = np.zeros(samples)
    fine = np.zeros(samples)
    coarse = np.zeros(samples)
    old_coarse = phase_weight
    dt = scale/intervals
    for step in range(1,intervals+1):
        z,bridge = rng.standard_normal((2,samples))
        integrated += dt*brownian+dt**1.5*(z/2+bridge/np.sqrt(12))
        brownian += dt**.5*z
        current = 2*(1-np.cos(2*cosine*integrated))
        fine += (phase_weight+current)/(2*intervals)
        if step%2==0:
            coarse += (old_coarse+current)/intervals
            old_coarse = current
        phase_weight = current
    variance = spectrum*fine
    def summarize(a):
        return dict(mean=float(a.mean()),se=float(a.std(ddof=1)/samples**.5))
    power = summarize(variance/4)
    assert abs(power["mean"]-limiting_power(scale)) < 5*power["se"]
    events = {}
    for threshold in (.5,1.):
        def tails(var):
            return erfc(threshold / np.sqrt(2*np.maximum(var,1e-100)))
        prob = tails(variance)
        events[str(threshold)] = dict(**summarize(prob),
                                      coarse_minus_fine=float(np.mean(tails(spectrum*coarse)-prob)))
    return dict(scaled_lag=scale,samples=samples,steps=intervals,rng_seed=seed,
                direct_power=power,threshold_probabilities=events)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("shear.json"),
                        help="where to save the results (default: ./shear.json)")
    args = parser.parse_args()
    scales = (.5,1.,2.,4.)
    cases = ((.01,28,40),(.001,43,58),(.0001,75,100),(.00001,150,190))
    results = []
    for nu, n, m in cases:
        base, fine = (split(nu,count,scales) for count in (n,m))
        diff = max(abs(a[k]-b[k]) for a,b in zip(base["rows"],fine["rows"])
                   for k in ("force_only","upstream_only","total"))
        fine["cutoff_check"]=dict(lower=n,max_abs_difference=diff)
        print(nu,diff,[round(v["force_only"],8) for v in fine["rows"]],flush=True)
        results.append(fine)
    all_data = dict(parameters=dict(g=1,alpha=1,bath_temperature=1),
                    limiting_curve={str(x):limiting_power(x) for x in scales},
                    limit_threshold_check=open_measurement(),
                    cases=results)
    print(all_data["limiting_curve"],flush=True)
    args.output.write_text(json.dumps(all_data,indent=2)+"\n",encoding="utf-8")


if __name__ == "__main__":
    main()
