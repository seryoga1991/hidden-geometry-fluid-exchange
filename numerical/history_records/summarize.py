"""Check the measured four-channel covariance and short-time seam expansion."""
import argparse
import json
from pathlib import Path

import numpy as np

from impulse_covariance import HERE, Contact, COUPLING, DRIVE, ForcedFlow, mode, physical_start


def compact(case):
    row = case["integrals"][-1]
    m = np.asarray(row["gram"])
    pressure_omitted = [0,2,3]
    residual = m[3,3] - m[3,:3] @ np.linalg.solve(m[:3,:3],m[:3,3])
    assert 0<=residual<=m[3,3]
    return dict(seed=case["seed"], nu=case["nu"], sector=case["sector"], grid=case["n"], dt=case["dt"],
                loss=row["loss"], drop_pressure=m[np.ix_(pressure_omitted,pressure_omitted)].sum(),
                gross_contact=m[3,3], pressure_contact=2*m[1,3],
                linear_contact_residual=residual, upstream_pressure=2*m[0,1],
                contact_in_total=m.sum()-m[:3,:3].sum(), pressure_in_total=m.sum()-m[np.ix_(pressure_omitted,pressure_omitted)].sum(),
                raw_check_max=np.max(np.abs(m-row["raw"])), contact_raw_error=abs(m[3,3]-row["raw"][3][3]),
                energy_budget_error=abs(row["energy_budget_loss"]-m.sum()), tail=case["max_viscous_tail_fraction"],
                work_ordinary=row["work_ordinary"], work_contact=row["work_contact"])


def onset(cases):
    sim = ForcedFlow(48,40,.04)
    profile=mode(sim)
    slope=COUPLING*(DRIVE-COUPLING*sim.inner(profile,physical_start(sim,"coarse")))
    contacts=[Contact(h,.04) for h in (1,-1)]
    rates=[float(r.c @ (r.rate*r.c)) for r in contacts]
    grad_sq=sim.inner(profile,sim.k2*profile)
    lead5=grad_sq*slope**2/20
    lead6=grad_sq*slope**2*(rates[1]-rates[0])/36
    u=physical_start(sim,"coarse")
    velocity=sim.physical(u)
    def advection(field):
        values=sim.physical(field)
        return -1j*sum(sim.k[i]*sim.transform(velocity[i]*values) for i in range(3))*sim.keep
    adv_u=advection(u)
    pressure=-sim.k*(np.sum(sim.k*adv_u,axis=0)*sim.inv_k2)
    orthogonality=sim.inner(pressure,sim.k2*profile)
    assert abs(orthogonality)<1e-12
    # Terms with the Laplacian, the time derivative of pressure, or the
    # second time derivative of the scalar contact amplitude are orthogonal.
    pc5=slope*(sim.inner(pressure,sim.k2*advection(profile))/30
               +sim.inner(advection(pressure),sim.k2*profile)/20)
    diag = {}
    for case in cases:
        if case["time"]>=.8:
            continue
        for row in case["integrals"]:
            diag.setdefault(row["t"],{})[case["sector"]]=row["gram"]
    rows=[]
    for t, by in sorted(diag.items()):
        g5=by["even"][3][3]/(sim.viscosity*t**5)
        g6=(by["even"][3][3]-by["odd"][3][3])/(sim.viscosity*t**6)
        observed_pc=by["even"][1][3]/(sim.viscosity*t**5)
        rows.append(dict(T=t,even_coefficient=g5,even_vs_asymptotic=g5/lead5,
                         seam_coefficient=g6,seam_vs_asymptotic=g6/lead6,
                         pressure_contact_T5=observed_pc,pressure_contact_vs_asymptotic=observed_pc/pc5))
    return dict(slope=slope, rates=rates, grad_profile_sq=grad_sq, coefficient_T5=lead5,
                coefficient_seam_T6=lead6, coefficient_pressure_contact_T5=pc5,
                pressure_contact_T4_inner_product=orthogonality, rows=rows)


if __name__=="__main__":
    arg=argparse.ArgumentParser()
    arg.add_argument("--input",type=Path,default=Path("generated/history_records/3d"),help="Directory with the 26 generated runs.")
    arg.add_argument("--reference",type=Path,help="Compare all summary values with this reference JSON.")
    args=arg.parse_args()
    cases=[json.loads(p.read_text(encoding="utf8")) for p in sorted(args.input.glob("*_T*.json"))]
    if len(cases)!=26:
        raise ValueError(f"Expected the full 26-run dataset, found {len(cases)} in {args.input}.")
    rows=[compact(x) for x in cases if abs(x["time"]-.8)<1e-10]
    result=dict(budget=rows,onset=onset(cases))
    if args.reference:
        expected=json.loads(args.reference.read_text(encoding="utf8"))
        def compare(actual,want):
            if isinstance(want,dict):
                assert actual.keys()==want.keys()
                for key in want:
                    compare(actual[key],want[key])
            elif isinstance(want,list):
                assert len(actual)==len(want)
                for got,ref in zip(actual,want):
                    compare(got,ref)
            elif isinstance(want,str):
                assert actual==want
            else:
                np.testing.assert_allclose(actual,want,rtol=1e-6,atol=2e-12)
        compare(result,expected)
        print("All summary entries agree with the reference.")
    (args.input/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print(json.dumps(result["onset"],indent=2))
