"""Reduce paired contrasts from the raw calibrated runs and signed Gram records."""
import argparse
import json
from pathlib import Path
import numpy as np
from matched import DATA, PUBLIC


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def percent(odd, even):
    return 100*(np.asarray(odd)/np.asarray(even)-1)


def residual(gram):
    return gram[3,3]-gram[3,:3]@np.linalg.solve(gram[:3,:3],gram[:3,3])


def summary(directory):
    rows=[]
    for path in sorted(directory.glob("both_*.json")):
        base=read(directory/path.name[5:])
        odd=read(path)["odd"]
        even=base["even"]
        seed,nu,grid,dt=base["seed"],base["nu"],base["grid"],base["dt"]
        name=f"{seed}_odd_n{grid}_nu{nu:g}_dt{dt:g}_T{base['horizon']:g}.json"
        ref=PUBLIC.parent/"reference"/"history_records"/"3d"/name.replace("_odd_","_even_")
        g_even=np.asarray(read(ref)["integrals"][-1]["gram"])
        g_odd=np.asarray(read(directory/"channels"/name)["integrals"][-1]["gram"])
        row=dict(case=path.name[5:-5],seed=seed,grid=grid,dt=dt,nu=nu,
                 even_loss=even["viscous_loss"],even_flux=even["flux"],
                 work_error=max(abs(odd[k]/even[k]-1) for k in ("ordinary_work","port_work")),
                 odd_fixed_drive_contact_work_change_pct=percent(base["odd"]["port_work"],even["port_work"]),
                 odd_two_work_flux_change_pct=percent(odd["flux"],even["flux"]).tolist(),
                 odd_two_work_loss_change_pct=percent(odd["viscous_loss"],even["viscous_loss"]),
                 even_contact_variance=g_even[3,3],odd_contact_variance=g_odd[3,3],
                 odd_contact_variance_change_pct=percent(g_odd[3,3],g_even[3,3]),
                 even_pressure_contact_term=2*g_even[1,3],odd_pressure_contact_term=2*g_odd[1,3],
                 even_orthogonal_contact_residual=residual(g_even),
                 odd_orthogonal_contact_residual=residual(g_odd),
                 odd_drive=odd["drive"],odd_body_multiplier=odd["ordinary_multiplier"],
                 max_shell_energy_error=max(odd["shell_error"],even["shell_error"]))
        rows.append(row)
    assert len(rows)==8
    return rows


if __name__=="__main__":
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--input",type=Path,default=DATA)
    arg.add_argument("--output",type=Path,default=DATA/"summary.json")
    args=arg.parse_args()
    args.output.write_text(json.dumps(summary(args.input),indent=2,allow_nan=False)+"\n",encoding="utf-8")
