"""Run the published four-history solver at the two calibrated drive amplitudes."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch
import numpy as np
from matched import DATA, ForcedFlow, physical_start
import impulse_covariance as covariance
import fluid42_feedback as feedback


def measure(path, output):
    case=json.loads(path.read_text(encoding="utf-8"))
    calibration=json.loads((path.parent/("both_"+path.name)).read_text(encoding="utf-8"))["odd"]
    grid,dt,nu=case["grid"],case["dt"],case["nu"]
    # A changed force must leave the physical restart velocity unchanged.
    initial=physical_start(ForcedFlow(grid,1/nu,dt),case["seed"])
    def calibrated_flow(n,re,dt):
        obj=ForcedFlow(n,re,dt)
        obj.force*=calibration["ordinary_multiplier"]
        obj.base=obj.force/(obj.viscosity*obj.force_wave**2)
        return obj
    def fixed_start(flow,seed):
        return initial.copy()
    output.mkdir(exist_ok=True,parents=True)
    # The original solver accepts a fixed drive as a module constant. These
    # process-local substitutions also update its independent first-step control.
    with patch.object(covariance,"ForcedFlow",calibrated_flow), \
         patch.object(covariance,"physical_start",fixed_start), \
         patch.object(covariance,"DRIVE",calibration["drive"]), \
         patch.object(feedback,"DRIVE",calibration["drive"]):
        covariance.run(case["seed"],nu,"odd",grid,dt,case["horizon"],output)
    name=f"{case['seed']}_odd_n{grid}_nu{nu:g}_dt{dt:g}_T{case['horizon']:g}.json"
    rawpath=output/name
    raw=json.loads(rawpath.read_text(encoding="utf-8"))
    for key,expected in (("work_ordinary","ordinary_work"),("work_contact","port_work"),
                         ("loss","viscous_loss")):
        np.testing.assert_allclose(raw["integrals"][-1][key],calibration[expected],
                                   rtol=2e-8,atol=1e-10)
    raw["ordinary_multiplier"]=calibration["ordinary_multiplier"]
    raw["reservoir_drive"]=calibration["drive"]
    rawpath.write_text(json.dumps(raw,indent=2,allow_nan=False)+"\n",encoding="utf-8")


if __name__=="__main__":
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument("records",nargs="+")
    arg.add_argument("--input",type=Path,default=DATA)
    arg.add_argument("--output",type=Path,default=DATA/"channels")
    args=arg.parse_args()
    for pattern in args.records:
        for path in sorted(args.input.glob(pattern)):
            measure(path,args.output)
