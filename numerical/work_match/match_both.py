"""Independently match the two realized fluid-work budgets on each stored restart."""
import argparse
import json
from pathlib import Path
import numpy as np
from matched import DATA, ForcedFlow, physical_start, solve


def works(run):
    return np.array([run["port_work"],run["ordinary_work"]])


def match_both(path):
    case=json.loads(path.read_text(encoding="utf-8"))
    flow=ForcedFlow(case["grid"],1/case["nu"],case["dt"])
    start=physical_start(flow,case["seed"])
    target=works(case["even"])
    single=case["odd_matched"]
    plain=case["odd"]
    x=np.array([single["drive"],1.])
    current=works(single)
    def execute(x):
        return solve(flow,start,-1,x[0],case["horizon"],ordinary_multiplier=x[1])
    drive_slope=(current-works(plain))/(x[0]-plain["drive"])
    perturbed=execute(x+[0.,1e-4])
    ordinary_slope=(works(perturbed)-current)/1e-4
    jac=np.column_stack((drive_slope,ordinary_slope))
    log=[]
    for _ in range(5):
        step=np.linalg.solve(jac,target-current)
        x+=step
        run=execute(x)
        new=works(run)
        log.append(dict(drive=x[0],ordinary_multiplier=x[1],difference=(new-target).tolist()))
        if np.max(abs((new-target)/target))<1e-8:
            break
        jac+=np.outer(new-current-jac@step,step)/(step@step)
        current=new
    else:
        raise RuntimeError("Both works did not converge")
    (path.parent/("both_"+path.name)).write_text(json.dumps(dict(odd=run,iterations=log),indent=2)+"\n",encoding="utf-8")
    print(path.name, x, (new-target)/target, "heat difference",run["viscous_loss"]-case["even"]["viscous_loss"],flush=True)


if __name__=="__main__":
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument("records",nargs="+")
    arg.add_argument("--input",type=Path,default=DATA)
    args=arg.parse_args()
    for pattern in args.records:
        for path in sorted(args.input.glob(pattern)):
            match_both(path)
