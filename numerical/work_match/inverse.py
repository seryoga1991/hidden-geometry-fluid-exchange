"""Check the hidden work cost of reproducing one complete measured port signal."""
import argparse
import json
from pathlib import Path
import numpy as np
from matched import DATA, Contact, COUPLING, GAMMA, DRIVE


def replay(case, subdivisions):
    measurements=np.asarray(case["even"]["readouts"])
    odd=Contact(-1,case["dt"])
    rate,c=odd.rate,odd.c
    n=len(c)
    delta=case["dt"]/subdivisions
    state=np.zeros(1+2*n+6)
    max_force_error=0.
    max_original_difference=0.
    def rhs(state,U):
        y=state[0]
        z=state[1:n+1]
        actual=state[n+1:2*n+1]
        ydot=DRIVE-COUPLING*U-GAMMA*y
        ideal=c*y+z
        hidden_rate=rate*ideal
        d_z=-hidden_rate+c*(c@hidden_rate)
        rho=COUPLING*U+ydot+c@hidden_rate
        d_actual=-rate*actual+c*(rho-COUPLING*U)
        y_actual=c@actual
        return np.r_[ydot,d_z,d_actual,
                     DRIVE*y,rho*y_actual,GAMMA*y*y,actual@(rate*actual),
                     COUPLING*y*U,COUPLING*y_actual*U]
    for i in range(len(measurements)-1):
        left,right=measurements[i,0],measurements[i+1,0]
        for j in range(subdivisions):
            U=left+(right-left)*j/subdivisions
            change=(right-left)/subdivisions
            a=rhs(state,U)
            b=rhs(state+delta*a/2,U+change/2)
            d=rhs(state+delta*b/2,U+change/2)
            e=rhs(state+delta*d,U+change)
            state+=delta*(a+2*b+2*d+e)/6
            max_force_error=max(max_force_error,abs(state[0]-c@state[n+1:2*n+1]))
        max_original_difference=max(max_original_difference,abs(state[0]-measurements[i+1,1]))
    r_even,r_odd,d_even,d_odd,w_even,w_odd=state[-6:]
    y=state[0]
    odd_state=state[n+1:2*n+1]
    stored_gap=(odd_state@odd_state-y*y)/2
    rigorous_floor=(min(rate)-GAMMA)*d_even/GAMMA
    assert d_odd-d_even>=rigorous_floor
    assert abs(r_odd-r_even-stored_gap-(d_odd-d_even))<2e-9
    assert max_force_error<1e-10
    return dict(even_reservoir=r_even,odd_reservoir=r_odd,matched_fluid_work=w_even,
                fluid_work_difference=w_odd-w_even,even_hidden_loss=d_even,odd_hidden_loss=d_odd,
                comparison_floor=rigorous_floor,extra_terminal_storage=stored_gap,
                reservoir_ratio=r_odd/r_even,max_carrier_projection_error=max_force_error,
                input_interpolation_error=max_original_difference)


if __name__=="__main__":
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--input",type=Path,default=DATA)
    arg.add_argument("--output",type=Path,default=DATA/"inverse.json")
    args=arg.parse_args()
    rows={}
    for path in sorted(args.input.glob("*_nu*_n*_dt*.json")):
        if path.name.startswith("both_"):
            continue
        case=json.loads(path.read_text(encoding="utf-8"))
        low=replay(case,4)
        high=replay(case,8)
        high["time_step_change_in_odd_work"]=high["odd_reservoir"]-low["odd_reservoir"]
        rows[path.stem]=high
    args.output.write_text(json.dumps(rows,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print({k:v["reservoir_ratio"] for k,v in rows.items()})
