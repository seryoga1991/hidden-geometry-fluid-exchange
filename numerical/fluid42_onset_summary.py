"""Summarize matched duration tests and late 3D flux samples."""

import json
from pathlib import Path

import numpy as np

from fluid42_onset import first_departure


ROOT = Path(__file__).parent


def load(name):
    p = ROOT/f"fluid42_onset_{name}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def summarize(data):
    j = data["K"].index(8)
    stats = {}
    for label, branch in data["branches"].items():
        rows = branch["snapshots"]
        late = [r for r in rows if r["time"]>=8.-1e-10]
        ends = late and late[-1]["time"]>=12.-1e-10
        times = [r["time"] for r in late]
        measured_modes = branch["first_spanwise_crossing"]
        measurement = (np.searchsorted([r["time"] for r in rows], measured_modes)
                       if measured_modes is not None else -1)
        critical = rows[measurement]
        eig = np.asarray(branch["carrier_eigenvalues"])
        lowest = np.abs(eig-min(eig))<1e-8 if eig.size else []
        samples = {}
        for time in (.2,critical["time"],rows[-1]["time"]):
            r = rows[round(time/.2)]
            en = np.asarray(r["carrier_mode_energies"])
            if en.size and en.sum():
                samples[str(round(time,5))] = {
                    "energy":float(en.sum()),
                    "lowest_eigenvalue_share":float(en[lowest].sum()/en.sum()),
                }
        stats[label] = {
            "first_spanwise_crossing":measured_modes,
            "first_crossplane_crossing":branch["first_crossplane_crossing"],
            "initial_span":branch["initial_span"],
            "additional_threshold_crossings": {
                str(threshold):first_departure(
                    np.asarray(branch["spanwise_curve"]),np.asarray(branch["time_grid"]),threshold,
                )
                for threshold in (.05,.2)
            },
            "low_carrier_mode_share":samples,
            "eta_kmax_at_first_sample_after_crossing":critical["kmax_eta"],
            "tail_dissipation_at_first_sample_after_crossing":critical["tail_dissipation_fraction"],
            "flux_8_to_12":float(np.trapz([r["kinetic_flux"][j] for r in late],times)/4) if ends else None,
            "max_late_tail_dissipation":max(r["tail_dissipation_fraction"] for r in late) if ends else None,
        }
    return {"size":data["grid"],"seed":data["seed"],"dt":data["dt"],
            "branches":stats}


if __name__ == "__main__":
    labels = ("seed27","seed94","fine27","fine94")
    results = {label:summarize(data) for label in labels if (data:=load(label))}
    (ROOT/"fluid42_onset_summary.json").write_text(json.dumps(results,indent=2)+"\n",encoding="utf-8")
    for k,row in results.items():
        print(k,{key:(b["first_spanwise_crossing"],b["flux_8_to_12"])
                 for key,b in row["branches"].items()})
