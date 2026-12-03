"""Reproduce the numerical groups in the regional-gluing fluid manuscript."""

import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parent
INPUTS = {
    "fluid41_pipe_openflow5300.tgz": (
        "https://www.openpipeflow.org/images/2/2b/Re5300.Retau180.5D.tgz",
        "35169ca439d2328ab0613169470d8638564997ce53b9a5a19d17a3868d10b88a",
    ),
    "fluid41_pipe_puff_public.tgz": (
        "https://www.openpipeflow.org/images/1/1c/Re1900a0.0625.tgz",
        "df7e6c3f5443d06b22e4146ad198a24823153f0950f6fb803eb099fc8ebdafbf",
    ),
    "fluid41_pipe_shell_Retau500.q.gz": (
        "https://newton.dma.uniroma1.it/pipe/planes/Retau500/Uz_wallparallel_yp9_Retau500.q.gz",
        "492d7047bd12bea2f3e4c18fba7b6ab83adc1f81e5e780a41bbc14f615fc79ab",
    ),
}


def run(filename, arguments=""):
    command = [sys.executable, filename, *arguments.split()]
    print(" ".join(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True,
                   env={**os.environ,"OPENBLAS_NUM_THREADS":"1"})


def obtain_inputs():
    for name,(url,digest) in INPUTS.items():
        path = ROOT/name
        if not path.exists():
            print(f"Downloading {name} from {url}",flush=True)
            request = Request(url,headers={"User-Agent":"Research-reproduction/1.0"})
            with urlopen(request,timeout=120) as response:
                body = response.read()
            if hashlib.sha256(body).hexdigest() != digest:
                raise ValueError(f"{name} differs from the original archive")
            path.write_bytes(body)
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"SHA256 mismatch for {path}")


def audit2d():
    run("fluid40_regimes.py","periodic --exact-base --burn 90 --stop 170")
    for label in ("periodic","periodic_fine","wall_fine"):
        run("fluid40_regimes.py",f"{label} --burn 90 --stop 170")


def periodic():
    for arguments in (
        "exact --size 48 --step .04 --time 2 --amplitude 0",
        "weak --size 32 --step .05 --time 30 --reynolds 10",
        "coarse --size 48 --step .04 --time 50",
        "fine --size 64 --step .025 --time 50",
        "seed94 --size 48 --step .04 --time 50 --seed 94",
    ):
        run("fluid41_kolmogorov.py",arguments)
    run("fluid41_kolm_analysis.py","exact weak coarse fine seed94")
    for arguments in (
        "--case exact --size 32 --step .0625 --amplitude 0 --burn 0 --final 45 --shadow",
        "--case stable --size 32 --step .0625 --reynolds 8 --burn 35 --final 65",
        "--case pilot --size 32 --step .05555555555555555 --shadow",
        "--case fine --size 48 --step .04",
        "--case other --size 32 --step .0625 --seed 94",
        "--case strong --size 32 --step .05 --seed 94 --reynolds 50",
        "--case long --size 32 --step .0625 --seed 94 --burn 110 --final 220 --shadow",
    ):
        run("fluid41_abc.py",arguments)
    run("fluid41_abc_summary.py")
    run("fluid41_clock_probe.py","coarse")


def pipe():
    obtain_inputs()
    for diagnostic in ("accounting","drag","shell","volume","puff","transient","work_topology"):
        run(f"fluid41_pipe_{diagnostic}.py")


def feedback():
    for case,label in (("coarse","seed27"),("seed94","seed94")):
        run("fluid42_feedback.py",f"--case {case} --label {label}")
    run("fluid42_feedback.py","--case coarse --step .02 --time 2 --label dt_half")
    run("fluid42_feedback.py","--checks")
    run("fluid42_feedback_graph.py")
    run("fluid42_feedback_analysis.py","seed27 seed94 --refine seed27 dt_half")


def onset():
    for arguments in (
        "--label seed27 --seed 27",
        "--label seed94 --seed 94",
        "--label fine27 --seed 27 --size 48 --step .025 --time 8",
        "--label fine94 --seed 94 --size 48 --step .025 --time 5.2",
    ):
        run("fluid42_onset.py",arguments)
    run("fluid42_onset_linear.py")
    run("fluid42_onset_linear.py","--size 48 --label n48")
    run("fluid42_onset_linear.py","--size 64 --label n64")
    run("fluid42_onset_summary.py")
    run("fluid42_onset_topology.py","seed27 seed94 fine27 fine94")


def quick():
    run("fluid41_topology_check.py")
    run("fluid41_kolmogorov.py","exact --size 48 --step .04 --time 2 --amplitude 0")


def main():
    choices = {"quick":quick, "audit2d":audit2d, "periodic":periodic,
               "pipe":pipe, "feedback":feedback, "onset":onset}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group",choices=(*choices,"all"))
    args = parser.parse_args()
    for group in choices.values() if args.group == "all" else (choices[args.group],):
        group()


if __name__ == "__main__":
    main()
