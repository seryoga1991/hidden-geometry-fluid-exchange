# Reproducing the matched-work comparison

Run the following commands from the public repository root in the environment used for the periodic solver (Python with NumPy). They produce eight parameter cases, including the separate time-step and combined grid/time controls. The original checkpoints are the two archived three-dimensional velocity fields in `numerical/`. The default output directory is `generated/work_match/`.

    python numerical/work_match/matched.py --seed coarse
    python numerical/work_match/matched.py --seed seed94
    python numerical/work_match/matched.py --seed coarse --nu .00625 --grid 48 --dt .02
    python numerical/work_match/matched.py --seed coarse --nu .00625 --grid 64 --dt .02
    python numerical/work_match/match_both.py "coarse_*.json" "seed94_*.json"
    python numerical/work_match/channels.py "coarse_*.json" "seed94_*.json"
    python numerical/work_match/inverse.py
    python numerical/work_match/summary.py

Each base JSON has the even reference, the original odd sector, the odd sector tuned to match contact work, and the disabled-contact control. The `both_` files contain the final odd simulations separately calibrated against both fluid inputs. Each sampled readout records velocity projection, carrier projection and instantaneous contact power, in that order. Flux and heat arrays are integrated over the whole observation window, and the six cutoffs appear in the base file. The independently integrated four-component history records are in `channels/`; the even comparison uses the published reference in `reference/history_records/3d/`. The summary lists signed work-matched differences, and `inverse.json` contains independent checks of the continuous-time driving cost inequality.

In the main runs the physical mesh is 48 cubed and the horizon is 0.8. At each of three viscosities both signs start from exactly the same velocity within a checkpoint. The odd controller varies its constant drive and, for the second match, the ordinary-force amplitude. The algorithm uses all four Runge–Kutta stage work rates, a scalar secant iteration, and then a two-variable Jacobian update. Each mean input is checked to relative tolerance 1e−8 in the final pair. The disabled case is an unmatched baseline with zero contact power. The transfer is calculated by a three-dimensional, two-thirds-dealiased, integrating-factor spectral solver. The independent high-band energy identity, pressure impulse covariance and lower-viscosity 64-cubed comparison test different parts of the calculation. The inverse drive uses the linearly interpolated even velocity projection and repeats the ring integration at two substeps per accuracy level.

This experiment covers a short transient from two specified checkpoints with a small coherent drive. It supplies neither a statistical ensemble of turbulent states nor evidence of an inviscid dissipation plateau. The manuscript gives the assumptions under which the complete force trace can be matched exactly.

The separate two-port example uses analytical smooth initial data and applies the same total instantaneous power in two force directions. Run `python numerical/work_match/two_ports.py --output two_ports.json` from the repository root. The five flux samples per trajectory and the slope and energy audits are in [the reference output](../../reference/work_match/two_ports.json).
