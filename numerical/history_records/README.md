# Reproduce the paired-history measurements

Run the following commands from the repository root after installing the dependencies in `numerical/requirements.txt`. Each experiment has its own reference output in [reference/history_records](../../reference/history_records/).

| Experiment | Command | Quantity to compare |
|---|---|---|
| Shared or independently redrawn launch in a viscous Burgers shock | `python numerical/history_records/shock_pairs.py` | Escape-side disagreement probabilities 0.4 and 0.5 |
| Formation of a shock from smooth periodic data | `python numerical/history_records/hopf_cole.py` | Integrated viscous loss, its energy-balance check and the Hopf–Cole history weights |
| Pressure in decaying ABC flow | `python numerical/history_records/abc_pair.py` | Exact loss 0.142744 and the paired Monte Carlo measurement with and without pressure |
| Stationary reciprocal shear | `python numerical/history_records/shear_crossover.py` | Fixed and growing lag readouts, Fourier cutoff comparisons and threshold probability |
| Full three-dimensional ring experiment | `python numerical/history_records/impulse_covariance.py --full` | Two physical checkpoints, three viscosities, finite signs, disabled contact, grid and short-time checks |

The first three commands write JSON beside the corresponding script. The shear command writes `shear.json` in the working directory and accepts `--output`. The full ring run writes to `generated/history_records/3d/`. To compare its 26 raw records against the reference summary, run

    python numerical/history_records/summarize.py --reference reference/history_records/3d/summary.json

The [three-dimensional method note](../../reference/history_records/3d/README.md) gives the individual run parameters, the pressure convention and the signed covariance budget. The finite-window example with a prescribed planar mixer in the paper uses an analytical mixing theorem. The three-dimensional runs use the forced periodic solver and the archived checkpoints.
