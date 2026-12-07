# The Hidden Geometry of Fluid Exchange

**Sergej Trenkenschu** · Working manuscript v0.3.1, 7 December 2026

A regional lift tested in three-dimensional flows and circular pipes

A region-first lift separates measured volume and history averages from the comparisons carried by overlaps. Signed loop matching constrains coherent exchange. Matched three-dimensional flow simulations and public circular-pipe data test how that constraint relates to force, work and kinetic-energy transfer.

The manuscript follows pairs of tracer histories ending at one observed position and tests which distinctions survive when the energy supply is matched. In two three-dimensional restarts, equalizing both fluid work inputs reverses the ordering of contact-impulse variance between seam signs. The measured cutoff-eight flux differences are below 0.005% over the tested window. At identical applied-force histories the odd carrier requires more reservoir work without changing the fluid response. A lower bound using the fixed carrier projection accounts for about 95% of that extra work across eight archived replays, compared with 79% for the spectral-gap bound. Establishing persistent contact-induced dissipation in fully three-dimensional flow remains open.

[Paper page](https://seryoga1991.github.io/hidden-geometry-fluid-exchange/) · [PDF](docs/paper.pdf) · [Zenodo v0.3.0](https://doi.org/10.5281/zenodo.24873185) · [All archived versions](https://doi.org/10.5281/zenodo.24800765) · [LaTeX source](paper.tex) · [Numerical code](numerical/) · [Reference outputs](reference/)

## Reproduce the results

From the repository root, open the numerical directory and install the listed Python dependencies.

    cd numerical
    python -m pip install -r requirements.txt
    python reproduce_fluid_paper.py quick

The other groups are audit2d, periodic, pipe, feedback, and onset. The feedback group can use the two included checkpoints. The pipe group downloads three public archives from their original providers and checks their SHA-256 fingerprints. Appendix A explains the solver, initialization, diagnostic grids and averaging windows.

The reference directory contains machine-readable outputs for comparison. Chaotic trajectories can decorrelate after small numerical differences. Use the energy budgets, finite-window statistics and refinement checks for comparison.

The paired-history experiments use the same periodic checkpoints. Their [reproduction instructions](numerical/history_records/README.md) and [reference results](reference/history_records/) cover the shock, the exactly decaying ABC flow, the stationary shear and the signed contact in the coupled three-dimensional solver.

The matched-work controls have their own [reproduction instructions](numerical/work_match/README.md) and [numerical results](reference/work_match/).

Section 2 distinguishes closed origins with inseparable neighborhoods from ordered evidence records with upper opens. Section 10 gives a two-force example in which the same instantaneous power produces different forward flux. Its applied rotations are specified transport data.

## Cite and reuse

Suggested references are in [CITATION.cff](CITATION.cff). The manuscript and its LaTeX source are [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The original numerical code is [MIT](LICENSES/MIT.txt). The included Sapienza pipe profiles and downloaded archived fields retain their stated provider attribution and terms. See [the license details](LICENSE.md).
