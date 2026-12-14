# The Hidden Geometry of Fluid Exchange

**Sergej Trenkenschu** · Working manuscript v0.4.1, 14 December 2026

A regional lift tested in three-dimensional flows and circular pipes

A material element can have the same accessible mass, drag and applied power in two experiments while its internal connections differ. We prove that reversing sides around one circuit changes the relaxation curve at every positive time when the two contacts have unequal strengths. Equal contacts give an exact null. Ten paired three-dimensional starts show a mean increase in integrated nonlinear transfer above wavenumber six of 1.20% from rest and 0.355% from co-motion for the untwisted layout over two time units. Despite greater fluid viscous loss, the untwisted layout dissipates less energy in the fluid and material combined in all 20 pairs: the mean paired reduction is 0.509% from rest and 0.996% from co-motion.

The same comparison can be used as a passive measurement. A response equation relates an integral over relaxation speeds to viscous loss on specified stochastic trajectories. The independently calculated pressure and forcing correction predicts a 3.53% sampling excess against 3.60% observed. The measured spatial loss fell in both short viscosity sweeps. Persistent anomalous dissipation and the physical necessity of a non-Hausdorff representation remain open.

[Paper page](https://seryoga1991.github.io/hidden-geometry-fluid-exchange/) · [PDF](docs/paper.pdf) · [Zenodo v0.3.0](https://doi.org/10.5281/zenodo.24873185) · [All archived versions](https://doi.org/10.5281/zenodo.24800765) · [LaTeX source](paper.tex) · [Numerical code](numerical/) · [Reference outputs](reference/)

## Earlier comparisons

A region-first lift separates measured volume and history averages from the comparisons carried by overlaps. Signed loop matching constrains coherent exchange. Matched three-dimensional flow simulations and public circular-pipe data test how that constraint relates to force, work and kinetic-energy transfer.

The manuscript follows pairs of tracer histories ending at one observed position and tests which distinctions survive when the energy supply is matched. In two three-dimensional restarts, equalizing both fluid work inputs reverses the ordering of contact-impulse variance between seam signs. The measured cutoff-eight flux differences are below 0.005% over the tested window. At identical applied-force histories the odd carrier requires more reservoir work without changing the fluid response. A lower bound using the fixed carrier projection accounts for about 95% of that extra work across eight archived replays, compared with 79% for the spectral-gap bound. Establishing persistent contact-induced dissipation in fully three-dimensional flow remains open.

## Reproduce the results

For Sections 11–14, see the [new reproduction guide](numerical/regional/README.md) and [reference tables](reference/regional/). The following offline check uses the archived histories and regenerates the new figure sources. The guide separates that check from rerunning the integrations and retrieving experimental data.

    python -m pip install -r numerical/regional/requirements.txt
    python numerical/regional/verify.py

For the earlier flow and pipe experiments, start at the repository root and use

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
