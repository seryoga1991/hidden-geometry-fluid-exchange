# The Hidden Geometry of Fluid Exchange

**Sergej Trenkenschu** · Working manuscript v0.1.1, 4 December 2026

A regional lift tested in three-dimensional flows and circular pipes

A region-first lift separates measured volume and history averages from the comparisons carried by overlaps. Signed loop matching constrains coherent exchange. Matched three-dimensional flow simulations and public circular-pipe data test how that constraint relates to force, work and kinetic-energy transfer.

[Paper page](https://seryoga1991.github.io/hidden-geometry-fluid-exchange/) · [PDF](docs/paper.pdf) · [Zenodo archive, all versions](https://doi.org/10.5281/zenodo.24800765) · [LaTeX source](paper.tex) · [Numerical code](numerical/) · [Reference outputs](reference/)

## Reproduce the results

From the repository root, open the numerical directory and install the listed Python dependencies.

    cd numerical
    python -m pip install -r requirements.txt
    python reproduce_fluid_paper.py quick

The other groups are audit2d, periodic, pipe, feedback, and onset. The feedback group can use the two included checkpoints. The pipe group downloads three public archives from their original providers and checks their SHA-256 fingerprints. Appendix A explains the solver, initialization, diagnostic grids and averaging windows.

The reference directory contains machine-readable outputs for comparison. Chaotic trajectories can decorrelate after small numerical differences. Use the energy budgets, finite-window statistics and refinement checks for comparison.

## Cite and reuse

Suggested references are in [CITATION.cff](CITATION.cff). The manuscript and its LaTeX source are [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The original numerical code is [MIT](LICENSES/MIT.txt). The included Sapienza pipe profiles and downloaded archived fields retain their stated provider attribution and terms. See [the license details](LICENSE.md).
