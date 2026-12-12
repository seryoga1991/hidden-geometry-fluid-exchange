# Reproducing the loop response and velocity-history experiments

These are the experiments in Sections 11–14 of [the manuscript](../../docs/paper.pdf). All commands below assume a fresh checkout, the repository root as the working directory and ordinary Python with assertions enabled. The [archived tables](../../reference/regional/) are separate from newly computed files. The audit and plots read archived data. The fluid integrations read initial fields and write their own records.

## Check the results without running a fluid simulation

The tested interpreter was Python 3.12.14. A virtual environment is recommended. The three pinned dependencies cover the offline checks, the CPU solver and the analysis of external data.

    python -m pip install -r numerical/regional/requirements.txt
    python numerical/regional/verify.py
    python numerical/regional/figures.py
    python numerical/regional/signals/contrast.py
    python numerical/regional/signals/escape.py

The verifier checks SHA-256 digests, exact integer coefficients through internal side length 18, the relaxation and heat identities, every saved joint and high-mode budget, the main paired differences, the pressure omission, observation bias and the experimental peak locations. It regenerates the three LaTeX plot definitions in memory and checks their inclusion in the paper. These tests use no GPU, C++ compiler, external data or network. The figure script prints the definitions. To build the full paper with the embedded PGFPlots figures, run the following command in an environment with Tectonic and its TeX bundle.

    tectonic paper.tex

The quick tests in the parent directory cover the earlier sections. They do not execute the experiments here. The design notes in [cores](cores/MATCHED_PROTOCOL.md) and [signals](signals/PROBE_PROTOCOL.md) record the order of the comparisons. The two-contact design followed inspection of an initial single-contact case.

## Generate the ten common starting states

    python numerical/regional/flow/solver.py --cpu
    python numerical/regional/flow/inputs.py --cpu
    python numerical/regional/verify.py --starts

Omit the CPU switch on the first two commands for CUDA. The accelerated path was tested with an NVIDIA RTX 3060, 12 GB, CUDA 11.8 and cupy-cuda11x 13.6.0. Install the CuPy build matching your runtime if using it. In the tested environment the extra command was

    python -m pip install cupy-cuda11x==13.6.0

The two included checkpoints are perturbations. The loader restores the shear. The other eight inputs use the specified seeded Fourier fields. Preparation uses 1,600 steps of length 0.01 on an 80 cubed grid. Output lives under tmp/evolution_states in this checkout. To generate only the first start for a short replay, append 27 to the inputs command and skip the ten-start verification. The start audit displays complex-array fingerprints and tests the absolute energy and dissipation discrepancies against 0.000001. FFT implementations may give different last bits. The archive identifies the exact runs used for the tables.

## Run the reciprocal material and fluid coupling

Use a C++17 compiler available as c++ on Linux or the x64 MSVC developer prompt on Windows. The particle script builds a local shared library from [cloud.cpp](cores/cloud.cpp) for cubic sampling and adjoint spreading and checks its momentum and energy balances. Set OPENBLAS_NUM_THREADS and OMP_NUM_THREADS to 1 before launching Python for the reference threading arrangement. For example, in PowerShell use

    $env:OPENBLAS_NUM_THREADS = "1"
    $env:OMP_NUM_THREADS = "1"

For a replay of the two rest cases on seed 27 and for the exact shear test, run

    python numerical/regional/cores/particle.py
    python numerical/regional/replay.py loop
    python numerical/regional/cores/loop_flow.py checks

For the primary comparison, after preparing all ten fields, run

    python numerical/regional/cores/matched_loop.py power
    python numerical/regional/cores/loop_report.py --require primary

For all the supplementary controls, including fixed force, single contact, coarser and finer grids, rigid reservoirs and side exchange, run

    python numerical/regional/cores/loop_flow.py checks base power resolution controls rigid
    python numerical/regional/cores/matched_loop.py power small mesh force split
    python numerical/regional/cores/loop_report.py --require full

The full batch involves hundreds of finite three-dimensional runs and may take hours. The drivers skip a completed case when its saved configuration matches. Use a fresh checkout to repeat an integration from scratch, especially after changing code. The scripts write one CSV time series and one JSON configuration per case in numerical/regional/cores/loop_data. The archive joins them in [traces.csv](../../reference/regional/cores/traces.csv) and [runs.json](../../reference/regional/cores/runs.json) under a common tag. Wall times are omitted.

The tag has a group, a start name, an initialization flag (0 for rest, 1 for co-motion) and an incidence (1 for even, 2 for odd). The primary group is equal. The equalforce control instead holds the force fixed. The power and flow groups use a single contact. The ref groups are short pilot cases. The split groups vary the contact strengths at the main horizon. The table [paired.csv](../../reference/regional/cores/paired.csv) gives each pair before averaging. For signed integrated nonlinear transfer I above radius 6, relative means (even I minus odd I) divided by odd I. Take the unweighted mean of those ratios within each initialization. The paired controls also give changes in percentage points. The report checks both total and high-mode energy balances before forming the ratios.

## Tracers, pressure and finite observation intervals

These integration commands use CuPy, CUDA kernels and the prepared velocity fields. The corresponding offline audit works on a CPU. To compare one tracer run and its pressure audit to the archive, use

    python numerical/regional/replay.py path
    python numerical/regional/signals/pressure_bands.py check one
    python numerical/regional/signals/pressure_summary.py

For the complete set of computational records, use the order below. Report scripts aggregate all available runs in numerical/regional/signals/data. Use a separate checkout if testing another configuration.

    python numerical/regional/signals/tracer.py verify test window fine ref visc long path
    python numerical/regional/signals/pressure_audit.py early window fine visc long
    python numerical/regional/signals/report.py
    python numerical/regional/signals/audit_report.py
    python numerical/regional/signals/pressure_bands.py check windows window_ref visc visc_ref
    python numerical/regional/signals/pressure_summary.py

The w series uses the time-16 fields. The nu series and the pressure-band viscosity series use the two original restarts directly. The path command in the tracer driver increases the path count. For the main measurements the three diffusivities share the same initial positions and noise. The independent computation of the observation bias uses the Eulerian pressure, forcing, viscous cross term and discarded solenoidal modes. See [audit_sampling.csv](../../reference/regional/signals/audit_sampling.csv). The [pressure decomposition](../../reference/regional/signals/band_summary.csv) concerns the vertical component alone. The field omission_D is the fractional increase on leaving out pressure contributions above radius 8 from the record. The trajectory generator keeps the full pressure.

## Water-tank comparison

The two original measurement tables are hosted by [Shnapp and colleagues on Zenodo](https://doi.org/10.5281/zenodo.6802680). Check the data terms there. The first step needs network access and retrieves both tables, verifying their published checksums. If the file endpoint is unavailable, the fetch script also accepts api1 api2. The derived reference summaries do not redistribute the input trajectories.

    python numerical/regional/signals/fetch_lab.py
    python numerical/regional/signals/tracks.py
    python numerical/regional/signals/lab.py
    python numerical/regional/signals/processing.py

See the [track selection rules](signals/PROTOCOL.md) and [subsequent processing control](signals/PROCESSING.md). The common four-frame maximum describes the recorded velocities. The processing check tests its sensitivity to a possible position and velocity reconstruction. These records are not a calibration of molecular viscosity.

## Rebuild the plots from a fresh run

The default plot command uses the published reference directory. To use newly computed data, give the script a directory with two subdirectories named cores and signals. Copy paired.csv and paired_curves.csv from loop_data into cores. Copy cohort_curves.csv, audit_sampling.csv, lab1_curves.csv, lab2_curves.csv, sensitivity1.csv and sensitivity2.csv from the signal data directory into signals. Then pass the parent directory as the sole argument to figures.py. The included paper source already contains the reference curves and can be compiled without the original measurement tables.

The original code is provided under the [MIT license](../../LICENSES/MIT.txt). The manuscript is a working preprint. The reported comparisons have finite time, viscosity, resolution and sample size.
