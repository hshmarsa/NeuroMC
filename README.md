# NeuroMC — Monte Carlo neutron transport in an Am-Be irradiation cavity

**Hisham Akbari-Arsalan** — MA1 Engineering Physics, École polytechnique de Bruxelles, Université libre de Bruxelles  
MATH-H410 Monte Carlo Methods (Prof. M. Zanetti), project, December 2026  
Assigned data: source2 (Am-Be), polyethylene sphere set1, target1 (In-115)

![Simulated geometry](figures/F02_geometry.png)

## Scientific objectives

- Radiative capture in an In-115 target, bare and inside four hollow polyethylene moderators (outer Ø 5, 10, 19, 31 cm).
- Counts of an external detector D, without moderator and with the Ø 31 cm moderator.
- Activation profile of the iron hatch versus depth.
- Efficiency of the estimators and of variance-reduction techniques.
- Exploratory extension: learned importance sampling of the source variables (NeuroMC).

## Numerical methods

- Continuous-energy neutron transport in a z-invariant (2D) geometry with 3D directions.
- ENDF/B-VIII.0 data: resonance reconstruction and free-gas Doppler broadening at 293.6 K.
- History-based kernel compiled with Numba; 63-bit linear congruential generator with one sub-stream per history.
- Track-length, collision and analog estimators; expected-value detector score; per-history statistics (mean,
  standard error, variance of the variance, figure of merit).
- Implicit capture, Russian roulette, geometric splitting and source biasing.
- NeuroMC: kernel (Nadaraya–Watson) regression of the second moment and a defensive-mixture source proposal.

## Repository structure

| Path | Content |
|---|---|
| `src/neuromc/` | Transport engine: nuclear data processing, geometry, kernel, statistics, variance reduction, NeuroMC |
| `scripts/` | Data processing, simulation runs, checks, report figures and tables |
| `tests/` | Automated tests (pytest) |
| `data/raw/` | ENDF/B-VIII.0 evaluations and NIST pages used by the model, with SHA-256 manifest |
| `results/` | Archived results (JSON) of all runs used in the report |
| `figures/` | Figures of the report |
| `DECISION_LOG.md` | Modelling assumptions and numerical choices (identifiers D-001 … D-015 used in code comments) |
| `SOURCE_REGISTER.md` | Data sources and references |
| `AI_CONTRIBUTIONS.md` | Use of AI tools |

## Installation

Python 3 with NumPy, SciPy, Numba, Matplotlib and pytest; tested with Python 3.13 on macOS (arm64).

```bash
python3 -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -r requirements-lock.txt   # exact versions (or requirements.txt)
python scripts/process_nuclear_data.py # data/raw -> data/processed (about 20 s)
```

## Small demonstration

```bash
python scripts/run_task1_analog.py --n 20000 --configs none --tag demo
```

Runs 2 × 10⁴ histories without moderator in a few seconds (plus the first Numba compilation) and writes
`results/task1/demo_none.json` (ignored by Git). With so few histories the statistical uncertainties are large.

## Tests

```bash
python -m pytest tests                 # 60 tests
```

## Reproducing the report figures and tables

From the archived results, without new simulations:

```bash
python scripts/make_figures.py         # figures/*.png
python scripts/make_report_tables.py   # results/report_tables/*.tex: tables and numbers of the report
```

## Official tasks (full campaign)

These scripts overwrite the archived results in `results/`; `git checkout -- results` restores them.

```bash
python scripts/run_task1_analog.py --n 1000000 --tag pilot                               # Task 1, pilot
python scripts/run_task1_analog.py --n-none 100000000 --n-sphere 30000000 --tag prod      # Task 1a-c
python scripts/run_task1_analog.py --n 10000000 --no-sample --tag nosample               # spectra at T
python scripts/run_convergence.py
python scripts/run_vr_study.py                                                           # Task 2
python scripts/check_vr_unbiased.py
python scripts/run_best_estimates.py                                                     # precise D counts
python scripts/run_sensitivity.py --n 10000000
python scripts/run_neuromc.py                                                            # NeuroMC
python scripts/check_neuromc_T.py
python scripts/audit_estimator_check.py && python scripts/audit_instrumented_reruns.py && python scripts/check_stream_overlaps.py
```

Computational requirements: the archived campaign (about 1.1 × 10⁹ histories) took well under one hour of
wall-clock time on the campaign workstation; for example, 10⁸ analog histories without moderator took 116 s
(about 9 × 10⁵ histories/s with the parallel kernel). Run times, and therefore figures of merit, depend on the
machine. All runs use the master seed 20261210 and disjoint random-number blocks, so a re-run reproduces the archived
values up to floating-point differences between machines.

## Data provenance and limitations

- ENDF/B-VIII.0 neutron sublibrary (CSEWG, distributed by NNDC/BNL, <https://www.nndc.bnl.gov/endf-b8.0/>): the 18
  evaluations used are stored unmodified in `data/raw/endf-b-viii.0/neutrons/`; retrieval details in
  `data/raw/README.md`, checksums in `data/raw/MANIFEST.sha256`.
- NIST isotopic compositions and densities: the pages used are stored unmodified in `data/raw/nist_*`.
- The density of borated polyethylene (1.00 g/cm³) is an assumption.
- Model limitations: z-invariant geometry (results per unit length); scattering isotropic in the centre-of-mass frame;
  free-gas thermal motion without S(α,β) for bound hydrogen; target read as a 1 mm diameter cylinder; no comparison
  with another code or with measurements. Reported uncertainties quantify the Monte Carlo statistical precision, not
  the physical accuracy of the model.

The contributions of AI tools to the numerical implementation and scientific review are documented in
`AI_CONTRIBUTIONS.md`.
