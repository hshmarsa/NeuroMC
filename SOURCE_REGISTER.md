# Data sources and references

Code comments refer to this register. Raw files are archived unmodified in `data/raw/` (SHA-256 in
`data/raw/MANIFEST.sha256`; retrieval details in `data/raw/README.md`).

| ID | Source | Use | Local file |
|---|---|---|---|
| S-001 | MATH-H410 project assignment, academic year 2026–2027 | geometry, tasks, simplifications | not included (course document) |
| S-005 | ENDF/B-VIII.0 neutron sublibrary (CSEWG, distributed by NNDC/BNL); D. A. Brown et al., Nucl. Data Sheets 148 (2018) 1–142 | all cross sections: H-1, B-10/11, C-12/13, Fe-54/56/57/58, Cd-106…116, In-115 (MF1, MF2, MF3) | `data/raw/endf-b-viii.0/neutrons/*.endf` |
| S-006 | NIST, Atomic Weights and Isotopic Compositions | natural isotopic abundances and atomic masses (H, B, C, Fe, Cd, In) | `data/raw/nist_isotopic_compositions/` |
| S-007 | NIST, X-Ray Mass Attenuation Coefficients (J. H. Hubbell, S. M. Seltzer), Tables 1 and 2 | densities: Fe 7.874, Cd 8.650, In 7.310, polyethylene 0.930 g/cm³; polyethylene mass fractions | `data/raw/nist_densities/` |
| S-008 | CSEWG, ENDF-6 Formats Manual (ENDF-102), BNL-203218-2018-INRE | ENDF-6 format; MLBW, Reich–Moore and R-matrix limited formulas | — |
| S-009 | 2200 m/s values and resonance integrals quoted by the evaluators in MF1/MT451 of the S-005 files | check of the resonance reconstruction (test `test_thermal_values_against_evaluator_quotes`) | lines of the S-005 files |
| S-010 | F. B. Brown, Random number generation with arbitrary strides, Trans. Am. Nucl. Soc. 71 (1994) 202; LCG constants of MCNP/OpenMC | random-number generator and skip-ahead | — |
| S-011 | Sampling algorithms documented in the MCNP manual and the OpenMC documentation (Watt spectrum; free-gas target velocity) | `transport.sample_watt`, `transport.sample_target_velocity` | — |

The density of borated polyethylene (1.00 g/cm³) is a modelling assumption. Its influence was investigated through a ±5% density sensitivity study.
