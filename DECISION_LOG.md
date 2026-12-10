# Modelling Assumptions and Numerical Methods

This document summarises the physical assumptions and numerical choices adopted in NeuroMC, together with their rationale and main limitations. The identifiers are retained for cross-reference with the source code.


| ID | Topic | Choice | Reason / main limitation |
|---|---|---|---|
| D-001 | Target in 2D | Solid In-115 cylinder of 1 mm diameter (r = 0.05 cm), axis z, at (0, 0) | Only dimension given ("1 mm thick cylinder"). Interpretation: the absolute capture scales with the size (×0.31–0.37 at r/2, ×2.8–2.9 at 2r). |
| D-002 | Nuclear data | ENDF/B-VIII.0; own reconstruction (MLBW, Reich–Moore, R-matrix limited); unresolved range infinitely dilute; exact free-gas Doppler broadening at 293.6 K; grids at 0.1 % | Thermal capture and resonance integrals within 0.6 % of the evaluators' values. Angular and energy distributions (MF4–6) not used; the 0.1 % tolerance controls the data representation, not the physical accuracy. |
| D-003 | Kinematics | Emission isotropic in the centre-of-mass frame with exact two-body kinematics (reading of "neutrons scatter isotropically"); evaporation spectrum for continuum reactions | Real anisotropy neglected. A lab-isotropic variant (inconsistent, sensitivity only) changes the target capture by −35 to +32 %. |
| D-004 | Iron activation | Production of ⁵⁵Fe, ⁵⁹Fe, ⁵⁴Mn, ⁵⁶Mn, ⁵¹Cr per source neutron in ten 1 cm slices (six channels) | Activity by post-processing, A = S·P·(1 − e^(−λ t_irr))·e^(−λ t_d); the two ⁵⁵Fe channels are summed. |
| D-005 | Variance reduction | Implicit capture + roulette; geometric splitting on planes x = 40…54 cm (importance r^k); source biasing in (E, φ). Splitting 1.5/cm + implicit capture for the precise detector values | Gains are observed values (×27–65 for D), known within a factor ~1.5–2 and dependent on the observable (they lower the target FOM). |
| D-006 | NeuroMC | Exploratory; used only after the official tasks; judged on independent test histories, training cost included | No FOM gain: not used for the results. It minimises the second moment at fixed N, not the FOM; causes of failure not isolated. |
| D-007 | Meaning of "2D" | 3D transport in a z-invariant geometry; the point source is a line source | Results per unit length; no absolute 3D rates. |
| D-008 | Thermal neutrons | Free-gas target motion below 400 kT for all nuclides; no S(α,β) for hydrogen bound in polyethylene | The error from the missing S(α,β) is not quantified. |
| D-009 | Materials | NIST compositions and densities; borated polyethylene = polyethylene + 5 wt% natural boron, density 1.00 g/cm³ | The BPE density is assumed (no open source found); ±5 % studied. |
| D-010 | Geometry | Dimensions read from the statement figure ("not to scale"); Cd also on the hatch face; D = vacuum cylinder r = 1 cm at (60, 0) | Dimensioned drawing in the report (Fig. 1); without the hatch Cd the target and detector values change insignificantly. |
| D-011 | Source | Point (line) source, isotropic; exact Watt sampling (a = 0.7 MeV, b = 26.01 MeV⁻¹), restricted to 10⁻⁵ eV–20 MeV | The given spectrum integrates to 0.99872 s⁻¹ (not 1); results are per source neutron. The statement also mentions emission "from its entire volume". |
| D-012 | Detector count | Expected-value score w·ε(E) at each entry into D; Bernoulli count as a check | With splitting, several copies of one history can enter D; each scores with its own weight. |
| D-013 | Target estimator | Track length (main); collision and analog as checks | The analog estimator is undefined under implicit capture; the reported target values are analog runs. |
| D-014 | Random numbers | 63-bit LCG with skip-ahead; one sub-stream of 2^24 numbers per history; disjoint blocks of 10^10 histories per run | No overlap among the 78 archived runs; reproducibility does not prove independence. |
| D-015 | Evaluated-file inconsistencies | B-10 MT113 ignored (superseded by MT700); B-10 total taken as the sum of the partials; Cd-111 thermal capture 6.87 b (23.9 b quoted) | Negligible effect (Cd-111 ≈ 0.1 % of the Cd thermal absorption). |

## Other references in code comments

`PROJECT_STATUS.md` and `reports/FINAL_CHANGELOG.md`, mentioned in a few comments, belong to the development
repository and are not included here. The final code changes they describe are: exact chord length for the diagnostic
spectrum near the target; a failed source sampling is flagged instead of returning a fallback energy; a per-history count
of random numbers; a feasibility check of the biased source classes. These changes leave the archived results unchanged
(archived runs re-executed with the final code agree within 4 × 10⁻¹²).
