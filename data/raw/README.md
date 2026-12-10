# data/raw — archived original data (do not modify)

All files below were downloaded on 2026-11-26 and are stored unmodified.
SHA-256 checksums of every file: `MANIFEST.sha256` (generated from the files themselves).

| Directory | Origin | Retrieval |
|---|---|---|
| `endf-b-viii.0/neutrons/` | ENDF/B-VIII.0 neutron sublibrary (CSEWG/NNDC). 18 evaluations extracted unchanged from `ENDF-B-VIII.0_neutrons.zip`. | https://www.nndc.bnl.gov/endf-b8.0/zips/ENDF-B-VIII.0_neutrons.zip — zip size 310 158 456 bytes, SHA-256 `A1CCED11710EB36690C5AD7B64D414465C5849F5428904049C864E9BECA28894`. The zip itself is not kept in the project because of its size (296 MB); it can be downloaded again and checked against this hash. |
| `nist_isotopic_compositions/` | NIST "Atomic Weights and Isotopic Compositions" (Coursey et al.), HTML pages saved as returned by the server. | `https://physics.nist.gov/cgi-bin/Compositions/stand_alone.pl?ele=<El>&ascii=ascii2&isotype=some` for El = H, B, C, Fe, Cd, In |
| `nist_densities/` | NIST "X-Ray Mass Attenuation Coefficients" (Hubbell & Seltzer), Table 1 (elements) and Table 2 (materials), used only for densities. | `https://physics.nist.gov/PhysRefData/XrayMassCoef/tab1.html`, `.../tab2.html` |

Not obtained:
* IAEA NDS (`www-nds.iaea.org/public/download-endf/...`): HTTP 403 for automated requests.
* PNNL-15870 Rev. 1 (material compendium): the request was rejected by the server, so the density of
  5 % borated polyethylene remains unsourced (see DECISION_LOG D-009).
