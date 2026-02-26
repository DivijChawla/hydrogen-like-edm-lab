# Systematic Literature Screen (Scope-Limited)

Screen date: 2026-02-26  
Objective: test whether the repository claim is likely novel in **method form** (not in broad EDM physics).

## Claim under screening

Within this repository's toy scope:
1. Extract perturbative-breakdown boundary \(g_{\mathrm{break}}\) (or \(C_S\)-analog) from method-gap thresholds.
2. Apply profile-family controls.
3. Show that equal-numeric-\(\sigma\) profile inversions can collapse under RMS-radius matching.

## Search protocol

Data sources targeted:
- APS journals (Phys. Rev. A/C/D/Letters, RMP)
- Physics Reports / review journals
- arXiv (atomic physics + hep-ph EDM keywords)

Primary query blocks:
- `"atomic EDM" AND "Schiff" AND "screening"`
- `"scalar-pseudoscalar" AND "atomic" AND "EDM"`
- `"Dirac" AND "hydrogen-like" AND "CP violation"`
- `"basis convergence" AND "EDM" AND "atomic"`
- `"finite nuclear size" AND "EDM" AND "atomic"`

## Inclusion criteria

1. Atomic/molecular EDM or PT-odd atomic structure analysis.
2. Explicit operator-level treatment (electron EDM / SPS / Schiff moment / tensor etc.).
3. Provides computational or analytic scaling structure relevant to our extracted exponents.
4. Primary-source physics paper/review (not blog/news/secondary summary).

## Exclusion criteria

1. Purely experimental reports with no atomic-structure/operator analysis.
2. Papers with unrelated CPV contexts (e.g., collider-only observables).
3. Works without finite-size/operator-shape discussion when screening profile controls.
4. Non-primary summaries unless used only for context.

## Screening table (initial pass)

| ID | Reference | Included? | Reason |
|---|---|---|---|
| S1 | Schiff (1963), Phys. Rev. 132, 2194, [10.1103/PhysRev.132.2194](https://doi.org/10.1103/PhysRev.132.2194) | Yes | Foundational screening theorem; conceptual anchor |
| S2 | Sandars (1966), Phys. Lett. 22, 290, [10.1016/0031-9163(66)90618-4](https://doi.org/10.1016/0031-9163(66)90618-4) | Yes | Relativistic enhancement context |
| S3 | Ginges & Flambaum (2004), Phys. Rep. 397, 63, [10.1016/j.physrep.2004.03.005](https://doi.org/10.1016/j.physrep.2004.03.005) | Yes | Broad atomic-EDM operator review |
| S4 | Liu et al. (2007), Phys. Rev. C 76, 035503, [10.1103/PhysRevC.76.035503](https://doi.org/10.1103/PhysRevC.76.035503) | Yes | Schiff theorem corrections / finite-size context |
| S5 | Dzuba et al. (2011), Phys. Rev. A 84, 052108, [10.1103/PhysRevA.84.052108](https://doi.org/10.1103/PhysRevA.84.052108) | Yes | PT-odd matrix element relations |
| S6 | Chupp et al. (2019), Rev. Mod. Phys. 91, 015001, [10.1103/RevModPhys.91.015001](https://doi.org/10.1103/RevModPhys.91.015001) | Yes | Field-level context and constraints |
| S7 | Safronova et al. (2018), Rev. Mod. Phys. 90, 025008, [10.1103/RevModPhys.90.025008](https://doi.org/10.1103/RevModPhys.90.025008) | Yes | Precision-atom methods landscape |
| S8 | Hubert & Fleig (2022), Phys. Rev. A 106, 022817, [10.1103/PhysRevA.106.022817](https://doi.org/10.1103/PhysRevA.106.022817) | Yes | Modern relativistic Schiff-moment constants |

## Overlap verdict (current)

- High overlap in broad domain knowledge: **expected**.
- No direct match yet found for this exact toy workflow pattern:
  - threshold-defined perturbative-breakdown surfaces,
  - explicit raw-vs-RMS profile control demonstrating parametrization artifacts.

Therefore current novelty framing should remain:
- **methods novelty within toy scope**, not discovery of new fundamental CPV physics.

## Gaps to close for stronger novelty proof

1. Expand to a database-driven PRISMA-style log (record total hits, screened, excluded with counts).
2. Add post-2022 targeted screen for explicit “breakdown boundary” style methodology.
3. Add one realistic operator result (Dirac SPS in a less-toy setup) and rerun overlap decision.
