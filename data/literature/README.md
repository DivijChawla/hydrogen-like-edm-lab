# Literature EDM Tables Used in PRL-Track Fit

This directory contains a machine-readable extraction of public tables from:

- M. Gaul, J. Berger et al., *JHEP* **08** (2024) 100  
  DOI: `10.1007/JHEP08(2024)100`

## Files

- `gaul_berger_2024_former_experiments.csv`
  - EDM observable rows for former experiments.
  - `sigma_d` comes from Table 1.
  - `k_de_lit` and `k_cs_lit` come from Table 3 (`alpha1` and `alpha3`), using Eq. (2.22) parameter ordering.
- `gaul_berger_2024_covariance.csv`
  - Diagonal covariance entries (`sigma_d^2`) from Table 1.
  - Off-diagonal terms are not provided by the source table and are set to zero here.
- `prior_bounds.csv`
  - Prior literature bounds used for automated comparator.
  - Current entries are from Table 4 in the same paper.
  - `fit_mode` specifies the nuisance closure of the quoted bound (currently `joint` only).
  - Also includes direct `d_e` priors for `de-only` mode:
    - Roussy et al., *Science* 381 (2023), DOI `10.1126/science.adg4084`
    - ACME II (Andreev et al., *Nature* 562 (2018)), DOI `10.1038/s41586-018-0599-8`

## Important scope note

This repo currently performs a 2-parameter fit (`C_S`, `d_e`).  
Published global fits may marginalize a larger parameter set; bound comparisons are therefore indicative unless nuisance-parameter closures are matched.
