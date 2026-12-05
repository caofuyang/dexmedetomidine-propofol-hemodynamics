# Outcome definition and the apparent haemodynamic safety of dexmedetomidine versus propofol

Analysis code and aggregate results for a two-database cohort study in eICU-CRD 2.0 and MIMIC-IV 3.1.

The study holds the cohort, covariates, propensity model, overlap weights and resampling scheme fixed, and varies only the rule that turns charted pressures into a binary outcome. It reports how far the estimated difference between the two sedatives moves across eight defensible rules, and whether any rule discriminates death well enough to serve as a safety anchor.

## Data sources

- eICU-CRD 2.0: https://doi.org/10.13026/C2WM1R (credentialed access via PhysioNet)
- MIMIC-IV 3.1: https://doi.org/10.13026/kpb9-mt58 (credentialed access via PhysioNet)

Neither database can be redistributed. Users must obtain their own access.

## What is here

- `run_pipeline.py` — entry point for the full analysis.
- `work/` — analysis modules: cohort construction, hourly harmonisation, definition grid, cross-database comparison, prognostic validity, and sensitivity analyses.
- `reference_outputs/` — aggregate result files. The files cited in the manuscript are:
  - `table7_harmonized_hourly_effects.csv` — pre-specified outcome.
  - `table17_harmonized_baseline.csv` — baseline characteristics (Table 1).
  - `table22_definition_grid.csv` — risk differences across the eight rules (Table 2).
  - `table27_cross_database_grid.csv` — between-database differences (Figure 1).
  - `table30_criterion_validity.csv` — AUCs for mortality and new vasopressor use (Tables 3 and 4).
- `figures/` — figure source.

## Running the code

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
set SEDATION_DB_ROOT=<directory containing eICU-CRD and MIMIC-IV>
python run_pipeline.py
```

Expected layout:

```
<SEDATION_DB_ROOT>/eICU-CRD/data/eicu-collaborative-research-database-2.0
<SEDATION_DB_ROOT>/MIMIC-IV/data/mimic-iv-3.1
```

The pipeline rebuilds the hourly bin tables, applies the definition grid, and checks that the pre-specified rule reproduces the frozen result before writing new outputs. Python 3.12, NumPy 2.3.5, pandas 2.2.3.

## Version

This release is v2.2.0 (5 December 2026). The manuscript cites this tag. Version 2.1.2 contains the same analysis but an earlier author list.

## Authors

Jiannan Li, Ruxiao Zeng, Yanhong Chen, Fuyang Cao, Xiaomei Liu, Juan Li.

## Citation

Please cite the article and this repository. A `CITATION.cff` file is provided.

## License

MIT.
