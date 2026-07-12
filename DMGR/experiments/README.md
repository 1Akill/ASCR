# Experiment Registry

`registry.csv` is the canonical index of experiment validity and artifacts.

Status values:

- `canonical`: suitable for the main comparison, subject to documented limitations.
- `supporting`: valid mechanism or robustness evidence, not a primary headline result.
- `exploratory`: informative but underpowered or not fully comparable.
- `negative`: a valid experiment whose proposed intervention failed.
- `invalid`: must not be used as evidence.

Add a row when a new experiment changes a scientific conclusion. Do not add
every smoke test or temporary output directory.
