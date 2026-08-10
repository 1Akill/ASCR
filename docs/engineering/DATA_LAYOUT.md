# Dataset layout

The physical dataset root is `/root/autodl-tmp/datasets/`. CBIS-DDSM,
INbreast, and VinDr-Mammo now live there as parallel directories. Legacy paths
used by frozen experiments are preserved as compatibility symlinks pointing to
these canonical roots.

```text
/root/autodl-tmp/datasets/
├── dataset_registry.csv
├── env.example
├── cbis-ddsm/{raw,metadata,processed,locks}
├── inbreast/{raw,metadata,processed,locks}
└── vindr-mammo/{raw,metadata,processed,locks}
```

## Boundaries

- `raw`: immutable source images and official source tables.
- `metadata`: canonical manifests and cohort definitions.
- `processed`: deterministic patches and masks derived from a dataset.
- `locks`: hashes, frozen-cohort records, and leakage audits.
- `/root/autodl-tmp/checkpoints`: upstream and locally trained model weights.
- `/root/autodl-tmp/experiments`: ASCR, baseline, comparison, report, and
  shared experiment artifacts.
- `/root/autodl-tmp/dmgr-data`: compatibility facade for frozen paths; it is
  no longer the canonical physical root for retained experiment artifacts.

The migration does not rewrite historical provenance. Historical manifests
retain their recorded absolute strings and resolve through compatibility
links. New manifests and code must use `/root/autodl-tmp/datasets/...` paths.
Compatibility links may be removed only after a versioned manifest rewrite and
fresh file-count, patient-split, and SHA256 audit.

The experiment-artifact mapping is recorded in
`/root/code/docs/engineering/EXPERIMENT_ARTIFACT_LAYOUT_2026-08-04.md`.

`/root/autodl-tmp/datasets/catalog.csv` is the normalized, derived view across
the three datasets. Rebuild it with:

```bash
python scripts/build_dataset_catalog.py \
  --registry /root/autodl-tmp/datasets/dataset_registry.csv \
  --output /root/autodl-tmp/datasets/catalog.csv
```

The catalog does not replace the source manifests and must not be used to
change a frozen cohort.

Recommended variables are listed in
`/root/autodl-tmp/datasets/env.example`. Scripts should prefer these variables
for new work, while frozen configurations may continue using their recorded
absolute paths.
