# Experiment artifact layout — 2026-08-04

## Canonical roots

Retained experiment artifacts no longer live physically at the top level of
`/root/autodl-tmp/dmgr-data`. The canonical layout is:

```text
/root/autodl-tmp/
├── datasets/
├── checkpoints/
│   ├── upstream/{gcdm,lefusion}
│   └── trained/{ascr-diffusion,spade,ddpm-inpainting}
└── experiments/
    ├── ascr/
    ├── baselines/{lefusion,gcdm}/cbis-v1
    ├── comparisons/
    ├── reports/
    └── shared/{downstream,samples,synthetic}
```

## Migration map

| Former physical root | Canonical physical root |
| --- | --- |
| `dmgr-data/external-checkpoints` | `checkpoints/upstream` |
| `dmgr-data/training` | `checkpoints/trained/ascr-diffusion` |
| `dmgr-data/generative/spade_cbis_train_v1` | `checkpoints/trained/spade/cbis-v1` |
| `dmgr-data/generative/ddpm_inpainting_cbis_train_v1` | `checkpoints/trained/ddpm-inpainting/cbis-v1` |
| `dmgr-data/ascr-*` retained roots | `experiments/ascr/ascr-*` |
| `dmgr-data/locked-candidate-full-mammogram-v1` | `experiments/ascr/locked-candidate-full-mammogram-v1` |
| `dmgr-data/sota-cbis-v1/lefusion` | `experiments/baselines/lefusion/cbis-v1` |
| `dmgr-data/sota-cbis-v1/gcdm` | `experiments/baselines/gcdm/cbis-v1` |
| `dmgr-data/sota-fixed-two-stage-v1` | `experiments/comparisons/sota-fixed-two-stage-v1` |
| `dmgr-data/table2-external-regeneration-v1` | `experiments/comparisons/table2-external-regeneration-v1` |
| `dmgr-data/reports` | `experiments/reports` |
| `dmgr-data/downstream` | `experiments/shared/downstream` |
| `dmgr-data/samples` | `experiments/shared/samples` |
| `dmgr-data/synthetic` | `experiments/shared/synthetic` |

The `sota-cbis-v1/locked_pair_mapping.csv` file is canonical at
`/root/autodl-tmp/experiments/comparisons/sota-cbis-v1-locked_pair_mapping.csv`.

## Compatibility policy

Every former retained path still resolves through a symbolic link. The
`generative` and `sota-cbis-v1` compatibility directories contain links for
their method-specific children. Dataset links under `dmgr-data` are unchanged.

Frozen configs and `final_provenance_v1`/`final_provenance_v2` retain their
recorded path strings. Current indexes use canonical paths. Compatibility
links must remain until a provenance v3 migration is explicitly created and
verified.

## Verification

- The upstream checkpoints retained their device, inode, and byte size across
  the same-filesystem move.
- All retained legacy paths in the artifact manifest resolve after migration.
- No experiment artifact was deleted by this migration.
- The Git layout refactor is isolated in commit `73a6a97`.
