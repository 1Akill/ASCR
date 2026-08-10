# Workspace layout — 2026-08-04

## Canonical data roots

The three datasets now live physically and in parallel under
`/root/autodl-tmp/datasets`:

| Dataset | Canonical physical root | Compatibility paths |
| --- | --- | --- |
| CBIS-DDSM | `/root/autodl-tmp/datasets/cbis-ddsm` | `/root/autodl-tmp/archive/{jpeg,csv}`, `/root/autodl-tmp/dmgr-cbis/{manifests,reports}`, and four former `dmgr-data` processed roots |
| INbreast | `/root/autodl-tmp/datasets/inbreast` | `/root/autodl-tmp/dmgr-data/external/inbreast` |
| VinDr-Mammo | `/root/autodl-tmp/datasets/vindr-mammo` | `/root/autodl-tmp/dmgr-data/external/vindr-mammo-v1` |

Historical manifests are not rewritten. Their old absolute paths resolve to
the canonical data through compatibility symlinks. New work must use the
canonical dataset roots.

## Canonical source roots

Model source is parallel under `/root/code`:

| Component | Canonical source root | Compatibility path |
| --- | --- | --- |
| ASCR and shared core | `/root/code/ascr` | None |
| LeFusion | `/root/code/lefusion` | None |
| GCDM | `/root/code/gcdm` | None |
| FRD score tool | `/root/code/tools/frd-score` | None |

The former `/root/code/DMGR` and `/root/code/ascr/external/*` compatibility
links were removed on 2026-08-04 at
the project owner's request. New and current source references must use
`/root/code/ascr`. Historical provenance retains its recorded path strings,
but those strings no longer resolve without manually recreating the link.

## Boundaries

- Dataset material belongs only under `/root/autodl-tmp/datasets`.
- Upstream and trained weights belong under `/root/autodl-tmp/checkpoints`.
- Retained experiment artifacts belong under `/root/autodl-tmp/experiments`,
  grouped as `ascr`, `baselines`, `comparisons`, `reports`, and `shared`.
- `/root/autodl-tmp/dmgr-data` is now a compatibility facade for frozen paths.
- `/root/code/docs` remains the single formal documentation tree.
- Dataset and experiment-artifact compatibility links remain governed by their
  own provenance migration rules. The source-level `DMGR` link is no longer
  present.

The artifact migration and every compatibility mapping are documented in
`/root/code/docs/engineering/EXPERIMENT_ARTIFACT_LAYOUT_2026-08-04.md`.

## Migration verification

- CBIS-DDSM: 10,237 raw files, 1,872 canonical manifest rows, 6,763
  lesion-level files and 11,008 `patches-v1` files.
- INbreast: 6,647 regular files; locked manifests retain 408 positive and 97
  normal rows.
- VinDr-Mammo: 2,759 regular files; frozen manifests retain 115 positive and
  800 normal rows.
- The normalized catalog resolves all 7,402 distinct recorded paths with zero
  missing targets.
- GCDM remains at commit `5e998c582ff582c211bb68a4687820030efe9478`.
- LeFusion remains at commit `03dc67bd8169ced5f8bb6a8707d73377f110ebff`.
- The ASCR suite passes 432 tests after migration; registry, documentation and
  STRC checks pass 19/19.
