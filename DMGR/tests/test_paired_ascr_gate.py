from __future__ import annotations

import numpy as np
import pandas as pd

from dmgr_medical.evaluation.paired_ascr_gate import (
    build_cpm_table,
    fixed_threshold_summary,
    paired_summary,
)


def _froc(group: str, dataset: str, offset: float = 0.0) -> pd.DataFrame:
    rows = []
    for seed in (9201, 9202):
        for index, target in enumerate((0.25, 0.5, 1.0, 2.0, 4.0)):
            rows.append(
                {
                    "seed": seed,
                    "group": group,
                    "fp_target": target,
                    "dataset": dataset,
                    "dataset_type": "positive",
                    "sensitivity": 0.1 * index + 0.01 * (seed - 9201) + offset,
                }
            )
    return pd.DataFrame(rows)


def test_build_cpm_table_matches_seeds_and_groups() -> None:
    reference = _froc("ascr", "real_lesion_val")
    paired = pd.concat(
        [_froc("paired_lambda0", "cbis_val", 0.01), _froc("paired_ascr", "cbis_val", 0.02)],
        ignore_index=True,
    )
    result = build_cpm_table(
        reference,
        paired,
        reference_dataset="real_lesion_val",
        paired_dataset="cbis_val",
    )
    assert result["seed"].tolist() == [9201, 9202]
    assert np.allclose(result["paired_ascr_minus_ascr"], 0.02)
    assert np.allclose(result["paired_ascr_minus_lambda0"], 0.01)


def test_build_cpm_table_accepts_bnlocked_source_groups() -> None:
    reference = _froc("ascr", "real_lesion_val")
    paired = pd.concat(
        [
            _froc("paired_lambda0_bnlocked", "cbis_val", 0.01),
            _froc("paired_ascr_bnlocked", "cbis_val", 0.02),
        ],
        ignore_index=True,
    )
    result = build_cpm_table(
        reference,
        paired,
        reference_dataset="real_lesion_val",
        paired_dataset="cbis_val",
        lambda0_group="paired_lambda0_bnlocked",
        paired_group="paired_ascr_bnlocked",
    )
    assert np.allclose(result["paired_ascr_minus_ascr"], 0.02)
    assert np.allclose(result["paired_ascr_minus_lambda0"], 0.01)


def test_paired_summary_applies_lower_ci_noninferiority_gate() -> None:
    result = paired_summary(pd.Series([0.01] * 5), margin=-0.02)
    assert result["passes_noninferiority"] is True
    assert result["ci95_lower"] > -0.02
    assert result["wins"] == 5


def test_fixed_threshold_summary_preserves_fp_unit() -> None:
    frame = pd.DataFrame(
        {
            "group": ["ascr", "ascr", "paired_ascr", "paired_ascr"],
            "sensitivity": [0.6, 0.8, 0.7, 0.9],
            "normal_fp_per_patch": [1.0, 1.0, 0.8, 0.6],
            "normal_image_fp_rate": [0.4, 0.5, 0.3, 0.4],
            "positive_nonlesion_fp_per_patch": [0.1, 0.2, 0.1, 0.1],
        }
    )
    result = fixed_threshold_summary(frame).set_index("group")
    assert np.isclose(result.loc["paired_ascr", "normal_fp_per_patch_mean"], 0.7)
