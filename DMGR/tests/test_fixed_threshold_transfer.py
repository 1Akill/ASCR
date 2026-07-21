from __future__ import annotations

import pandas as pd
import pytest

from scripts.evaluate_fixed_threshold_transfer import summarize


def test_summarize_fixed_threshold_transfer() -> None:
    frame = pd.DataFrame(
        {
            "group": ["repaired", "repaired"],
            "fixed_threshold": [0.2, 0.4],
            "evaluation_normal_fp_per_patch": [0.8, 1.2],
            "evaluation_normal_image_fp_rate": [0.3, 0.5],
            "positive_sensitivity": [0.6, 0.8],
            "positive_nonlesion_fp_per_patch": [0.1, 0.2],
            "pooled_fp_per_patch": [0.6, 0.9],
        }
    )
    result = summarize(frame).iloc[0]
    assert result["fixed_threshold_mean"] == pytest.approx(0.3)
    assert result["evaluation_normal_fp_per_patch_mean"] == pytest.approx(1.0)
    assert result["positive_sensitivity_mean"] == pytest.approx(0.7)
