from __future__ import annotations

import pandas as pd

from scripts.evaluate_paired_ascr_grid import select_config, summarize_configs


def _per_seed() -> pd.DataFrame:
    rows = []
    for epsilon, fixed_fp in ((2, 0.9), (4, 0.8)):
        for seed in range(5):
            rows.append({
                "epsilon_over_255": epsilon, "pair_delta": 0.05, "pair_lambda": 0.05,
                "seed": 9201 + seed, "cpm": 0.65, "cpm_delta_vs_ascr": 0.01,
                "fixed_sensitivity": 0.7, "fixed_normal_fp_per_patch": fixed_fp,
                "pair_margin_final": -0.02 * epsilon,
            })
    return pd.DataFrame(rows)


def test_selection_prefers_lowest_fixed_fp_after_noninferiority() -> None:
    summary = summarize_configs(_per_seed(), margin=-0.02)
    selected, reason = select_config(summary)
    assert selected is not None
    assert int(selected["epsilon_over_255"]) == 4
    assert "Selected" in reason


def test_selection_stops_when_no_configuration_is_noninferior() -> None:
    frame = _per_seed()
    frame["cpm_delta_vs_ascr"] = -0.05
    summary = summarize_configs(frame, margin=-0.02)
    selected, reason = select_config(summary)
    assert selected is None
    assert "No configuration" in reason
