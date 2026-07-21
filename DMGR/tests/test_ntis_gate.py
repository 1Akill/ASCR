import pandas as pd

from dmgr_medical.evaluation.ntis_gate import GROUPS, build_gate, cpm_by_group


def test_ntis_gate_passes_only_when_random_and_shuffle_controls_fail():
    cpm = {group: 0.5 for group in GROUPS}
    cpm["ntis_pareto_safe"] = 0.6
    fixed = pd.DataFrame({
        "group": GROUPS,
        "normal_fp_per_patch": [1.0, 0.7, 0.9, 0.8, 0.85],
    })
    gate = build_gate(cpm, fixed)
    assert gate["diagnostic_gate_passed"]
    fixed.loc[fixed["group"].eq("shuffled_normal_tail"), "normal_fp_per_patch"] = 0.6
    assert not build_gate(cpm, fixed)["diagnostic_gate_passed"]


def test_cpm_uses_five_locked_points():
    rows = []
    for group in GROUPS:
        for target in (0.25, 0.5, 1.0, 2.0, 4.0):
            rows.append({"group": group, "dataset": "cbis_val", "dataset_type": "positive",
                         "fp_target": target, "sensitivity": target / 4.0})
    result = cpm_by_group(pd.DataFrame(rows), dataset="cbis_val")
    assert set(result) == set(GROUPS)
    assert result["ascr_all"] == sum((0.25, 0.5, 1.0, 2.0, 4.0)) / 5 / 4
