from pathlib import Path

from dmgr_medical.ascr_pipeline import _ascr_config_hash, _pair_id


def test_pair_provenance_is_stable_for_background_and_config(tmp_path: Path) -> None:
    background = tmp_path / "background.png"
    background.write_bytes(b"background-pixels")
    config = {"seed": 7, "injection_mode": "ascr_score_rect"}

    first_pair_id = _pair_id(background, "sample_00000")
    second_pair_id = _pair_id(background, "sample_00000")

    assert first_pair_id == second_pair_id
    assert first_pair_id != _pair_id(background, "sample_00001")
    assert _ascr_config_hash(config) == _ascr_config_hash(dict(reversed(list(config.items()))))
