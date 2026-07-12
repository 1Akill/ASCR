import pytest
import torch

from dmgr_medical.patch_models import MODEL_ARCHITECTURES, build_patch_model
from dmgr_medical.evaluation.froc import _load_model


@pytest.mark.parametrize("architecture", sorted(MODEL_ARCHITECTURES))
def test_patch_model_accepts_single_channel_80px_input(architecture: str) -> None:
    model = build_patch_model(architecture)
    model.eval()
    with torch.no_grad():
        output = model(torch.zeros(2, 1, 80, 80))
    assert output.shape == (2,)


def test_patch_model_rejects_unknown_architecture() -> None:
    with pytest.raises(ValueError, match="unknown model architecture"):
        build_patch_model("unknown")


def test_froc_loader_reconstructs_checkpoint_architecture(tmp_path) -> None:
    model = build_patch_model("resnet18")
    checkpoint = tmp_path / "model.pt"
    torch.save(
        {"model_state_dict": model.state_dict(), "args": {"model_arch": "resnet18"}},
        checkpoint,
    )
    loaded = _load_model(checkpoint, torch.device("cpu"))
    loaded.eval()
    with torch.no_grad():
        assert loaded(torch.zeros(1, 1, 80, 80)).shape == (1,)
