import torch

from dmgr_medical.ddpm_inpainting import (
    ConditionalInpaintingUNet,
    cosine_beta_schedule,
    sample_inpainting,
)


def test_conditional_unet_predicts_input_shape() -> None:
    model = ConditionalInpaintingUNet(base_channels=16)
    image = torch.zeros(2, 1, 80, 80)
    output = model(image, image, image, torch.tensor([1, 5]))
    assert output.shape == image.shape


def test_inpainting_sampler_preserves_known_background() -> None:
    model = ConditionalInpaintingUNet(base_channels=8)
    background = torch.zeros(1, 1, 16, 16)
    mask = torch.zeros_like(background)
    mask[:, :, 6:10, 6:10] = 1
    result = sample_inpainting(
        model, background, mask, cosine_beta_schedule(4),
        generator=torch.Generator().manual_seed(1),
    )
    assert result.shape == background.shape
    assert torch.equal(result[mask == 0], background[mask == 0])
