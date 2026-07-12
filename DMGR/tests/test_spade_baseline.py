import torch

from dmgr_medical.spade_baseline import (
    ConditionalPatchDiscriminator,
    SpadeLesionGenerator,
    composite_inside_mask,
)


def test_spade_generator_and_discriminator_shapes() -> None:
    background = torch.zeros(2, 1, 80, 80)
    mask = torch.zeros(2, 1, 80, 80)
    mask[:, :, 35:45, 35:45] = 1
    generator = SpadeLesionGenerator(base_channels=16)
    generated = generator(background, mask)
    assert generated.shape == background.shape
    assert generated.min() >= -1 and generated.max() <= 1
    discriminator = ConditionalPatchDiscriminator(base_channels=16)
    logits = discriminator(generated, mask)
    assert logits.ndim == 4 and logits.shape[:2] == (2, 1)


def test_composite_preserves_pixels_outside_mask() -> None:
    background = torch.zeros(1, 1, 8, 8)
    generated = torch.ones_like(background)
    mask = torch.zeros_like(background)
    mask[:, :, 2:6, 2:6] = 1
    result = composite_inside_mask(background, generated, mask)
    assert torch.equal(result[mask == 0], background[mask == 0])
    assert torch.equal(result[mask == 1], generated[mask == 1])
