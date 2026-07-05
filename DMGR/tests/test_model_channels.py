import torch

from guided_diffusion.script_util import create_model


def test_create_model_supports_single_channel_learned_variance() -> None:
    model = create_model(
        image_size=32,
        in_channels=1,
        num_channels=32,
        num_res_blocks=1,
        channel_mult="1,1",
        learn_sigma=True,
        attention_resolutions="16",
        num_heads=1,
        num_head_channels=32,
    )
    output = model(torch.randn(2, 1, 32, 32), torch.tensor([1, 2]))
    assert output.shape == (2, 2, 32, 32)


def test_create_model_keeps_rgb_default() -> None:
    model = create_model(
        image_size=32,
        num_channels=32,
        num_res_blocks=1,
        channel_mult="1,1",
        learn_sigma=True,
        attention_resolutions="16",
        num_heads=1,
        num_head_channels=32,
    )
    output = model(torch.randn(1, 3, 32, 32), torch.tensor([1]))
    assert output.shape == (1, 6, 32, 32)
