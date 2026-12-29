import pytest
import torch

from IMDLBenCo.model_zoo import HiFi_Net
from IMDLBenCo.registry import MODELS


@pytest.mark.parametrize("freq_stem", [False, True])
def test_hifi_net_is_registered_and_follows_output_contract(freq_stem):
    assert MODELS.get("HiFi_Net") is HiFi_Net

    torch.manual_seed(0)
    model = HiFi_Net(freq_stem=freq_stem).eval()
    image = torch.randn(2, 3, 64, 64)
    mask = torch.zeros(2, 1, 64, 64)
    mask[:, :, 16:48, 16:48] = 1

    with torch.inference_mode():
        output = model(image=image, mask=mask, label=torch.ones(2))

    assert output["pred_mask"].shape == (2, 1, 64, 64)
    assert output["pred_label"] is None
    assert torch.isfinite(output["backward_loss"])
    assert torch.all((output["pred_mask"] >= 0) & (output["pred_mask"] <= 1))


def test_hifi_net_decoder_size_keeps_input_resolution():
    model = HiFi_Net(freq_stem=False, decoder_size=32).eval()
    image = torch.randn(1, 3, 64, 64)
    mask = torch.zeros(1, 1, 64, 64)

    with torch.inference_mode():
        output = model(image=image, mask=mask, label=torch.zeros(1))

    assert output["pred_mask"].shape == (1, 1, 64, 64)
    assert torch.isfinite(output["backward_loss"])
