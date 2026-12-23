import pytest
import torch
from nf4_qlora import fused_grouped_lora


@pytest.mark.parametrize("missing", [0, 1])
def test_half_pair_rejected_before_kernel(missing):
    pair = [torch.zeros(1), torch.zeros(1)]
    pair[missing] = None
    with pytest.raises(ValueError, match="both LoRA matrices"):
        fused_grouped_lora(None, None, None, (), (), *pair)
