import pytest
import torch

from llm_from_scratch.device import pick_device, set_seed


def test_cpu_device_and_seed():
    set_seed(123)
    a = torch.rand(3)
    set_seed(123)
    b = torch.rand(3)
    assert torch.equal(a, b)
    assert pick_device("cpu").type == "cpu"


@pytest.mark.skipif(torch.cuda.is_available(), reason="CUDA is available")
def test_cuda_request_without_a_gpu():
    with pytest.raises(RuntimeError):
        pick_device("cuda")
