from types import SimpleNamespace

import torch

from sts2rl.train import _limit_cuda_memory


def test_learner_allocator_resolves_the_current_or_named_device(monkeypatch):
    limits = []
    queried = []
    def properties(index):
        queried.append(index)
        return SimpleNamespace(total_memory=32 * 2**30)

    monkeypatch.setattr(torch.cuda, "current_device", lambda: 2)
    monkeypatch.setattr(torch.cuda, "get_device_properties", properties)
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", lambda fraction, index: limits.append((fraction, index)))
    assert _limit_cuda_memory(torch.device("cpu"), 8192) == 0
    assert _limit_cuda_memory(torch.device("cuda"), 0) == 0
    assert _limit_cuda_memory(torch.device("cuda"), 8192) == 8 * 2**30
    assert _limit_cuda_memory(torch.device("cuda:0"), 65536) == 32 * 2**30
    assert queried == [2, 0] and limits == [(.25, 2), (1.0, 0)]
