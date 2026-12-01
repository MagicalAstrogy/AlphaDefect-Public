import threading
from unittest.mock import Mock

import pytest
import torch

from sts2rl import checkpoint_io
from sts2rl.checkpoint_io import BufferedCheckpointWriter
from sts2rl.config import TrainConfig
from sts2rl.train import save_checkpoint


def test_sparse_checkpoint_bytes_preserve_offsets_and_length(tmp_path):
    block = checkpoint_io._BLOCK_BYTES
    path = tmp_path / "checkpoint.tmp"
    payloads = [
        b"",
        b"short",
        bytes(3 * block),
        b"x" + bytes(3 * block - 2) + b"y",
        bytes(2 * block) + b"zip tail",
        b"x" * block + bytes(2 * block) + b"y" * block,
    ]
    for payload in payloads:
        with path.open("wb") as output, memoryview(payload) as source:
            counted = Mock(wraps=output)
            checkpoint_io._write_checkpoint_bytes(counted, source)
            written = sum(len(call.args[0]) for call in counted.write.call_args_list)
        assert path.read_bytes() == payload
        if len(payload) >= 3 * block:
            assert written <= len(payload) - block


def test_buffered_checkpoints_capture_mutable_state_and_publish_in_order(tmp_path, monkeypatch):
    path = tmp_path / "latest.pt"
    torch.save({"version": 0}, path)
    writer = BufferedCheckpointWriter(path, capacity=2)
    publish = writer._publish
    entered = threading.Event()
    release = threading.Event()
    published = []

    def slow_first_write(snapshot):
        if not published:
            entered.set()
            assert release.wait(8)
        publish(snapshot)
        saved = torch.load(path, weights_only=True)
        published.append((saved["version"], saved["weight"].item(), saved["step"].item()))

    monkeypatch.setattr(writer, "_publish", slow_first_write)
    state = {"version": 1, "weight": torch.tensor(3.0), "step": torch.tensor(7)}
    try:
        writer.save(state)
        assert entered.wait(4)
        state["version"] = 2
        state["weight"].add_(1)
        state["step"].add_(1)
        writer.save(state)
        assert torch.load(path, weights_only=True)["version"] == 0

        state["version"] = 3
        state["weight"].add_(1)
        state["step"].add_(1)
        invoked = threading.Event()
        finished = threading.Event()

        def third_save():
            invoked.set()
            writer.save(state)
            finished.set()

        thread = threading.Thread(target=third_save)
        thread.start()
        assert invoked.wait(2) and not finished.wait(.15)
        release.set()
        thread.join(5)
        assert finished.is_set()
    finally:
        release.set()
        writer.close()
    assert published == [(1, 3, 7), (2, 4, 8), (3, 5, 9)]
    assert not path.with_suffix(".tmp").exists()


def test_failed_replacement_preserves_previous_checkpoint(tmp_path, monkeypatch):
    path = tmp_path / "latest.pt"
    torch.save({"version": 9}, path)
    writer = BufferedCheckpointWriter(path, capacity=1)

    def fail(source, destination):
        assert source == path.with_suffix(".tmp") and destination == path
        raise OSError("simulated checkpoint failure")

    monkeypatch.setattr(checkpoint_io.os, "replace", fail)
    writer.save({"version": 10})
    with pytest.raises(OSError, match="simulated checkpoint failure"):
        writer.close()
    assert torch.load(path, weights_only=True)["version"] == 9
    assert not path.with_suffix(".tmp").exists()


def test_training_checkpoint_round_trips_through_both_writers(tmp_path):
    cfg = TrainConfig.for_character("FORESTCRAFT")
    assert cfg.checkpoint_write_ahead == 0
    net = torch.nn.Linear(3, 2)
    opt = torch.optim.Adam(net.parameters(), lr=.0003)
    net(torch.ones(1, 3)).sum().backward()
    opt.step()
    extra = {"ema": {k: v.detach().clone() for k, v in net.state_dict().items()}}
    sync_path = tmp_path / "sync.pt"
    async_path = tmp_path / "async.pt"
    writer = BufferedCheckpointWriter(async_path, capacity=1)
    try:
        save_checkpoint(sync_path, net, opt, cfg, 5, .4, 1000, 6, 125, extra)
        save_checkpoint(async_path, net, opt, cfg, 5, .4, 1000, 6, 125, extra, writer=writer)
    finally:
        writer.close()
    reference, saved = [torch.load(p, weights_only=False, mmap=True) for p in (sync_path, async_path)]
    assert saved.keys() == reference.keys()
    for key in saved.keys() - {"state", "opt", "ema"}:
        assert saved[key] == reference[key]
    restored = torch.nn.Linear(3, 2)
    restored.load_state_dict(saved["state"])
    loaded_opt = torch.optim.Adam(restored.parameters())
    loaded_opt.load_state_dict(saved["opt"])
    assert loaded_opt.state_dict()["param_groups"] == reference["opt"]["param_groups"]
    for name, value in restored.state_dict().items():
        assert torch.equal(value, reference["state"][name])
        assert torch.equal(saved["ema"][name], reference["ema"][name])
    for parameter, group in loaded_opt.state_dict()["state"].items():
        for name, value in group.items():
            assert torch.equal(value, reference["opt"]["state"][parameter][name])
