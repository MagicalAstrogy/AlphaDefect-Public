"""Measure the same FP32 actor calls in isolated processes with different OpenMP wait policies."""
import argparse
import hashlib
import json
import os
import pickle
import sys
import time
from pathlib import Path

p = argparse.ArgumentParser()
for key in ("project", "config", "work"):
    p.add_argument("--" + key, required=True, type=Path)
p.add_argument("--mode", choices=["stock2", "passive2", "single"], required=True)
p.add_argument("--block", type=int, required=True)
a = p.parse_args()
sys.path.insert(0, str(a.project / "python"))
import numpy as np
import torch
from sts2rl.features import collate_ragged
from sts2rl.model import ModelConfig, PolicyValueNet

torch.set_num_threads(1 if a.mode == "single" else 2)
torch.set_num_interop_threads(1)
cfg = json.loads(a.config.read_text())
ck = torch.load(a.work / "actor.pt", map_location="cpu", mmap=True, weights_only=False)
net = PolicyValueNet(ModelConfig(**cfg["model"])).eval()
net.load_state_dict(ck["state"], strict=True)
with (a.work / "observations.pkl").open("rb") as file:
    data = pickle.load(file)["data"]
assert np.all(data.header[:, 0] == 30)
rng = np.random.default_rng(91283)
widths = (1, 2, 4, 6, 8, 10, 12, 16)
indices = [rng.choice(len(data), n, replace=False) for _ in range(4) for n in widths]
batches = [collate_ragged(data.select(ix)).to("cpu") for ix in indices]
signature = hashlib.sha256(b"".join(ix.tobytes() for ix in indices)).hexdigest()
ref = a.work / "reference.npz"
order = np.random.default_rng(69173 + a.block).permutation(len(batches))

def sample(b):
    logit, v, phi = net.forward_phi(b)
    return [logit.float().softmax(-1).numpy(), v.float().numpy(), phi.float().numpy()]

with torch.no_grad():
    outputs = {f"{i}_{j}": arr for i, b in enumerate(batches) for j, arr in enumerate(sample(b))}
    if not ref.exists():
        assert a.mode == "stock2" and a.block == 0
        np.savez(ref, **outputs)
    reference = np.load(ref)
    errors = [0.0] * 3
    different = 0
    for i, ix in enumerate(indices):
        for j in range(3):
            x, y = outputs[f"{i}_{j}"], reference[f"{i}_{j}"]
            assert np.isfinite(x).all() and x.shape == y.shape
            errors[j] = max(errors[j], float(np.abs(x - y).max(initial=0)))
            if j == 0:
                different += int((x.argmax(-1) != y.argmax(-1)).sum())
    samples = []
    for idx in order:
        start = time.perf_counter()
        start_cpu = time.process_time()
        net.forward_phi(batches[idx])
        done_cpu = time.process_time()
        done = time.perf_counter()
        gap = (0, 0.002, 0.006, 0.012)[idx % 4]
        if gap:
            time.sleep(gap)
        samples.append(dict(rows=len(indices[idx]), requested_gap_ms=1000*gap, forward_wall_ms=1000*(done-start),
                            forward_cpu_ms=1000*(done_cpu-start_cpu), gap_wall_ms=1000*(time.perf_counter()-done),
                            gap_cpu_ms=1000*(time.process_time()-done_cpu)))
report = dict(mode=a.mode, block=a.block, indices=signature, version=ck["version"], samples=samples,
              rows=sum(map(len, indices)), argmax_different=different, max_abs_prob_value_phi=errors,
              threads=torch.get_num_threads(), wait_policy=os.environ.get("OMP_WAIT_POLICY"), spin=os.environ.get("GOMP_SPINCOUNT"))
(a.work / (a.mode + "-" + str(a.block) + ".json")).write_text(json.dumps(report))
