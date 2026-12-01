"""Compare the production CPU rollout collation against the deployed crossover and ungrouped policy."""
import os
import hashlib
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

from paired_actor import split_groups

PROJECT_ROOT = Path(
    os.environ.get("FORESTCRAFT_PROJECT_ROOT") or Path(__file__).resolve().parents[5]
).expanduser().resolve()

directory = Path(__file__).resolve().parent
project = PROJECT_ROOT
sys.path.insert(0, str(project/"python"))
from sts2rl.features import N_POOLS, collate_ragged
from sts2rl.model import ModelConfig, PolicyValueNet, load_state

torch.set_num_threads(2)
torch.set_num_interop_threads(1)
run = project/"python/runs/forestcraft_colab"
config = json.loads((run/"config.json").read_text())
recording = directory.parent/"corpus/parity-corpus.pkl"
with recording.open("rb") as f:
    data = pickle.load(f)["data"]
assert np.all(data.header[:, 0] == 30)
blob = torch.load(run/"latest.pt", weights_only=False, mmap=True, map_location="cpu")
net = PolicyValueNet(ModelConfig(**config["model"])).eval()
load_state(net, blob["state"])
rng = np.random.default_rng(9941)
counts = dict(rows=0, changed_batches=0, argmax_changed=0, policy=0.0, value=0.0, phi=0.0, field_output_tensors_equal=0)
with torch.no_grad():
    for size in (1, 2, 4, 6, 8, 10, 12, 16)*14:
        sample = data.select(rng.choice(len(data), size, replace=False))
        old = collate_ragged(sample).to("cpu")
        new = collate_ragged(sample, group_small_cpu_batches=True).to("cpu")
        widths = old["core_mask"].sum(1).numpy()
        width = old["core_mask"].shape[1]
        trial = split_groups(widths, width, N_POOLS)
        expected = trial or [(np.arange(size), width)]
        assert [(i.tolist(), k) for i, k in new["groups"]] == [(i.tolist(), k) for i, k in expected]
        left = net.forward_phi(old)
        right = net.forward_phi(new)
        field_batch = dict(old, groups=[(torch.from_numpy(i), k) for i, k in expected])
        field = net.forward_phi(field_batch)
        for integrated, serving in zip(right, field):
            assert torch.equal(integrated, serving)
            counts["field_output_tensors_equal"] += 1
        probabilities = [output[0].softmax(-1) for output in (left, right)]
        for name, (first, second) in zip(("policy", "value", "phi"), (probabilities, (left[1], right[1]), (left[2], right[2]))):
            difference = (first-second).abs()
            assert torch.isfinite(difference).all()
            counts[name] = max(counts[name], float(difference.max()))
        counts["rows"] += size
        counts["changed_batches"] += int(trial is not None)
        counts["argmax_changed"] += int((left[0].argmax(-1) != right[0].argmax(-1)).sum())
assert counts["changed_batches"] > 0 and counts["argmax_changed"] == 0
out = run/"performance_5000/cpu-collectors/aws-live-groups/after-final-room/integrated-parity.json"
receipt = dict(counts, source_rows=len(data), corpus_sha256=hashlib.sha256(recording.read_bytes()).hexdigest(),
               ungrouped_within_1e_6=counts["policy"] < 1e-6, policy_version=blob["version"],
               field_reference="The grouping used by both currently serving AWS actors", torch=str(torch.__version__), device="CPU FP32")
out.write_text(json.dumps(receipt, indent=2)+"\n")
print(receipt)
