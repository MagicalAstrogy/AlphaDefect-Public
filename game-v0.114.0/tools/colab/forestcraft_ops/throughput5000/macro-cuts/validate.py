"""Compare emitted prefix/suffix pairs to the exact incumbent learner on native Forestcraft trajectories."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import struct
import sys
from types import SimpleNamespace

PROJECT_ROOT = Path(
    os.environ.get("FORESTCRAFT_PROJECT_ROOT") or Path(__file__).resolve().parents[5]
).expanduser().resolve()

os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
here = Path(__file__).resolve().parent
t = here.parent
parent = json.loads((t / "puppet-revival/g4-release.json").read_text())
root = PROJECT_ROOT
sys.path.insert(0, str(root / "python"))
import numpy as np
from sts2rl import bridge, train
from sts2rl.features import Ragged


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


source = Path(parent["directory"]) / "extracted/game-v0.114.0/python/sts2rl/train.py"
module = importlib.util.spec_from_file_location("sts2rl._puppet_learner", source)
incumbent = importlib.util.module_from_spec(module)
module.loader.exec_module(incumbent)


def equal_frames(a, b):
    assert len(a) == len(b)
    for key in a.__dataclass_fields__:
        np.testing.assert_array_equal(getattr(a, key), getattr(b, key))


def audit(group, seg_adv, enable):
    folder = t / "forest-training-mix/step-size" / group
    path = folder / "cohort.json"
    cohort = json.loads(path.read_text())
    cfg = SimpleNamespace(macro_lam=.95, macro_defer_lag=12, run_group=1,
                          macro_seg_adv=seg_adv, macro_release_at_cut=enable)
    base_pending, pending, released = {}, {}, {}
    games = steps = early = committed = 0
    for rec in cohort["files"]:
        if rec["mode"] != 1:
            continue
        raw = (folder / rec["file"]).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == rec["sha"] and raw[:4] == bridge.MAGIC
        size, length = struct.unpack_from("<QQ", raw, 4)
        assert len(raw) == 20 + size + length
        kind, _, item = bridge.decode(raw[20:20+size], raw[20+size:])
        assert kind == "traj"
        n = item["len"]
        normal = dict(item, fresh=np.ones(n, bool))
        candidate = dict(item, fresh=np.ones(n, bool))
        left = incumbent.macro_defer(normal, base_pending, cohort["version"], cfg)
        right = train.macro_defer(candidate, pending, cohort["version"], cfg)
        np.testing.assert_array_equal(normal["fresh"], candidate["fresh"])
        if right is not None:
            released.setdefault(item["gid"], []).append(right)
            use = np.flatnonzero(right["fresh"])
            assert len(use) == right["len"]
            intake = train.deferred_macro_intake([right], use)
            assert sum(act[1] for counts in intake.values() for act in counts) == len(use)
            closed = train.macro_cut_intake([right], use, cohort["version"], cfg.macro_defer_lag)
            if item.get("segment"):
                assert enable and not closed and right["macro_outcome"] == "cut_prefix"
                early += right["len"]
            elif enable:
                assert all(a == b == c for acts in closed.values() for a, b, c, *_ in acts)
                committed += sum(a[0] for acts in closed.values() for a in acts)
        if left is None:
            continue
        assert not item.get("segment") and right["macro_outcome"] == left["macro_outcome"]
        pieces = released.pop(item["gid"])
        equal_frames(left["ragged"], Ragged.concat([part["ragged"] for part in pieces]))
        for key in ("actions", "logp", "logp_mu", "values", "vers", "adv", "ret", "macro",
                    "fresh", "forced", "anc", "sig", "rewards"):
            np.testing.assert_array_equal(left[key], np.concatenate([part[key] for part in pieces]))
        games += 1
        steps += left["len"]
    assert pending.keys() == base_pending.keys() and (not enable or committed == steps)
    return dict(source=sha(path), mode=group, enabled=enable, segment_advantage=seg_adv,
                complete=games, macro=steps, early=early, all_fields_exact=True)


if __name__ == "__main__":
    variants = [audit(group, seg, flag) for seg in (False, True) for flag in (False, True)
                for group in ("train", "holdout")]
    assert sum(v["early"] for v in variants if v["enabled"] and not v["segment_advantage"]) == 924
    result = dict(incumbent=parent["bundle"], prior_train=sha(source),
                  candidate={k: sha(root/k) for k in ("python/sts2rl/train.py", "python/sts2rl/config.py",
                                                     "python/tests/test_macro_intake.py")}, variants=variants)
    (here / "parity.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(variants))
