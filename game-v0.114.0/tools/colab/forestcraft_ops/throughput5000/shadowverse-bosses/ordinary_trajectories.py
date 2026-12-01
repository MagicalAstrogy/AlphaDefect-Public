"""Replay archived full Ascension 10 victories on the previous and current standard engines in lockstep."""
import gzip
import hashlib
import json
import os
import sys
from pathlib import Path

from package_course import here, package, prior, read, record, run, sha

old, new = (read(folder / "g4-release.json") for folder in (prior, here))
root = "game-v0.114.0"
image = package.tree("g4", new)
project = image / root
relative = Path(root) / "engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"
os.environ.update(STS2_DOTNET=str(image / "dotnet/dotnet"), STS2_GAME_DIR=str(project / "game/v0.114.0"),
                  STS2_VOCAB=str(project / "engine/catalog/vocab.txt"), DOTNET_EnableWriteXorExecute="0", DOTNET_TieredPGO="1")
sys.path.insert(0, str(project / "python"))
import numpy as np
from sts2env import Sts2Env
from sts2rl.config import TrainConfig

def main(parent=old, candidate=new, write=record):
    cohort = run / "performance_5000/learning-diagnostics/current-temperature"
    original = read(cohort / "design.json")
    candidate_image = package.tree("g4", candidate)
    cfg = TrainConfig.from_args(["--config", str(candidate_image / candidate["config_member"])])
    before = package.tree("g4", parent) / relative
    after = candidate_image / relative
    assert sha(before) == parent["native"] and sha(after) == candidate["native"]
    rows = []
    for tape in sorted((cohort / "replays").glob("*.gz"))[::6]:
        with gzip.open(tape, "rt") as stream:
            head = json.loads(next(stream))
            actions = [json.loads(line)["a"] for line in stream]
        assert head["win"] and head["steps"] == len(actions)
        options = dict(archetypes=original["archetypes"], obs_format=30, snapshots=True, privileged=False,
                       route_summary=cfg.route_summary, **cfg.cut_flags())
        trajectory = hashlib.sha256()
        with Sts2Env(before) as previous, Sts2Env(after) as current:
            # The standard checkpoint has no boss flag at all, including on legacy requests.
            a, b = (env.reset_run(cfg.character, 10, head["seed"], **options) for env in (previous, current))
            for step in range(len(actions) + 1):
                for name in ("header", "tok_ints", "tok_feats", "tok_priv", "cand_ints", "cand_feats"):
                    left, right = getattr(a, name), getattr(b, name)
                    np.testing.assert_array_equal(left, right, err_msg=f"{head['seed']} step {step} {name}")
                    trajectory.update(left.tobytes())
                assert a.done == b.done and a.stuck == b.stuck and a.victory == b.victory
                assert "shadowverse_boss_route" not in (b.extra or {})
                if step == len(actions): break
                index = actions[step]
                assert not a.done and not a.stuck and 0 <= index < a.num_actions
                a, b = previous.step(index), current.step(index)
            assert b.done and b.victory and not b.stuck and b.floor == head["floor"]
        rows.append(dict(seed=head["seed"], steps=len(actions), floor=b.floor, win=bool(b.victory),
                         sha256=trajectory.hexdigest(), source_tape_sha256=sha(tape)))
    assert len(rows) >= 3
    write("ordinary-trajectories", dict(parent_native=parent["native"], native=candidate["native"], archived_policy=original["version"],
           decisions=sum(r["steps"] for r in rows), frames=sum(r["steps"]+1 for r in rows), runs=rows))

if __name__ == "__main__":
    main()
