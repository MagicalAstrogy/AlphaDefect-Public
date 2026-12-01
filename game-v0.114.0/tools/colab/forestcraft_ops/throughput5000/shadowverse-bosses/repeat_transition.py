"""Run the ordinary whole-game and encounter samplers together across the boss transition."""
import hashlib
import json
import os
import shutil
import sys
import time

from resume_smoke import b, launch

sample = b / "smoke-run"
scratch = b / "smoke-mixed-run"


def verify():
    import torch
    from package_course import record

    start = json.loads((scratch / "boss_stage_start.json").read_bytes())
    weights = scratch / "standard_mastered.pt"
    ck = torch.load(scratch / "latest.pt", map_location="cpu", weights_only=False, mmap=True)
    state = torch.load(weights, map_location="cpu", weights_only=True, mmap=True)
    rows = [json.loads(s) for s in (scratch / "log.jsonl").read_text().splitlines()]
    after = [r for r in rows if r["version"] > start["first_policy_version"]]
    with weights.open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == start["sha256"] == ck["boss_stage"]["sha256"]
    assert after and ck["total_steps"] >= 320 and ck["version"] == after[-1]["version"]
    assert len(after) == ck["version"] - start["first_policy_version"]
    assert all(r["epochs"] and not r["nan_skipped"] for r in after)
    counts = {k: sum(r[k] for r in after) for k in ("boss_episodes", "run_steps", "run_segments", "stuck")}
    moved = sum(not torch.equal(v, ck["state"][name]) for name, v in state.items())
    assert moved and counts["run_steps"] and counts["boss_episodes"] and not counts["stuck"]
    record("mixed-transition", dict(isolated=True, synthetic_course_fixture=True, envs=2,
           source_sha=start["sha256"], first_policy=start["first_policy_version"], last=ck["version"],
           steps_after=ck["total_steps"] - start["total_steps"], updates=len(after), changed_tensors=moved,
           counts=counts, at=time.time()))


if __name__ == "__main__":
    if sys.argv[1:] == ["verify"]:
        verify()
    else:
        stable = sys.argv[1:] == ["stable-source"]
        if stable:
            scratch = b / "smoke-mixed-stable-run"
        scratch.mkdir(mode=0o700)
        shutil.copy(sample / "archetypes_state.json", scratch)
        os.link(sample / "standard_mastered.pt", scratch / "standard_mastered.pt")
        cfg = json.loads((b / "transition-smoke-config.json").read_bytes())
        assert cfg["envs_per_actor"] == 2 and cfg["run_fraction"] == .5
        if stable:
            cfg["opt_warmup"] = 0
        cfg["run_dir"] = str(scratch)
        launch(cfg, b / ("transition-smoke-stable-config.json" if stable else "transition-smoke-mixed-config.json"))
