"""Bound the canonical learner's CUDA caching allocator on the existing G4."""
import hashlib
import json
from pathlib import Path
import sys

here = Path(__file__).resolve().parent
t = here.parent
sys.path.insert(0,str(t/"macro-cuts"))
from release_cut import build_image, read, root, run, save, sha, suite

out = run/"performance_5000/learner-memory"
out.mkdir(exist_ok=True)
source = t/"arrow-release"
start = read(source/"g4-started.json")
previous = read(source/"g4-release.json")
setting = {"learner_cuda_allocator_mib":8192}
sources = ["python/sts2rl/train.py","python/sts2rl/config.py"]


def record(name, result):
    for directory in (here,out):
        save(directory/(name+".json"),result)


def build():
    image = Path(previous["directory"])/"extracted"
    config = previous["config_member"]
    cfg = read(image/config)
    assert not (cfg.keys() & setting.keys()) and sha(image/config) == start["config_sha"]
    assert (cfg["minibatch"],cfg["grad_accum"],cfg["epochs"],cfg["batch_steps"]) == (1024,2,3,16384)
    assert cfg["actors"]*cfg["envs_per_actor"] == 240 and cfg["eval_workers"] == cfg["eval_envs"] == 2
    baseline = read(t/"pair-practice/window-5.json")
    assert baseline["learners"][0]["pid"] == start["pid"] and baseline["hardware"]["board_peak_gib"] > 19
    before = {name:sha(image/"game-v0.114.0"/name) for name in sources}
    patch = {"game-v0.114.0/"+name:(root/name).read_bytes() for name in sources}
    for name in sources:
        compile(patch["game-v0.114.0/"+name],name,"exec")
    patch[config]=(json.dumps(dict(cfg,**setting),ensure_ascii=False,indent=2)+"\n").encode()
    spec = build_image(previous,start,patch,here,record)
    after = {name:hashlib.sha256(patch["game-v0.114.0/"+name]).hexdigest() for name in sources}
    record("lineage",dict(incumbent=start["release"],candidate=spec["bundle"],before=before,after=after,
                          config_change=setting,native=spec["native"],files=spec["files"],baseline=baseline["hardware"]))
    return spec


if __name__ == "__main__":
    build()
    for role in ("g4","public"):
        if not (here/(role+"-suite.json")).exists():
            expected = read(source/"g4-suite.json")["passed"] if role=="g4" else read(t/"minion-hp/verified.json")["public_tests"]
            suite(role,work=here,write=record,expected=expected)
