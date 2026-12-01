"""Tie the GPU parity measurements to a live, committed candidate update on the same learner."""
import json
import sys
import time
from pathlib import Path

w=Path(__file__).resolve().parent
sys.path.insert(0,str(w.parent/"ritsu-06161"))
from stage import remote,save,root


def inspect(label):
    src=r"""
from pathlib import Path
import json,hashlib
b=Path('/content/sv_rl');stage=b/'throughput5000'/('optimized-v'+label[-1]);trial=b/'throughput5000'/label;run=b/'runs/forestcraft'
pid=int((b/'forestcraft-job.pid').read_text());proc=Path('/proc')/str(pid)
args=proc.joinpath('cmdline').read_bytes().split(bytes(1))
status=json.loads((run/'status.json').read_text())
if (trial/'validation-failed').is_file():raise RuntimeError((trial/'validation.log').read_text()[-400:])
out=dict(version=status["version"],pid=pid,live=bool(args) and any(x.endswith((b'/train_defect.py',b'/forestcraft-job.sh')) for x in args))
if (trial/'validation-passed').is_file() and (trial/'versions.jsonl').is_file():
 sw=json.loads((trial/'learner-switch.json').read_text())
 actual=[json.loads(l) for l in (trial/'versions.jsonl').read_bytes().splitlines(keepends=True) if l.endswith(b'\n')]
 if len(actual)>=2 and status["version"]>=actual[1]["version"]:
    assert int(pid)==sw['new_pid'] and str(stage/'release/game-v0.114.0/python/train_defect.py').encode() in args
    env=dict(x.split(b'=',1) for x in (proc/'environ').read_bytes().split(bytes(1)) if b'=' in x)
    assert env[b'STS2_GAME_DIR']==str(b/'ritsu-06161/release/game-v0.114.0/game/v0.114.0').encode()
    assert (actual[0]["version"],actual[0]["total_steps"])==(sw["version"],sw["total_steps"])
    assert actual[1]["version"]==sw["version"]+1 and actual[1]["total_steps"]>sw["total_steps"]
    meta=json.loads((stage/'manifest.json').read_text())
    for name,h in meta["files"].items():
        assert hashlib.sha256((stage/'release'/name).read_bytes()).hexdigest()==h
    report=json.loads((trial/'parity-gpu.json').read_text())
    assert report["compile"] and report["device"]=="cuda" and report["cases"]["mixed"]["rows"]==1024 and report["cases"]["tail"]["rows"]==12
    assert report["after_train_sha"]==meta["files"]["game-v0.114.0/python/sts2rl/train.py"]
    out.update(report=report,switch=sw,manifest=meta,commits=actual[:2],game_dir=env[b'STS2_GAME_DIR'].decode())
print(json.dumps(out))
"""
    return json.loads(remote("sv-elf","label="+repr(label)+"\n"+src))


if __name__=="__main__":
    dest=root/"python/runs/forestcraft_colab/performance_5000"
    label=sys.argv[1] if len(sys.argv)>1 else "candidate2"
    assert label in ("candidate2","candidate3")
    while True:
        state=inspect(label)
        print(state["pid"],state["version"],"protected GPU parity",bool(state.get("report")),flush=True)
        if not state["live"]:raise RuntimeError("The existing supervisor is not alive")
        if "report" in state:
            report=state.pop("report");save(dest/("parity-gpu.json" if label=="candidate2" else "parity-gpu-v3.json"),report)
            save(dest/(label+"-runtime.json"),state)
            break
        time.sleep(25)
