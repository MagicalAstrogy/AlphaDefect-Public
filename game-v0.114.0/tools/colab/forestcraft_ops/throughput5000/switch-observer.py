"""Resume from a protected production checkpoint using verbose compiler telemetry."""
import argparse
import hashlib
import io
import json
import shlex
import subprocess
import sys
import tarfile
from pathlib import Path

work = Path(__file__).resolve().parent
sys.path.insert(0,str(work.parent / "ritsu-06161"))
from stage import meta, reports, root, ssh


def switch(label, entry, revision, requirement):
    current = json.loads((root / "python/runs/forestcraft_colab/performance_5000/initial-baseline.json").read_text())
    assert current["release"] == meta["bundle"] and current["elapsed_s"] >= 600
    complete = json.loads((reports / "completed.json").read_text())
    base = "/content/sv_rl"
    directory = f"{base}/throughput5000/{label}"
    handoff = (work.parent / "ritsu-06161/learner-handoff.py").read_text()
    original = "work=b/'ritsu-06161'"
    assert handoff.count(original) == 1
    handoff = handoff.replace(original,"work=Path(__file__).resolve().parent")
    observer = (work / "observe-ppo.py").read_bytes()
    files = {"observe-ppo.py":observer, "learner-handoff.py":handoff.encode(),
             "measurement.json":json.dumps({"updates":100, "capture":4 if label == "control" else 0}).encode(),
             "staged.json":json.dumps({"bundle":revision}).encode()}
    stage_name=Path(entry).parents[3].name
    if label.startswith("candidate"):
        evidence=root/"python/runs/forestcraft_colab/performance_5000"
        comparison=json.loads((evidence/"parity-cpu.json").read_text())
        replays=json.loads((evidence/"reproduction.json").read_text())
        control=json.loads((evidence/"control-window.json").read_text())
        tested=json.loads((work/stage_name/"manifest.json").read_text())
        assert revision==tested["bundle"] and control["steady"]["elapsed_s"]>=600
        assert all(c["gradient_absolute_max"]==c["policy_max"]==c["value_max"]==0 for c in comparison["cases"].values())
        if label=="candidate3":
            assert (evidence/"candidate2-window.json").is_file()
            comparison=json.loads((evidence/"parity-cpu-v3.json").read_text())
        assert comparison["version"]==replays["checkpoint"]==control["switch"]["version"] and "22 passed" in (work/stage_name/"packaged-tests.log").read_text()
        assert comparison["after_train_sha"]==tested["files"]["game-v0.114.0/python/sts2rl/train.py"]
        files["check-parity.py"]=(work/"check-parity.py").read_bytes()
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream,mode="w") as archive:
        for name,data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            archive.addfile(info,io.BytesIO(data))
    digests = {k:hashlib.sha256(v).hexdigest() for k,v in files.items()}
    params = dict(base=base, directory=directory, expected=digests, entry=entry, criterion=requirement, label=label, stage_name=stage_name,
                  last_baseline=current["end_version"], expected_prior=complete["expected_pid"] if label=="control" else None)
    program = """
import hashlib,io,json,os,shlex,subprocess,sys,tarfile
from pathlib import Path
b=Path(base);w=Path(directory);run=b/'runs/forestcraft'
assert Path('/proc/self/cgroup').read_text().strip()=='0::/' and os.getpriority(os.PRIO_PROCESS,0)==0
p=int((b/'forestcraft-job.pid').read_text());proc=Path('/proc')/str(p)
intent=w/'enqueued.json'
if intent.exists():
    prev=json.loads(intent.read_text())
    alive=Path('/proc')/str(prev['pid'])/'cmdline'
    if alive.exists() and str(w).encode() in alive.read_bytes():
        print(json.dumps(prev));sys.exit(0)
    raise RuntimeError('Prior handoff needs inspection')
assert (expected_prior is None or p==expected_prior) and not (w/'learner-switch.json').exists()
args=[os.fsdecode(x) for x in (proc/'cmdline').read_bytes().split(bytes(1)) if x]
prior=next(x for x in args if x.endswith('/train_defect.py'))
assert criterion in args and Path(entry).is_file() and os.fsencode(base+'/memory-update/train-config.json') in (proc/'cmdline').read_bytes().split(bytes(1))
s=json.loads((run/'status.json').read_text())
assert s['version']>=last_baseline and not s['mastered'] and not (run/'eval_error.txt').exists()
assert (b/'ritsu-06161/acceptance.complete').is_file()
cfg=json.loads((run/'config.json').read_text())
assert (cfg['batch_steps'], cfg['minibatch'], cfg['grad_accum'], cfg['epochs'])==(16384,1024,2,3) and cfg['learner_compile']
pos=args.index(prior)
if args[pos-1].endswith(('/ppo-audit.py','/observe-ppo.py')):pos-=1
fallback=args[:pos]+args[args.index(prior):]
args[pos:args.index(prior)+1]=[str(w/'observe-ppo.py'),entry]
args[0]=os.readlink(proc/'exe')
fallback[0]=args[0]
env=dict(os.fsdecode(x).split('=',1) for x in (proc/'environ').read_bytes().split(bytes(1)) if b'=' in x)
assert env['STS2_GAME_DIR']==base+'/ritsu-06161/release/game-v0.114.0/game/v0.114.0'
env['TORCH_LOGS']='recompiles'
w.mkdir(parents=True,exist_ok=True)
with tarfile.open(fileobj=io.BytesIO(sys.stdin.buffer.read())) as tar:
    assert set(tar.getnames())==set(expected)
    for name,digest in expected.items():
        raw=tar.extractfile(name).read()
        assert hashlib.sha256(raw).hexdigest()==digest
        temp=w/(name+'.next');temp.write_bytes(raw);os.replace(temp,w/name)
launch=w/'forestcraft-job.sh'
validation=""
if label.startswith("candidate"):
 control=b/'throughput5000/control'
 old=json.loads((control/'learner-switch.json').read_text())
 if label=="candidate":
    assert p==old['new_pid'] and str(control/'observe-ppo.py') in (proc/'cmdline').read_bytes().decode().split(chr(0))
 elif label=="candidate2":
    prior_trial=b/'throughput5000/candidate'
    assert (prior_trial/'validation-failed').exists() and p==json.loads((prior_trial/'learner-switch.json').read_text())['new_pid']
    assert prior==base+'/ritsu-06161/release/game-v0.114.0/python/train_defect.py'
 elif label=="candidate3":
    prev=b/'throughput5000/candidate2'
    assert (prev/'validation-passed').is_file() and p==json.loads((prev/'learner-switch.json').read_text())['new_pid']
    assert prior==base+'/throughput5000/optimized-v2/release/game-v0.114.0/python/train_defect.py'
 m=json.loads((b/'throughput5000'/stage_name/'manifest.json').read_text())
 assert m['bundle']==json.loads((w/'staged.json').read_text())['bundle']
 for rel,digest in m['files'].items():
    path=b/'throughput5000'/stage_name/'release'/rel
    assert hashlib.sha256(path.read_bytes()).hexdigest()==digest
 gate=['timeout','--signal=TERM','--kill-after=30s','35m','env','TORCHINDUCTOR_COMPILE_THREADS=2','OMP_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1',
       args[0],'-I','-u',str(w/'check-parity.py'),'--before',str(b/'ritsu-06161/release/game-v0.114.0/python'),'--after',str(Path(entry).parent),
       '--ckpt',str(control/'last-before-ritsu.pt'),'--data',str(control/f"batch-{old['version']+1}.pkl"),'--output',str(w/'parity-gpu.json'),
       '--device','cuda','--compile','--exclusive','--rows','1024']
 validation=("if "+shlex.join(gate)+" >"+shlex.quote(str(w/'validation.log'))+" 2>&1; then\\n"
             +"  date -u >"+shlex.quote(str(w/'validation-passed'))+"\\nelse\\n"
             +"  date -u >"+shlex.quote(str(w/'validation-failed'))+"\\n  exec "+shlex.join(fallback)
             +" >>runs/forestcraft/train.log 2>&1\\nfi\\n")
launch.write_text("set -euo pipefail\\ncd /content/sv_rl\\nexec 8>"+shlex.quote(str(w/'handoff.lock'))+"\\nflock -n 8 || exit 1\\n"
                  +"python3 -u "+shlex.quote(str(w/'learner-handoff.py'))+" "+str(p)+"\\nexec 9>forestcraft-job.lock\\nflock 9\\necho $$ >forestcraft-job.pid\\n"+validation+"exec "+shlex.join(args)+" >>runs/forestcraft/train.log 2>&1\\n")
with (w/'handoff.log').open('ab') as f:
    j=subprocess.Popen(['bash',str(launch)],env=env,cwd=b,stdin=subprocess.DEVNULL,stdout=f,stderr=f,start_new_session=True)
result=dict(previous=p,pid=j.pid,baseline_end=last_baseline,code=entry,telemetry=expected['observe-ppo.py'])
t=intent.with_suffix('.tmp');t.write_text(json.dumps(result));os.replace(t,intent)
print(json.dumps(result))
"""
    result = subprocess.run(ssh("sv-elf")+[shlex.join(["python3","-c","globals().update("+repr(params)+")\n"+program])],
                            input=stream.getvalue(),capture_output=True,timeout=45)
    if result.returncode:
        raise RuntimeError(result.stderr.decode()[-550:])
    print(result.stdout.decode().strip(),flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("label",choices=["control","candidate","candidate2","candidate3"])
    parser.add_argument("--entry",default="/content/sv_rl/ritsu-06161/release/game-v0.114.0/python/train_defect.py")
    parser.add_argument("--revision",default=meta["bundle"])
    parser.add_argument("--require",default="/content/sv_rl/ritsu-06161/ppo-audit.py")
    args=parser.parse_args()
    switch(args.label,args.entry,args.revision,args.require)
