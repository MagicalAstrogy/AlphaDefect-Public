"""Run the three requested fixed-data cases consecutively on the learner and resume its protected production state."""
import hashlib
import io
import json
import shlex
import subprocess
import sys
import tarfile
from pathlib import Path

w=Path(__file__).resolve().parent;c=w.parent
sys.path.insert(0,str(c/"ritsu-06161"))
from stage import root,ssh

out=root/"python/runs/forestcraft_colab/performance_5000"
accept=json.loads((out/"compiler-comparison.json").read_text())
source=accept["production_entry"]
revision=accept["runtime_release"]
assert accept["steady_comparison_complete"] and accept["gpu_gradient_gate"]
backup=json.loads((out/"fixed-corpus.json").read_text())
checkpoint=json.loads((out/"control-switch.json").read_text())
assert sum(v["rows"] for v in backup["files"].values())>=65536
assert (w/"replay-smoke.json").is_file()
quality="--quality" in sys.argv
if quality:
    choices=json.loads((out/"timing-decision.json").read_text())
    assert choices["beneficial"] and choices["checkpoint_sha256"]==checkpoint["sha256"]
else:choices={}
remote_dir="/content/sv_rl/throughput5000/"+("short-ppo" if quality else "fixed-ppo")
handoff=(c/"ritsu-06161/learner-handoff.py").read_text().replace("work=b/'ritsu-06161'","work=Path(__file__).resolve().parent")
files={"learner-handoff.py":handoff.encode(),"replay-native.py":(w/"replay-native.py").read_bytes(),
       "ppo-audit.py":(w/"per-rank-audit.py").read_bytes(),
       "staged.json":json.dumps({"bundle":revision}).encode()}
if quality:files["short-study.py"]=(w/"short-study.py").read_bytes()
digests={k:hashlib.sha256(v).hexdigest() for k,v in files.items()}
payload=io.BytesIO()
with tarfile.open(fileobj=payload,mode="w") as tar:
    for n,raw in files.items():
        info=tarfile.TarInfo(n);info.size=len(raw);tar.addfile(info,io.BytesIO(raw))
params=dict(directory=remote_dir,entry=source,revision=revision,expected=digests,cohort=backup["files"],
            cksha=checkpoint["sha256"],after_version=accept["after_window_end"],quality=quality,
            current_entry=source if quality else accept.get("handoff_from_entry",source),
            beneficial=choices.get("beneficial",[]),budget=262144)
script=r"""
import hashlib,io,json,os,shlex,subprocess,sys,tarfile,time
from pathlib import Path
b=Path('/content/sv_rl');r=b/'runs/forestcraft';w=Path(directory);control=b/'throughput5000/control'
assert Path('/proc/self/cgroup').read_text().strip()=='0::/' and os.getpriority(os.PRIO_PROCESS,0)==0
w.mkdir(exist_ok=True,parents=True)
intent=w/'enqueued.json'
if intent.exists():
 rec=json.loads(intent.read_text());p=Path('/proc')/str(rec['pid'])/'cmdline'
 if p.is_file() and any(a.endswith((b'/train_defect.py',b'/forestcraft-job.sh')) for a in p.read_bytes().split(bytes(1))):
  print(json.dumps(rec));sys.exit(0)
 raise RuntimeError('Inspect the existing timing request before retrying')
def sha(path):
 with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
p=int((b/'forestcraft-job.pid').read_text());proc=Path('/proc')/str(p)
args=[os.fsdecode(x) for x in (proc/'cmdline').read_bytes().split(bytes(1)) if x]
assert current_entry in args and Path(entry).is_file() and str(b/'memory-update/train-config.json') in args
runtime=Path(entry).parents[3]
assert runtime.parent==b/'throughput5000' and json.loads((runtime/'manifest.json').read_text())['bundle']==revision
assert json.loads((r/'status.json').read_text())['version']>=after_version
assert not json.loads((r/'archetypes_state.json').read_text())['mastered']
ck=control/'last-before-ritsu.pt'
assert sha(ck)==cksha and all(sha(control/name)==item['sha256'] for name,item in cohort.items())
env=dict(os.fsdecode(x).split('=',1) for x in (proc/'environ').read_bytes().split(bytes(1)) if b'=' in x)
env.pop('TORCH_LOGS',None)
with tarfile.open(fileobj=io.BytesIO(sys.stdin.buffer.read())) as archive:
 assert set(archive.getnames())==set(expected)
 for name,digest in expected.items():
  data=archive.extractfile(name).read();assert hashlib.sha256(data).hexdigest()==digest
  tmp=w/(name+'.next');tmp.write_bytes(data);os.replace(tmp,w/name)
py=os.readlink(proc/'exe')
native=[py,'-I','-u',str(w/'ppo-audit.py'),entry,'--config',str(b/'memory-update/train-config.json')]
driver=w/'cases.sh'
cases=['set -euo pipefail']
options=([(16384,3)]+[tuple(v) for v in beneficial]) if quality else [(16384,3),(32768,3),(32768,2)]
assert len(options)==len(set(options)) and set(options)<={(16384,3),(32768,3),(32768,2)}
for bs,ep in options:
 result=w/f'{bs}-e{ep}.json'
 if quality:
  command=['timeout','--kill-after=60s','100m',py,'-I','-u',str(w/'short-study.py'),'train','--python-dir',str(Path(entry).parent),
           '--checkpoint',str(ck),'--course',str(control/'course-at-handoff.json'),'--output',str(w/f'{bs}-e{ep}'),
           '--batch-steps',str(bs),'--epochs',str(ep),'--budget',str(budget)]
 else:
  command=['timeout','--kill-after=30s','30m',py,'-I','-u',str(w/'replay-native.py'),'--python-dir',str(Path(entry).parent),
           '--checkpoint',str(ck),'--batches',*[str(control/n) for n in sorted(cohort)],'--output',str(result),
           '--batch-steps',str(bs),'--epochs',str(ep),'--fixed-passes']
 cases.append(shlex.join(command))
driver.write_text('\n'.join(cases)+'\n')
job=w/'forestcraft-job.sh'
job.write_text("set -euo pipefail\ncd /content/sv_rl\nexec 8>"+shlex.quote(str(w/'handoff.lock'))+"\nflock -n 8 || exit 1\n"
  +"python3 -u "+shlex.quote(str(w/'learner-handoff.py'))+" "+str(p)+"\nexec 9>forestcraft-job.lock\nflock 9\necho $$ >forestcraft-job.pid\n"
  +"if bash "+shlex.quote(str(driver))+" >"+shlex.quote(str(w/'cases.log'))+" 2>&1; then date -u >"+shlex.quote(str(w/'completed'))
  +"; else date -u >"+shlex.quote(str(w/'failed'))+"; fi\nexec "+shlex.join(native)+" >>runs/forestcraft/train.log 2>&1\n")
with (w/'handoff.log').open('ab') as f:
 j=subprocess.Popen(['bash',str(job)],env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=f,cwd=b,start_new_session=True)
rec=dict(pid=j.pid,old_pid=p,source=entry,previous_source=current_entry,revision=revision,after_window=after_version,time=time.time(),quality=quality,
         options=options,benchmark_sha=expected['short-study.py' if quality else 'replay-native.py'])
tmp=intent.with_suffix('.pending');tmp.write_text(json.dumps(rec));os.replace(tmp,intent)
print(json.dumps(rec))
"""
result=subprocess.run(ssh("sv-elf")+[shlex.join(["python3","-c","globals().update("+repr(params)+")\n"+script])],
                      input=payload.getvalue(),capture_output=True,timeout=120)
if result.returncode:raise RuntimeError(result.stderr.decode()[-650:])
print(result.stdout.decode())
