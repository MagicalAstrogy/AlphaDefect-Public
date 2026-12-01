# Use the active Forestcraft transport release when the management listener has migrated.
from pathlib import Path
import runpy
transport_study = Path(__file__).resolve().parents[1]/"throughput5000/weight-distribution"
if ((transport_study/"management/takeover").is_file() or (transport_study/"origin-recovery/selected").is_file()) and (transport_study/"origin-recovery/manifest.json").is_file():
    runpy.run_path(str(transport_study/"follow-origin.py"), run_name="__main__")
    raise SystemExit(0)

import json,os,shlex,socket,subprocess,time
from pathlib import Path
d=Path(__file__).resolve().parent;c=d.parent
cfgfile=d/'ports.json'
if cfgfile.exists():ports=json.loads(cfgfile.read_text())
else:
 with socket.socket() as s:s.bind(('127.0.0.1',0));lp=s.getsockname()[1]
 ports=dict(source=47322,forward=lp);cfgfile.write_text(json.dumps(ports))
hashes=json.loads((c/'replay-mix/file-hashes.json').read_text())
script='game-v0.114.0/tools/remote/collector_relay.py'
src="port="+str(ports['source'])+"; sha="+repr(hashes[script][0])+"\n"+r"""
import fcntl,hashlib,json,os,socket,subprocess,sys,time
from pathlib import Path
b=Path('/content/sv_rl');w=b/'upstream-weights';w.mkdir(exist_ok=True)
f=(w/'launch.lock').open('a');fcntl.flock(f,fcntl.LOCK_EX)
assert Path('/proc/self/cgroup').read_text().strip()=='0::/'
assert not json.loads((b/'runs/forestcraft/archetypes_state.json').read_text())['mastered']
lp=int((b/'forestcraft-job.pid').read_text())
entry=Path(next(os.fsdecode(x) for x in Path(f'/proc/{lp}/cmdline').read_bytes().split(bytes(1)) if x.endswith(b'/train_defect.py')))
path=entry.parents[1]/'tools/remote/collector_relay.py'
assert path.is_relative_to(b) and hashlib.sha256(path.read_bytes()).hexdigest()==sha
pf=w/'mirror.pid'
if pf.exists():
 n=int(pf.read_text());proc=Path(f'/proc/{n}/cmdline')
 args=proc.read_bytes().split(bytes(1)) if proc.exists() else []
 prior=next((Path(os.fsdecode(x)) for x in args if x.endswith(b'/tools/remote/collector_relay.py')),None)
 if prior and prior.is_relative_to(b) and prior.is_file() and hashlib.sha256(prior.read_bytes()).hexdigest()==sha and b'--listen-port' in args and args[args.index(b'--listen-port')+1]==os.fsencode(str(port)):
  print(json.dumps(dict(pid=n,port=port,reused=True)));sys.exit(0)
with socket.socket() as sock:sock.bind(('127.0.0.1',port))
args=['nice','-n','10','python3','-I','-u',str(path),'--upstream-port','47321','--listen-port',str(port),'--token-file',str(b/'.bridge-token')]
with (w/'source.log').open('ab') as log:
 worker=subprocess.Popen(args,cwd=b,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
pf.write_text(str(worker.pid)+'\n')
print(json.dumps(dict(pid=worker.pid,port=port,reused=False)))
"""
r=subprocess.run(['ssh','-S',str(c/'sv-elf.sock'),'-o','ProxyCommand=false','root@colab-runtime',shlex.join(['python3','-c',src])],capture_output=True,text=True,timeout=25)
if r.returncode:raise RuntimeError(r.stderr[-500:])
record=json.loads(r.stdout);record['forward']=ports['forward'];(d/'source.json').write_text(json.dumps(record,indent=2));print(record)
