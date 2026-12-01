"""Stage, roll, and verify a single headless-engine canary on the accepted GPU collector."""
import argparse
import hashlib
import io
import json
import os
import sys
import tarfile
import time
from pathlib import Path

w=Path(__file__).resolve().parent;d=w.parent;c=d.parent
sys.path[:0]=[str(d/"hardware"),str(c/"ritsu-06161")]
from stage import root,remote,save
from window import native
r=root/"python/runs/forestcraft_colab";out=r/"performance_5000/native-profile"
node="sv-elf-gpu1"
def read(p):return json.loads(p.read_text())
def sha(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def gate():
    assert read(r/"performance_5000/hardware/retention-decision.json")["decision"]=="retain"
    assert read(out/"local-parity.json")["full_suite"]==22 and not read(r/"archetypes_state.json")["mastered"]

def stage():
    gate();proof=read(out/"local-parity.json")
    folder=w/"candidate/publish";dll=folder/"Sts2Headless.dll";assert sha(dll)==proof["binary"]
    files={n:(folder/n).read_bytes() for n in ('Sts2Headless.dll','Sts2Headless.pdb')};stream=io.BytesIO()
    with tarfile.open(fileobj=stream,mode="w:gz",compresslevel=2) as tf:
        for n,data in files.items():
            i=tarfile.TarInfo(n);i.size=len(data);tf.addfile(i,io.BytesIO(data))
    owner=read(c/"campaign-ownership.json")
    options=dict(tag=owner["tag"],boot=owner["colab"][node]["boot"],old=proof["production_binary"],
                 expected={n:hashlib.sha256(v).hexdigest() for n,v in files.items()})
    code=r"""
import hashlib,importlib.util,io,json,os,sys,tarfile
from pathlib import Path
b=Path('/content/sv_rl');stage=b/'candidate';work=stage/'listener-canary';work.mkdir(exist_ok=True)
assert (b/'.forestcraft-campaign-id').read_text().strip()==tag and Path('/proc/sys/kernel/random/boot_id').read_text().strip()==boot
assert Path('/proc/self/cgroup').read_text().strip()=='0::/'
release=stage/'release';entry=release/'game-v0.114.0/engine/Sts2Headless/bin/Release/net9.0'
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
assert sha(entry/'Sts2Headless.dll')==old
with tarfile.open(fileobj=io.BytesIO(sys.stdin.buffer.read())) as tf:
 assert set(tf.getnames())==set(expected)
 for n,digest in expected.items():
  p=work/n;data=tf.extractfile(n).read();assert hashlib.sha256(data).hexdigest()==digest
  if p.exists():assert sha(p)==digest
  else:
   t=p.with_suffix(p.suffix+'.next');t.write_bytes(data);os.replace(t,p)
for n in ('Sts2Headless.runtimeconfig.json','Sts2Headless.deps.json'):
 p=work/n
 if not p.exists():os.link(entry/n,p)
 assert sha(p)==sha(entry/n)
spec=importlib.util.spec_from_file_location('candidate_job',stage/'candidate-job.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);module.runtime(release)
os.environ['STS2_DLL']=str(work/'Sts2Headless.dll')
from sts2env.env import DEFAULT_DLL
assert DEFAULT_DLL==work/'Sts2Headless.dll'
native=module.probe(release,stage/'rundown/Rundown.dll')
value=dict(native=native,old=old,new=expected['Sts2Headless.dll'],boot=boot)
(work/'staged.json').write_text(json.dumps(value))
print(json.dumps(value))
"""
    result=json.loads(remote(node,"\n".join(k+"="+repr(v) for k,v in options.items())+"\n"+code,stream.getvalue(),timeout=120))
    save(out/"canary-staged.json",result);return result

def switch(direction):
    gate();staged=read(out/"canary-staged.json")
    assert direction in ("apply","rollback","paired-a","paired-b","accept-all","restore-all")
    script=r"""
from pathlib import Path
import fcntl,json,os,shlex,subprocess,sys,time
b=Path('/content/sv_rl');w=b/'candidate/listener-canary';st=json.loads((w/'staged.json').read_text());expected=str(w/'Sts2Headless.dll')
assert st['new']==digest and st['boot']==Path('/proc/sys/kernel/random/boot_id').read_text().strip()
lock=(w/'enqueue.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX)
pf=b/'collector.pid';prior=int(pf.read_text());proc=Path('/proc')/str(prior)
a=[os.fsdecode(v) for v in (proc/'cmdline').read_bytes().split(bytes(1)) if v]
env=dict(os.fsdecode(v).split('=',1) for v in (proc/'environ').read_bytes().split(bytes(1)) if b'=' in v)
work=w/direction;work.mkdir(exist_ok=True);intent=work/'enqueued.json'
if intent.exists():
 info=json.loads(intent.read_text())
 assert info['pid']==prior and any(s.endswith(('/remote_actors.py','/forestcraft-collector.sh')) for s in a)
 print(json.dumps(info));sys.exit()
assert str(b/'candidate/release/game-v0.114.0/tools/remote/remote_actors.py') in a
assert [a[a.index('--'+k)+1] for k in ('rank0','actors','envs','device')]==['700','2','24','cuda']
assert '--weight-deltas' in a
entry=str(b/'candidate/release/game-v0.114.0/tools/remote/remote_actors.py')
launcher=str(w/'pair-launch.py')
if launcher in a:a.remove(launcher)
for k in ('FORESTCRAFT_PAIRED_ENGINE_RANK','FORESTCRAFT_PAIRED_ENGINE_DLL','FORESTCRAFT_PAIRED_ENGINE_REPORT'):env.pop(k,None)
env.pop('STS2_DLL',None)
if direction in ('apply','accept-all'):env['STS2_DLL']=expected
elif direction in ('paired-a','paired-b'):
 raw=sys.stdin.buffer.read();assert __import__('hashlib').sha256(raw).hexdigest()==launcher_sha
 file=Path(launcher)
 if file.is_file():assert file.read_bytes()==raw
 else:
  tmp=file.with_suffix('.pending');tmp.write_bytes(raw);os.replace(tmp,file)
 env.update(FORESTCRAFT_PAIRED_ENGINE_RANK='700' if direction=='paired-a' else '701',FORESTCRAFT_PAIRED_ENGINE_DLL=expected,FORESTCRAFT_PAIRED_ENGINE_REPORT=str(work))
 a.insert(a.index(entry),launcher)
root=subprocess.check_output(['readlink',str(proc/'exe')],text=True).strip();a[0]=root
stop=work/'stop-prior.py'
stop.write_text('''import os,sys,psutil,time
from pathlib import Path
p=psutil.Process(int(sys.argv[1]));start=float(sys.argv[2])
assert p.create_time()==start and os.getpgid(p.pid)==p.pid
args=p.cmdline();assert any(a.endswith('/remote_actors.py') for a in args) and args[args.index('--rank0')+1]=='700'
children=p.children(recursive=True)
p.terminate()
try:p.wait(timeout=60)
except psutil.TimeoutExpired:
 if p.is_running():p.kill()
p.wait(timeout=15)
alive=[q for q in children if q.is_running() and q.status()!=psutil.STATUS_ZOMBIE]
for q in alive:
 try:q.terminate()
 except psutil.NoSuchProcess:pass
gone,alive=psutil.wait_procs(alive,timeout=5)
for q in alive:
 if q.is_running() and q.status()!=psutil.STATUS_ZOMBIE:q.kill()
''')
import psutil
parent_time=psutil.Process(prior).create_time()
job=work/'forestcraft-collector.sh'
job.write_text('set -euo pipefail\ncd /content/sv_rl\nexec 8>'+shlex.quote(str(work/'commit.lock'))+'\nflock -n 8 || exit 1\n'
 +'echo $$ > '+shlex.quote(str(work/'next.pid'))+'\nmv '+shlex.quote(str(work/'next.pid'))+' '+shlex.quote(str(pf))+'\n'
 +shlex.join([root,'-I',str(stop),str(prior),str(parent_time)])+'\nexec '+shlex.join(a)+'\n')
with (b/'candidate/collector.log').open('ab') as log:
 j=subprocess.Popen(['bash',str(job)],stdin=subprocess.DEVNULL,stdout=log,stderr=log,env=env,cwd=b,start_new_session=True)
v=dict(direction=direction,pid=j.pid,prior_pid=prior,new_engine=env.get('STS2_DLL'),started=time.time(),sha256=st['new'] if direction in ('apply','accept-all') else st['old'] if direction in ('rollback','restore-all') else [st['old'],st['new']])
tmp=intent.with_suffix('.new');tmp.write_text(json.dumps(v));os.replace(tmp,intent);print(json.dumps(v))
"""
    launcher=(w/"pair-launch.py").read_bytes() if direction in ("paired-a","paired-b") else b""
    options="direction="+repr(direction)+"\ndigest="+repr(staged["new"])+"\nlauncher_sha="+repr(hashlib.sha256(launcher).hexdigest())+"\n"
    value=json.loads(remote(node,options+script,launcher))
    save(out/(direction+"-switch.json"),value)
    return value

def actual(direction="apply"):
    meta=read(out/(direction+"-switch.json"));staged=read(out/"canary-staged.json")
    script=r"""
from pathlib import Path
import hashlib,json,os,psutil
b=Path('/content/sv_rl');w=b/'candidate';r=b/'runs/collector';src=w/'release/game-v0.114.0'
p=int((b/'collector.pid').read_text());proc=psutil.Process(p)
entry=src/'tools/remote/remote_actors.py';args=proc.cmdline()
assert p==target
dll=(w/'listener-canary/Sts2Headless.dll') if direction=='apply' else src/'engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll'
game=src/'game/v0.114.0';lib=game/'mods/STS2-RitsuLib/compat/0.114.0/STS2-RitsuLib.Runtime.dll';engines=[]
for q in proc.children(recursive=True):
 try:
  if q.name()!='dotnet':continue
  a=q.cmdline();f=Path('/proc')/str(q.pid)
  if str(dll) in a and 'serve' in a and os.fsencode('STS2_GAME_DIR='+str(game)) in (f/'environ').read_bytes().split(bytes(1)):
   if any(z.endswith(' '+str(lib)) and z.split()[4]==str(lib.stat().st_ino) for z in (f/'maps').read_text().splitlines()):engines.append(q.pid)
 except (psutil.NoSuchProcess,FileNotFoundError):pass
status=json.loads((r/'collector.json').read_text()) if (r/'collector.json').is_file() else {}
print(json.dumps(dict(pid=p,real=str(entry) in args,engines=engines,active_version=status.get('version'),trajs=status.get('sent',0),restarts=status.get('restarts'),
  status_started=status.get('started'),process_started=proc.create_time(),dll=str(dll),sha256=hashlib.sha256(dll.read_bytes()).hexdigest())))
"""
    v=json.loads(remote(node,"direction="+repr(direction)+"\ntarget="+str(meta["pid"])+"\n"+script,timeout=40))
    assert v["sha256"]==meta["sha256"]
    return v

if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("action",choices=["stage","apply","rollback","live"]);ap.add_argument("--direction",default="apply");a=ap.parse_args()
    v=stage() if a.action=="stage" else actual(a.direction) if a.action=="live" else switch(a.action)
    if "engines" in v:v["engines"]=len(v["engines"])
    print(json.dumps(v,ensure_ascii=False))
