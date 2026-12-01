"""Transfer ownership of one fully committed native learner checkpoint."""
import hashlib,json,os,signal,sys,time
from pathlib import Path
import torch
b=Path('/content/sv_rl');work=b/'ritsu-06161';run=b/'runs/forestcraft';ck=run/'latest.pt'
pid=int(sys.argv[1]);supervisor=os.getppid()
before=Path(f'/proc/{pid}');old_config=b/'memory-update/train-config.json';pidfile=b/'forestcraft-job.pid'
stage=json.loads((work/'staged.json').read_text())
pin=work/'last-before-ritsu.pt';candidate=work/'next-commit.pt'
def load(p):return json.loads(p.read_text())
def save(p,v):
 t=p.with_suffix('.next');t.write_text(json.dumps(v,indent=2)+'\n');os.replace(t,p)
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def old_alive():
 try:a=(before/'cmdline').read_bytes().split(bytes(1))
 except (FileNotFoundError,ProcessLookupError):return False
 return os.fsencode(old_config) in a and any(x.endswith(b'/train_defect.py') for x in a)
def tail(p):
 with p.open('rb') as f:
  f.seek(max(0,p.stat().st_size-220000));return json.loads(f.read().splitlines()[-1])
def ready():
 ev=load(run/'eval_progress.json')
 return ev.get('done',-1)==ev.get('total',-2) and tail(run/'eval.jsonl')['version']==ev['version'] and not (run/'.eval_pending.json').exists() and not load(run/'archetypes_state.json')['mastered']
def log_matches(meta):
 r=tail(run/'log.jsonl');return (meta['version'],meta['total_steps'])==(r['version'],r['total_steps'])
assert old_alive() and not pin.exists() and not (work/'learner-switch.json').exists()
assert int(pidfile.read_text())==pid and Path('/proc/self/cgroup').read_text().strip()=='0::/'
last=ck.stat().st_ino
while old_alive():
 if ck.stat().st_ino==last:
  time.sleep(.16);continue
 last=ck.stat().st_ino
 try:
  if not ready():continue
 except (FileNotFoundError,json.JSONDecodeError):continue
 candidate.unlink(missing_ok=True);os.link(ck,candidate)
 blob=torch.load(candidate,map_location='cpu',mmap=True,weights_only=False)
 meta=dict(version=blob['version'],total_steps=blob['total_steps'])
 assert meta['version']%5==0 and blob['opt'] and blob['ema'] and blob['obs_format']==30
 del blob
 if not log_matches(meta):continue
 # Check the log and the checkpoint while the optimizer cannot cross their boundary.
 # If another commit or evaluation won the race, let the same learner continue.
 retiring=False;pic=None
 try:
  os.kill(pid,signal.SIGSTOP)
  deadline=time.monotonic()+3
  while old_alive() and (before/'stat').read_text().rsplit(')',1)[1].split()[0] not in ('T','t') and time.monotonic()<deadline:time.sleep(.005)
  if not old_alive() or (before/'stat').read_text().rsplit(')',1)[1].split()[0] not in ('T','t'):continue
  if ck.stat().st_ino!=candidate.stat().st_ino or not log_matches(meta) or not ready():continue
  candidate.replace(pin)
  p=pidfile.with_suffix('.next');p.write_text(str(supervisor)+'\n');p.replace(pidfile)
  pic=load(run/'archetypes_state.json')
  os.kill(pid,signal.SIGTERM);retiring=True
 finally:
  if old_alive():os.kill(pid,signal.SIGCONT)
 if retiring:break
else:raise RuntimeError('The identified previous learner exited before a handoff')
while old_alive():time.sleep(.2)
assert log_matches(meta),'The committed training log changed during handoff'
digest=sha(pin)
if sha(ck)!=digest:
 other=work/'last-interrupted.pt';os.link(ck,other)
 tmp=work/'resume-link';os.link(pin,tmp);os.replace(tmp,ck)
assert sha(ck)==digest
course=load(run/'archetypes_state.json')
assert course==pic,'The curriculum changed before the successor could start'
save(work/'course-at-handoff.json',course)
receipt=dict(**meta,sha256=digest,previous_pid=pid,new_pid=supervisor,phase=pic['phase'],epoch=pic['epoch'],release=stage['bundle'],config_sha256=sha(old_config),curriculum_sha256=sha(run/'archetypes_state.json'),last_eval_version=course.get('last_eval_version'),time=time.time())
save(work/'learner-switch.json',receipt)
print('Verified committed resume',meta['version'],meta['total_steps'],digest,flush=True)
