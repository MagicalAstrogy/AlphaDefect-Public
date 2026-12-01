"""Record which checkpoint, metadata and policy files advance around a slow learner update."""
import json,time
from stage_io import g4,m
from release import here,read,record
start=read(here/'g4-started.json');body=g4.remote_program("""
root=b/'runs/forestcraft';dir=b/stage;proc=Path('/proc')/str(pid)
assert int((b/'forestcraft-job.pid').read_text())==pid and os.fsencode(str(dir/'release/game-v0.114.0/python/train_defect.py')) in (proc/'cmdline').read_bytes().split(bytes(1))
def tail(p):
 with p.open('rb') as f:
  f.seek(max(0,p.stat().st_size-180000));lines=f.read().splitlines()
 for line in reversed(lines):
  try:return json.loads(line)['version']
  except (ValueError,KeyError):pass
for _ in range(60):
 now=time.time()
 try:st=json.loads((root/'status.json').read_text())
 except ValueError:time.sleep(.2);continue
 if now-st['time']>=6:break
 time.sleep(.45)
def met(p):
 try:
  u=p.stat();return [u.st_size,u.st_mtime_ns/1e9,u.st_ino]
 except FileNotFoundError:return None
files=[root/'status.json',root/'log.jsonl',root/'latest.pt',root/'latest.tmp',root/'train.log',dir/'ppo-ranks.jsonl',Path('/dev/shm')/f'sts2rl_{pid}.pt',Path('/dev/shm')/f'sts2rl_{pid}.tmp']
ans=dict(t=now,age=now-st['time'],v=st['version'],log=tail(root/'log.jsonl'),audit=tail(dir/'ppo-ranks.jsonl'),main=(proc/'syscall').read_text().split()[0],wchan=(proc/'wchan').read_text(),files={p.name:met(p) for p in files})
print(json.dumps(ans))
""",pid=start['pid'],stage=start['stage'])
v=json.loads(m.remote(m.leader,body,timeout=65));record('stalled-files-'+str(v['v']),v);print(v)
