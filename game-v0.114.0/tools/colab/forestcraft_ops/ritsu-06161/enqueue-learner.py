import hashlib,json,shlex,subprocess
from pathlib import Path
from stage import ssh as cmd, d, meta as m
from roll import root,ranks
for node in ranks:
 r=json.loads((root/(node+'.json')).read_text());assert r['accepted'] and r['release']==m['bundle']
code="""
import hashlib,json,os,shlex,subprocess,sys
from pathlib import Path
b=Path('/content/sv_rl');w=b/'ritsu-06161';r=b/'runs/forestcraft';pf=b/'forestcraft-job.pid'
assert Path('/proc/self/cgroup').read_text().strip()=='0::/' and os.getpriority(os.PRIO_PROCESS,0)==0
revision=json.loads((w/'staged.json').read_text())['bundle'];assert revision==required
intent=w/'learner-enqueued.json'
if intent.exists():
 previous=json.loads(intent.read_text());f=Path('/proc')/str(previous['supervisor'])/'cmdline'
 if f.exists() and any(x.endswith((b'/ritsu-06161/forestcraft-job.sh',b'/ritsu-06161/release/game-v0.114.0/python/train_defect.py')) for x in f.read_bytes().split(bytes(1))):
  print(json.dumps(previous));sys.exit(0)
assert not (w/'learner-switch.json').exists() and not (w/'last-before-ritsu.pt').exists()
pid=int(pf.read_text());p=Path(f'/proc/{pid}');a=[os.fsdecode(x) for x in (p/'cmdline').read_bytes().split(bytes(1)) if x]
cfg=b/'memory-update/train-config.json';assert str(cfg) in a
entry=next(x for x in a if x.endswith('/train_defect.py'));assert (b/entry).resolve()==b/'reward-fix/release/game-v0.114.0/python/train_defect.py'
config=json.loads(cfg.read_text());assert config['actors']==2 and config['envs_per_actor']==8 and config['grad_accum']==2 and config['stop_on_archetype_mastery']
assert not json.loads((r/'archetypes_state.json').read_text())['mastered']
observer=w/'ppo-audit.py'
assert hashlib.sha256(observer.read_bytes()).hexdigest()==observer_sha
a[a.index(entry):a.index(entry)+1]=[str(observer), str(w/'release/game-v0.114.0/python/train_defect.py')];a[0]=os.readlink(p/'exe')
env=dict(os.fsdecode(x).split('=',1) for x in (p/'environ').read_bytes().split(bytes(1)) if x and b'=' in x)
env['STS2_GAME_DIR']=str(w/'release/game-v0.114.0/game/v0.114.0')
handoff=w/'learner-handoff.py';handoff.write_bytes(sys.stdin.buffer.read())
job=w/'forestcraft-job.sh'
job.write_text("set -euo pipefail\\ncd /content/sv_rl\\nexec 8>ritsu-06161/learner-handoff.lock\\nflock -n 8 || exit 1\\n" + "python3 -u "+shlex.quote(str(handoff))+" "+str(pid)+"\\n" + "exec 9>forestcraft-job.lock\\nflock 9\\necho $$ >forestcraft-job.pid\\nexec "+shlex.join(a)+" >>runs/forestcraft/train.log 2>&1\\n")
with (w/'handoff.log').open('ab') as log:
 proc=subprocess.Popen(['bash',str(job)],env=env,cwd=b,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
record=dict(previous_pid=pid,supervisor=proc.pid,revision=revision)
temp=intent.with_suffix('.next');temp.write_text(json.dumps(record));temp.replace(intent)
print(json.dumps(record))
"""
out=subprocess.run([*cmd('sv-elf'),shlex.join(['python3','-c','required='+repr(m['bundle'])+'\nobserver_sha='+repr(hashlib.sha256((d/'ppo-audit.py').read_bytes()).hexdigest())+'\n'+code])],input=(d/'learner-handoff.py').read_bytes(),capture_output=True,timeout=30)
if out.returncode:raise RuntimeError(out.stderr.decode()[-600:])
print(out.stdout.decode().strip())
