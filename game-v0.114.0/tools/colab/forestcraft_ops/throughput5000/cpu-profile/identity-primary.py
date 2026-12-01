"""Switch the canonical learner and evaluator to the cumulative native release at an intact checkpoint."""
import hashlib,importlib,json,os,subprocess,sys,time
from pathlib import Path
d=Path(__file__).resolve().parent
edition=os.environ.get('FORESTCRAFT_ENGINE_RELEASE','identity-reset')
if edition=='final-room':d=d.parent/'native-final-room'
w=d.parent/'native-profile';c=d.parents[1]
sys.path[:0]=[str(c/'ritsu-06161'),str(w),str(d.parent/'hardware')]
from stage import remote,save,root
from window import native
os.environ['FORESTCRAFT_ENGINE_RELEASE']=edition
run=root/'python/runs/forestcraft_colab';out=run/'performance_5000'/('native-final-room' if edition=='final-room' else 'native-identity')
def load(p):return json.loads(p.read_text())
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
gate=out/'listener-decision.json'
while not gate.is_file():
 if 'Traceback' in (d/('build.log' if edition=='final-room' else 'identity-package.log')).read_text():raise RuntimeError('Validate the candidate archive first')
 time.sleep(8)
s=importlib.import_module('stage-fleet');fleet=importlib.import_module('fleet-inspect')
manifest=s.manifest;before=next(v for v in load(s.before_path) if v['node']=='sv-elf')
if not (s.out/'staged/sv-elf.json').is_file():s.stage('sv-elf',s.overlay())
needed=[v['node'] for v in load(s.before_path) if v['node']!='sv-elf']
while not all((out/'rolling'/n/'apply-accepted.json').is_file() for n in needed):
 if (d/'roll-failed.json').is_file():raise RuntimeError('Inspect collector transition before starting canonical handoff')
 time.sleep(12)
staged=load(s.out/'staged/sv-elf.json')
original=(c/'ritsu-06161/learner-handoff.py').read_text()
handoff=original.replace("work=b/'ritsu-06161'","work=Path(__file__).resolve().parent")
handoff=handoff.replace("stage=json.loads((work/'staged.json').read_text())","stage=json.loads((work/'staged.json').read_text())")
# Record the exact data loaded at the durable boundary, including optimizer components.
old="assert sha(ck)==digest\ncourse="
new="""assert sha(ck)==digest
exact=torch.load(ck,map_location='cpu',mmap=True,weights_only=False)
opt=exact['opt']
summary=dict(version=exact['version'],total_steps=exact['total_steps'],net=len(exact['state']),ema=len(exact['ema']),
             adam=len(opt['state']),muon=len(exact['muon']['buf']),
             all_optimizer_parts={k:len(v.get('state',{})) for k,v in exact.items() if isinstance(v,dict) and 'param_groups' in v},
             sha256=digest,obs_format=exact['obs_format'])
assert summary['net']>0 and summary['ema']>0 and summary['adam']>0 and summary['muon']>0 and summary['obs_format']==30
save(work/'checkpoint-file.json',summary)
del exact
course="""
assert handoff.count(old)==1;handoff=handoff.replace(old,new).encode()
options=dict(boot=before['boot'],prior=before['entry'],prior_pid=before['pid'],observer=before['observer'],cfg_sha=before['cfg_hash'],
             target=staged['root'],bundle=manifest['bundle'],dll_sha=next(v for k,v in manifest['files'].items() if k.endswith('/Sts2Headless.dll')),
             handoff_sha=hashlib.sha256(handoff).hexdigest(),obs_sha=sha(d.parent/'per-rank-audit.py'))
body=r"""
from pathlib import Path
import fcntl,hashlib,json,os,shlex,sys,time,subprocess
b=Path('/content/sv_rl');rt=Path(target);w=rt.parent;r=b/'runs/forestcraft'
def load(p):return json.loads(p.read_text())
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def store(p,v):
 t=p.with_suffix('.new');t.write_text(json.dumps(v));os.replace(t,p)
assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==boot and Path('/proc/self/cgroup').read_text().strip()=='0::/'
assert os.getpriority(os.PRIO_PROCESS,0)==0 and load(w/'staged.json')['bundle']==bundle
lock=(w/'enqueue-primary.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX)
intent=w/'learner-enqueued.json'
if intent.exists():
 old=load(intent);p=Path('/proc')/str(old['successor'])/'cmdline'
 assert p.is_file() and (os.fsencode(old['entry']) in p.read_bytes().split(bytes(1)) or os.fsencode(w/'forestcraft-job.sh') in p.read_bytes().split(bytes(1)))
 print(json.dumps(old));sys.exit()
pid=int((b/'forestcraft-job.pid').read_text());p=Path('/proc')/str(pid)
assert pid==prior_pid and os.getpgid(pid)==pid and not (w/'learner-switch.json').is_file()
args=[os.fsdecode(s) for s in (p/'cmdline').read_bytes().split(bytes(1)) if s]
startup=Path(args[args.index('--config')+1])
assert prior in args and observer in args and sha(Path(observer))==obs_sha and sha(startup)==cfg_sha
assert str(startup)==str(b/'memory-update/train-config.json') and not load(r/'archetypes_state.json')['mastered']
cfg=load(r/'config.json')
assert (cfg['obs_format'] if 'obs_format' in cfg else 30)==30 and cfg['actors']==2 and cfg['envs_per_actor']==8 and (cfg['batch_steps'],cfg['minibatch'],cfg['grad_accum'],cfg['epochs'])==(16384,1024,2,3)
entry=rt/'game-v0.114.0/python/train_defect.py'
assert sha(entry)==sha(Path(prior)) and sha(rt/'game-v0.114.0/engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll')==dll_sha
env=dict(os.fsdecode(v).split('=',1) for v in (p/'environ').read_bytes().split(bytes(1)) if b'=' in v)
assert not env.get('STS2_DLL') and env['DOTNET_EnableWriteXorExecute']=='0'
env['STS2_GAME_DIR']=str(rt/'game-v0.114.0/game/v0.114.0')
audit=w/'ppo-audit.py';audit.write_bytes(Path(observer).read_bytes());assert sha(audit)==obs_sha
args[0]=os.readlink(p/'exe');args[args.index(prior)]=str(entry);args[args.index(observer)]=str(audit)
payload=sys.stdin.buffer.read();assert hashlib.sha256(payload).hexdigest()==handoff_sha
helper=w/'learner-handoff.py';helper.write_bytes(payload)
job=w/'forestcraft-job.sh'
job.write_text('set -euo pipefail\ncd /content/sv_rl\nexec 8>'+shlex.quote(str(w/'primary-handoff.lock'))+'\nflock -n 8 || exit 1\n'
 +shlex.join([args[0],'-u',str(helper),str(pid)])+'\nexec 9>forestcraft-job.lock\nflock 9\necho $$ >forestcraft-job.pid\n'
 +'exec '+shlex.join(args)+' >>runs/forestcraft/train.log 2>&1\n')
with (w/'learner-handoff.log').open('ab') as log:
 successor=subprocess.Popen(['bash',str(job)],env=env,cwd=b,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
record=dict(previous=pid,successor=successor.pid,entry=str(entry),cfg_sha256=cfg_sha,observer=str(audit),revision=bundle,started=time.time())
store(intent,record);print(json.dumps(record))
"""
code='\n'.join(k+'='+repr(v) for k,v in options.items())+'\n'+body
value=json.loads(remote('sv-elf',code,handoff,timeout=45))
save(out/'enqueued.json',value);print('queued committed handoff',value['previous'],value['successor'],flush=True)
state_code=r"""
from pathlib import Path
import json,os,time
b=Path('/content/sv_rl');r=b/'runs/forestcraft';w=Path(target).parent
def doc(p):return json.loads(p.read_text()) if p.exists() else {}
p=int((b/'forestcraft-job.pid').read_text());proc=Path('/proc')/str(p);args=(proc/'cmdline').read_bytes().split(bytes(1)) if (proc/'cmdline').exists() else []
print(json.dumps(dict(pid=p,native=os.fsencode(entry) in args,live=bool(args),sw=doc(w/'learner-switch.json'),snap=doc(w/'checkpoint-file.json'),loaded=doc(w/'loaded-checkpoint.json'),course=doc(w/'course-at-handoff.json'),status=doc(r/'status.json'),recent_exam=doc(r/'eval_progress.json'))))
"""
state=lambda:json.loads(remote('sv-elf','target='+repr(staged['root'])+'\nentry='+repr(value['entry'])+'\n'+state_code,timeout=38))
end=time.monotonic()+2800
while time.monotonic()<end:
 try:now=state()
 except (OSError,RuntimeError,subprocess.SubprocessError,ValueError):time.sleep(10);continue
 assert now['live'] and not now['status'].get('mastered')
 if now['sw'] and now['loaded'] and now['native'] and now['pid']==value['successor'] and now['status']['version']>now['sw']['version']:
  break
 time.sleep(10)
else:raise RuntimeError('Native successor has not yet completed its first update')
sw=now['sw'];assert sw['release']==manifest['bundle'] and sw['sha256']==now['snap']['sha256'] and sw['epoch']==now['course']['epoch'] and sw['config_sha256']==before['cfg_hash']
assert all(now['loaded'][k] for k in ('model_equal','optimizer_state_equal','ema_equal','muon_equal')) and now['loaded']['version']==sw['version']
assert now['loaded']['muon_buffers']==now['snap']['muon']
for name,key in [('switch.json','sw'),('course-at-handoff.json','course'),('checkpoint-file.json','snap'),('loaded-checkpoint.json','loaded')]:save(out/name,now[key])
print('canonical learner committed after',sw['version'],'at',now['status']['version'],flush=True)
required=set(map(str,(0,1,100,101,300,301,500,501,502,600,601,700,701,800,801)))
requested=required.copy()
if edition=='final-room':
 requested=set(load(out/'topology.json')['ranks']);required=requested.copy()
 # The separate Windows machine is monitored through intake. Establish its participation
 # from the complete ten minutes immediately before the protected handoff.
 external={k for k in requested if 800<=int(k)<900}
 pre=[]
 with (run/'log.jsonl').open() as stream:
  for line in stream:
   if not line.endswith('\n'):continue
   entry=json.loads(line)
   if entry['version']>sw['version']:break
   pre.append((entry['version'],entry['time'],{k:entry['rank_lag'].get(k,[0])[0] for k in external}))
 assert pre[-1][0]==sw['version']
 since=pre[-1][1]-600
 bounds=[row for row in pre if row[1]>=since]
 assert bounds and pre[0][1]<since and bounds[-1][0]-bounds[0][0]+1==len(bounds)
 intake={k:sum(row[2][k] for row in bounds) for k in external}
 absent={k for k in external if not intake[k]}
 required-=absent
 save(out/'external-at-handoff.json',dict(start_time=since,end_time=pre[-1][1],first_version=bounds[0][0],last_version=pre[-1][0],
      preceding_received=intake,latest_pre_handoff={k:next(((v,t,n[k]) for v,t,n in reversed(pre) if n[k]),None) for k in external},
      pending=sorted(absent),required_serving_ranks=sorted(required,key=int)))
registered={};cut=sw['version']
local_cut=None;exam_proof=None;native_proof=None;rank_proof=None;end=time.monotonic()+1900
while time.monotonic()<end and not (native_proof and exam_proof and rank_proof):
 try:
  actual=fleet.inspect('sv-elf');native_state=native(cut+1);cur=state()
  assert actual['pid']==value['successor'] and actual['entry']==value['entry'] and actual['cfg_hash']==before['cfg_hash']
  count=sum(v['total'] for v in actual['paths'] if v['mapped'] and v['sha256']==options['dll_sha'])
  if count>=16 and native_proof is None:native_proof=actual;local_cut=native_state['version']
  if count==20 and cur['recent_exam'].get('version',-1)>=cut:exam_proof=dict(native=actual,exam=cur['recent_exam'])
  if local_cut is not None and rank_proof is None:
   with (run/'log.jsonl').open('rb') as f:
    offset=max(0,(run/'log.jsonl').stat().st_size-10_000_000);f.seek(offset)
    if offset:f.readline()
    small={a['version']:a for line in f if line.endswith(b'\n') for a in [json.loads(line)] if a['version']>=local_cut}
   for rec in native_state['records']:
    if rec['version']<=local_cut:continue
    if rec['epochs']<1 or rec['skipped']:continue
    roles=rec['ranks']
    v=rec['version']
    if v not in small or v-1 not in small:continue
    official=small[v]
    assert official['total_steps']==rec['steps'] and small[v]['total_steps']-small[v-1]['total_steps']==rec['rows']==sum(x[0] for x in roles.values()) and official['epochs']==rec['epochs'] and official['nan_skipped']==0 and official['remote_used']==sum(x[0] for k,x in roles.items() if int(k)>=100)
    for rank in requested.intersection(roles):
     used,low,high=roles[rank]
     if used>0 and low>local_cut:registered.setdefault(rank,dict(version=v,used=used,min_policy=low,max_policy=high))
    if required.issubset(registered):
     rank_proof=dict(commit=rec,cutoff=local_cut,first_qualified_by_rank=registered,pending_external_ranks=sorted(requested-set(registered)),required_serving_ranks=sorted(required,key=int),official_remote_used=official['remote_used']);break
 except (OSError,RuntimeError,subprocess.SubprocessError,ValueError):pass
 if not (native_proof and exam_proof and rank_proof):time.sleep(12)
assert native_proof and exam_proof and rank_proof,'Remaining live role or optimizer proof'
save(out/'primary-native.json',native_proof);save(out/'evaluator-native.json',exam_proof);save(out/'primary-ppo.json',rank_proof)
print('validated primary, evaluator and serving ranks',rank_proof['commit']['version'],flush=True)
