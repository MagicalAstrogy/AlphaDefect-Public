"""Exercise the actual stop/snapshot/restore procedure with disposable worker processes."""
import hashlib,json,os,subprocess,sys,tempfile,time
from pathlib import Path
d=Path(__file__).resolve().parent
with tempfile.TemporaryDirectory(prefix='handoff-test-',dir=d) as td:
 b=Path(td);w=b/'reward-fix';r=b/'runs/forestcraft';r.mkdir(parents=True);w.mkdir();(b/'memory-update').mkdir()
 cfg=b/'memory-update/train-config.json';cfg.write_text('{}')
 (w/'staged.json').write_text(json.dumps({'bundle':'test-only'}));(r/'archetypes_state.json').write_text(json.dumps({'phase':'frontier','epoch':0,'mastered':False}))
 (r/'eval_progress.json').write_text(json.dumps({'version':0,'done':0,'total':1}))
 (r/'eval.jsonl').write_text(json.dumps({'version':0})+'\n')
 trainer=b/'train_defect.py'
 trainer.write_text(r"""
from pathlib import Path
import os,signal,sys,time,json,torch
b=Path(__file__).parent;r=b/'runs/forestcraft'; v=0
signal.signal(signal.SIGTERM,lambda *_:sys.exit(0))
def ck(interrupted=False):
 tmp=r/'latest.pending'
 torch.save(dict(version=v,total_steps=v*64,opt={'state':v},ema={'p':torch.tensor([v])},obs_format=30,state={'p':torch.tensor([-1 if interrupted else v])}),tmp)
 os.replace(tmp,r/'latest.pt')
(r/'log.jsonl').write_text(json.dumps({'version':0,'total_steps':0})+'\n');ck()
try:
 while True:
  time.sleep(.16);v+=1
  with (r/'log.jsonl').open('a') as f:f.write(json.dumps({'version':v,'total_steps':64*v})+'\n')
  if v%5==0:ck()
finally:ck(True)
""")
 env={**os.environ,'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'}
 old=subprocess.Popen([sys.executable,str(trainer),'--config',str(cfg)],env=env,stdout=subprocess.DEVNULL)
 try:
  (b/'forestcraft-job.pid').write_text(str(old.pid))
  deadline=time.monotonic()+20
  while not (r/'latest.pt').exists():
   if time.monotonic()>deadline:raise TimeoutError('test learner startup')
   time.sleep(.05)
  helper=(d/'learner-handoff.py').read_text().replace("b=Path('/content/sv_rl')",'b=Path('+repr(td)+')')
  helper=helper.replace("Path('/proc/self/cgroup').read_text().strip()=='0::/'",'True')
  (w/'check.py').write_text(helper)
  sw=subprocess.Popen([sys.executable,str(w/'check.py'),str(old.pid)],env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
  time.sleep(2.1)
  assert old.poll() is None and not (w/'last-before-rewards.pt').exists(), 'Evaluator still running at first checkpoint'
  tmp=r/'eval_progress.new';tmp.write_text(json.dumps({'version':0,'done':1,'total':1}));tmp.replace(r/'eval_progress.json')
  report=sw.communicate(timeout=30)[0]
  assert sw.returncode==0,report
  old.wait(timeout=5)
  m=json.loads((w/'learner-switch.json').read_text())
  assert m['version']>=5 and m['version']%5==0
  assert m['sha256']==hashlib.sha256((r/'latest.pt').read_bytes()).hexdigest()
  assert (w/'last-interrupted.pt').exists()
  import torch
  ck=torch.load(r/'latest.pt',weights_only=False)
  assert ck['state']['p'].item()==ck['version']==m['version'] and ck['opt']['state']==ck['ema']['p'].item()
  (d/'handoff-test.json').write_text(json.dumps({'isolated':True,'checkpoint_version':m['version'],'checkpoint_sha256':m['sha256'],'waited_for_eval':True,'restored_committed_optimizer_and_ema':True},indent=2))
  print(report.strip(),'test data only',flush=True)
 finally:
  if old.poll() is None:
   old.send_signal(18);old.terminate();old.wait(timeout=10)
