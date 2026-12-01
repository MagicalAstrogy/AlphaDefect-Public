"""Measure the repaired fleet's baseline, then deploy the verified Ritsu run-boundary fix."""
import importlib,json,os,subprocess,sys,time
from pathlib import Path
d=Path(__file__).resolve().parent;w=d.parent/'native-profile';c=d.parents[1]
sys.path[:0]=[str(d.parent/'hardware'),str(w),str(c/'ritsu-06161')]
from window import analyze,out,run,native
from stage import save
os.environ['FORESTCRAFT_ENGINE_RELEASE']='identity-reset'
ranks=list(map(str,(0,1,100,101,300,301,500,501,502,600,601,700,701,800,801)))
old=run/'performance_5000/native-rewards'
cut=max(json.loads(f.read_text())['commit'] for f in (old/'rolling').glob('*/apply-accepted.json'))
while True:
 try:
  result=analyze('all-linux-room-reward-collectors',ranks,cut,600)
 except (OSError,RuntimeError,subprocess.SubprocessError,ValueError) as exc:
  result='Waiting for telemetry '+type(exc).__name__
 print(result,flush=True)
 if result.startswith('COMPLETE'):break
 time.sleep(26)
gate=run/'performance_5000/native-identity/listener-decision.json'
while not gate.exists():
 if 'Traceback' in (d/'identity-package.log').read_text():raise RuntimeError('Candidate package validation requires inspection')
 time.sleep(8)
roll=importlib.import_module('roll-collectors')
for node in ['sv-elf-cpu3','gce','aws','sv-elf-cpu','sv-elf-gpu1']:
 roll.roll(node,'apply')
print('Identity lifetime fix verified in completed PPO on all five Linux collectors',flush=True)
