import json,statistics,subprocess,sys,time
from pathlib import Path
d=Path(__file__).resolve().parent;sys.path.insert(0,str(d.parent/'hardware'))
from window import analyze,read,save,out,run
proof=run/'performance_5000/native-identity/primary-ppo.json'
while not proof.is_file():
 if 'Traceback' in (d/'identity-primary.log').read_text():raise RuntimeError('Inspect primary role verification')
 time.sleep(15)
expected=list(map(str,(0,1,100,101,300,301,500,501,502,600,601,700,701,800,801)))
relay=run/'performance_5000/weight-slow-clients/switch.json'
while not relay.exists():
 if 'Traceback' in (d.parent/'slow-weights/switch.log').read_text():raise RuntimeError('Inspect canonical relay qualification before measuring')
 time.sleep(10)
name='identity-fleet-overall';cut=max(read(proof)['commit']['version'],read(relay)['head']['version'])
while True:
 try:msg=analyze(name,expected,cut,600)
 except (RuntimeError,ValueError,OSError,subprocess.SubprocessError) as exc:msg='Waiting for '+type(exc).__name__
 print(msg,flush=True)
 if msg.startswith('COMPLETE'):break
 time.sleep(25)
def total(info):
 w=info['window'];return dict(first=w['start_version'],last=w['end_version'],elapsed_s=w['elapsed_s'],unique_steps=w['steps'],
  committed_per_second=w['steps']/w['elapsed_s'],wait=w['collect_wall_share'],ppo_share=w['ppo_wall_share'],peak_gpu_gib=w['gpu_peak_gib'],
  gpu=w['mean_gpu'],stale_incoming=w['stale_received_fraction'],contributions=info['confirmed_ppo_by_rank'])
a=total(read(out/'all-linux-room-reward-collectors.json'));b=total(read(out/(name+'.json')))
save(proof.parent/'throughput-comparison.json',dict(before=a,after=b,delta=b['committed_per_second']-a['committed_per_second'],
 note='The previous primary had long-running simulators. This transition also restarted actors and evaluator and restored reliable weight delivery, so its short-term difference alone cannot isolate the identity cleanup.'))
