"""Attempt the as-yet-untested low-cost T4 shape only after the production fleet measurement."""
import importlib.util,json,os,sys,time
from pathlib import Path
d=Path(__file__).resolve().parent;t=d.parent;c=t.parent
sys.path.insert(0,str(c/'ritsu-06161'));from stage import root,save
p=root/'python/runs/forestcraft_colab/performance_5000';post=p/'native-identity/throughput-comparison.json'
while not post.is_file():
 for n in ('identity-roll','identity-primary','identity-window'):
  if 'Traceback' in (t/f'cpu-profile/{n}.log').read_text():raise RuntimeError('Verify cumulative native update before an additional capacity trial')
 time.sleep(20)
result=json.loads(post.read_text());official=result['after'];rate=official['committed_per_second']
if rate>=5000:print('Current complete window already exceeds 5000; no capacity purchase.');sys.exit()
os.environ.update(FORESTCRAFT_TRIAL_GPU='T4',FORESTCRAFT_MEASURE_ASSIGNMENT='1')
spec=importlib.util.spec_from_file_location('hardware_study',t/'hardware-g4/study.py');study=importlib.util.module_from_spec(spec);spec.loader.exec_module(study)
inventory=study.inventory();assert 'sv-elf-gpu2' not in inventory['active_names'] and inventory['balance']>150
assert not (d/'allocation-attempts.jsonl').exists()
rationale=dict(committed_sps=rate,seconds=official['elapsed_s'],colab_cu_left=inventory['balance'],previous_cu_rate=inventory['rate_cu_per_hour'],
 prior_cpu_load=json.loads((p/'hardware/identity-fleet-overall.json').read_text())['window']['collectors'],
 gce_gpu_global=json.loads((t/'hardware/gcp-gpu-quota.json').read_text())['limits'],aws_gpu_regional=json.loads((t/'hardware/aws-gpu-quota.json').read_text())['limits'],
 trial='One T4 high-RAM request from the existing Colab account and CU budget. Attribution and hardware economics precede any replacement.')
save(p/'collector-t4/need-before-request.json',rationale)
try:study.driver()
except BaseException:
 owned=json.loads((c/'campaign-ownership.json').read_text())['colab']
 if study.name in owned:study.release('Isolated T4 trial stopped before valid calibration.')
 raise
if (study.out/'isolated-comparison.json').is_file():
 tested=json.loads((study.out/'isolated-comparison.json').read_text());ranks=official['contributions'];sec=official['elapsed_s']
 incumbent=min(sum(ranks[str(k+i)] for i in (0,1))/sec for k in (100,300))
 if tested['candidate_best_per_s']<=incumbent:
  print('GPU below the weaker existing CPU source on the isolated workload',tested['candidate_best_per_s'],incumbent,flush=True)
  study.release('Fixed-weights isolated production-size rollout rate was below both serving CPU collectors; no confirmed marginal supply.')
