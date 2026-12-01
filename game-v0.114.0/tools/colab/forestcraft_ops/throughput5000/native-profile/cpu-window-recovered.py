"""Measure the changed CPU collector against the same EPYC CPU reference in adjacent complete windows."""
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path
w=Path(__file__).resolve().parent;sys.path.insert(0,str(w.parent/'hardware'))
from window import analyze,native,run,save
from compare import load
out=run/'performance_5000/native-profile';ev=out/'rolling/sv-elf-cpu3/apply-accepted.json'
def read(p):return json.loads(p.read_text())
while not ev.is_file():time.sleep(15)
bound=read(out/'transport-incident.json')['new_cutoff'];label='listener-epyc-stable';ranks=['300','301']
all_sources=['0','1','100','101','300','301','500','501','502','600','601','700','701','800','801']
while True:
 try:msg=analyze(label,all_sources,bound,600,['200','201'])
 except (RuntimeError,OSError,subprocess.SubprocessError,ValueError) as e:
  print('Retrying CPU measurement transport',type(e).__name__,flush=True);time.sleep(20);continue
 print(msg,flush=True)
 if msg.startswith('COMPLETE'):break
 time.sleep(27)
a,b=[load(s) for s in ('engine-paired-b',label)]
assert a['config']==b['config'] and a['entry']==b['entry'] and set(a['assignments'])==set(b['assignments']) and a['rate_cu_per_hour']==b['rate_cu_per_hour']
def summarize(x):
 target=sum(x['rank_sps'][k] for k in ranks);reference=sum(x['rank_sps'][k] for k in ('100','101'))
 return dict(versions=x['versions'],seconds=x['seconds'],committed=x['committed'],cluster_sps=x['sps'],cpu3_sps=target,cpu1_sps=reference,
        ratio=target/reference,rate=x['rate_cu_per_hour'],cpu3_cpu=x['collector_cpu'].get('sv-elf-cpu3'),cpu1_cpu=x['collector_cpu'].get('sv-elf-cpu'),
        windows=x['windows_states'],eval_overlap=x['recorded_native_exam_overlap_seconds'],wait_share=x['collect_share'],stale=x['stale_share'])
lo,hi=map(summarize,(a,b))
res=dict(excluded_versions=[2514,2515,2516],before=lo,after=hi,ratio_change=hi['ratio']/lo['ratio']-1,cluster_delta=hi['cluster_sps']-lo['cluster_sps'],changed_node='sv-elf-cpu3',
         compared_node='sv-elf-cpu',other_gpu_engine_assignment='paired-b on 700/701 in both windows')
save(out/'cpu-canary-comparison.json',res);print(res,flush=True)
