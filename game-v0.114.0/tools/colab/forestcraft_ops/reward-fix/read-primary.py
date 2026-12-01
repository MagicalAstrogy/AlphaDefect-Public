import json,time
from pathlib import Path
b=Path('/content/sv_rl');r=b/'runs/forestcraft';i=int((b/'forestcraft-job.pid').read_text());p=Path('/proc')/str(i);s=json.loads((r/'status.json').read_text());w=b/'reward-fix/staged.json'
print(json.dumps({'pid':i,'live':p.is_dir() and any(a.endswith(b'/train_defect.py') for a in (p/'cmdline').read_bytes().split(bytes(1))),'age':round(time.time()-s['time']),'version':s['version'],'steps':s['total_steps'],'gpu_staging_done':w.is_file(),'error':(r/'eval_error.txt').is_file()}))
