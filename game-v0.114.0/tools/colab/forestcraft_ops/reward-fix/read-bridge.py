from pathlib import Path
import json,time,subprocess
b=Path('/content/sv_rl');r=b/'runs/forestcraft'
def tail(path,limit):
 with path.open('rb') as f:
  f.seek(max(0,path.stat().st_size-limit));return f.read().decode(errors='replace').splitlines()[-1]
row=json.loads(tail(r/'log.jsonl',120000));source=b/'upstream-weights/source.log'
print({k:row.get(k) for k in ['version','sps','remote_conns','remote_idle_s','rank_lag','t_collect','remote_used']},'age',round(time.time()-row['time']))
print('source',tail(source,800),int(time.time()-source.stat().st_mtime))
print([line.split()[:5] for line in subprocess.check_output(['ss','-nt'],text=True).splitlines() if ':47322' in line or ':47321' in line][:8])
