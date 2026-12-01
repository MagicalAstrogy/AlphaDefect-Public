"""Attribute board memory to this learner and its children on the existing G4."""
import json
import sys
from observe import here,m,g
def collect(label):
    current=m.current_learner()
    body=g.remote_program("""
import psutil
ticket=b/'runs/forestcraft/status.json';st=json.loads(ticket.read_text())
assert st['pid']==pid==int((b/'forestcraft-job.pid').read_text())
parent=psutil.Process(pid)
assert any(x.endswith('/train_defect.py') and stage in x for x in parent.cmdline())
rows=[]
for line in subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_gpu_memory','--format=csv,noheader,nounits'],text=True,timeout=12).splitlines():
 a,v=line.split(',');num=int(a)
 try:
  proc=psutil.Process(num);args=proc.cmdline();rel='learner' if num==pid else 'learner child' if any(par.pid==pid for par in proc.parents()) else 'other'
  module=next((k.rsplit('/',1)[-1] for k in args if k.endswith('.py')),proc.name())
 except psutil.Error:rel='outside namespace';module=None
 rows.append(dict(pid=num,role=rel,mib=int(v),entry=module))
board=subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total,memory.used','--format=csv,noheader,nounits'],text=True,timeout=12).strip()
print(json.dumps(dict(boot=boot,rows=rows,board=board,at=time.time(),version=st['version'],pid=pid)))
""",pid=current['pid'],stage=current['stage'])
    result=json.loads(m.remote(m.leader,body,timeout=70))
    for directory in (here,m.root/'python/runs/forestcraft_colab/performance_5000/checkpoint-io'):
        m.save(directory/('board-'+label+'.json'),result)
    print(result)
if __name__=='__main__':collect(sys.argv[1])
