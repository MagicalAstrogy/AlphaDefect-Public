import json,os,time,psutil,subprocess
from pathlib import Path
b=Path('/content/sv_rl');r=b/'runs/forestcraft';st=json.loads((r/'status.json').read_text())
load={name:Path('/proc/pressure',name).read_text().splitlines() for name in ['memory','io','cpu']}
procs=[]
for p in psutil.process_iter(['pid','name','ppid','status']):
 try:
  if p.info['name'] in ('sshd','sshd-session','sshd-auth','ssh') or p.pid==st['pid']:
   procs.append([p.pid,p.ppid(),p.status(),Path('/proc',str(p.pid),'wchan').read_text().strip(),int(time.time()-p.create_time())])
 except (OSError,psutil.Error):pass
gpu=subprocess.run(['nvidia-smi','--query-compute-apps=pid,used_gpu_memory','--format=csv,noheader,nounits'],capture_output=True,timeout=12)
q=dict(time=time.time(),boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),pid=st['pid'],version=st['version'],steps=st['total_steps'],load=os.getloadavg(),memory_available=psutil.virtual_memory().available/2**30,pressure=load,processes=procs[-40:],gpu=gpu.stdout.decode().splitlines())
print('FOREST_ACCESS '+json.dumps(q))
