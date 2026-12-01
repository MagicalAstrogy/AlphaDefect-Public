import json,os,subprocess,time
from pathlib import Path

PROJECT_ROOT = Path(
    os.environ.get("FORESTCRAFT_PROJECT_ROOT") or Path(__file__).resolve().parents[5]
).expanduser().resolve()

d=Path(__file__).resolve().parent;c=d.parents[1];repo=PROJECT_ROOT
out=repo/'python/runs/forestcraft_colab/performance_5000/native-identity';unit='forestcraft-weight-relay-disk.service'
def prop(k):return subprocess.check_output(['systemctl','--user','show',unit,'-p',k,'--value'],text=True).strip()
def capture():
 pid=int(prop('MainPID'));p=Path('/proc')/str(pid);args=(p/'cmdline').read_bytes().split(bytes(1));assert os.fsencode(c/'disk-relay/serve.py') in args
 root=Path('/sys/fs/cgroup')/prop('ControlGroup').lstrip('/')
 val=lambda k:(root/k).read_text().strip()
 return dict(pid=pid,memory_high=val('memory.high'),memory_max=val('memory.max'),current=int(val('memory.current')),peak=int(val('memory.peak')),memory_events=val('memory.events'),
             charge={l.split()[0]:int(l.split()[1]) for l in val('memory.stat').splitlines() if l.split()[0] in ('anon','file','sock','kernel','slab')},
             psi=val('memory.pressure'),wchan=(p/'wchan').read_text(),last_weight=(c/'disk-relay/active.log').read_text().splitlines()[-1],
             host_available_kb=int(next(l.split()[1] for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:'))),time=time.time())
p=out/'relay-pressure-recovery.json'
rec=json.loads(p.read_text()) if p.is_file() else dict(before=capture(),samples=[])
def save():
 t=p.with_suffix('.pending');t.write_text(json.dumps(rec,indent=2)+'\n');os.replace(t,p)
save();assert int(rec['before']['memory_high'])==192*2**20 and int(rec['before']['memory_max'])==320*2**20
if int(prop('MemoryHigh'))!=288*2**20:
 subprocess.run(['systemctl','--user','set-property','--runtime',unit,'MemoryHigh=288M'],check=True)
now=capture();assert now['pid']==rec['before']['pid'] and int(now['memory_high'])==288*2**20 and now['memory_max']==rec['before']['memory_max']
rec['after']=now;save();print('Changed soft throttle, same live relay PID and existing hard cap',now['pid'],flush=True)
for _ in range(45):
 v=capture();rec['samples'].append(v);save();print(v['last_weight'],v['current'],v['wchan'],flush=True);time.sleep(8)
