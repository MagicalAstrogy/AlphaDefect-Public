"""Count actual CPU time used by the game and policy processes on each existing Linux collector."""
import concurrent.futures
import json
import sys
from pathlib import Path
d=Path(__file__).resolve().parent;c=d.parents[1]
sys.path.insert(0,str(c/'ritsu-06161'));from stage import remote,root,save
nodes=('sv-elf-cpu','sv-elf-cpu3','gce','aws','sv-elf-gpu1')
report=root/'python/runs/forestcraft_colab/performance_5000/cpu-collectors';report.mkdir(exist_ok=True)
def sample(node):
    cfg='node='+repr(node)+'\n'
    script=r"""
import collections,json,os,subprocess,time
from pathlib import Path
b=Path('/content/sv_rl');f=b/'collector.pid'
p=int(subprocess.check_output(['systemctl','show','forestcraft-'+node+'-collector','-p','MainPID','--value'])) if node in ('gce','aws') else int(f.read_text())
def cmd(pid):return [os.fsdecode(n) for n in Path('/proc',str(pid),'cmdline').read_bytes().split(bytes(1)) if n]
args=cmd(p);assert any(a.endswith('/remote_actors.py') for a in args)
fields=Path('/proc/cpuinfo').read_text().splitlines()
model=next(x.split(':',1)[1].strip() for x in fields if x.startswith('model name'))
flags=next((x.split(':',1)[1].split() for x in fields if x.startswith('flags')),[])
clk=os.sysconf('SC_CLK_TCK')
def take():
 members={};st={}
 for f in Path('/proc').glob('[0-9]*/stat'):
  try:
   raw=f.read_text().rsplit(') ',1)[-1].split();st[int(f.parent.name)]=(int(raw[1]),int(raw[11])+int(raw[12]),int(raw[19]))
  except (OSError,ValueError,IndexError):pass
 for pid,(parent,used,start) in st.items():
  current=pid
  while current in st and current>1 and current!=p:current=st[current][0]
  if current!=p:continue
  try:a=cmd(pid)
  except OSError:continue
  if any(s.endswith('/Sts2Headless.dll') for s in a) and 'serve' in a:k='native_game'
  elif pid==p:k='bridge_parent'
  elif any('spawn_main' in v for v in a):k='policy_actor'
  else:k='other_children'
  members[(pid,start)]=(k,used)
 cpu=list(map(int,Path('/proc/stat').read_text().splitlines()[0].split()[1:9]));idle=cpu[3]+cpu[4]
 return members,sum(cpu),idle
initial=time.monotonic();sets=set();total=collections.Counter();samples=[];before,all_before,idle_before=take();last=time.monotonic()
for _ in range(6):
 time.sleep(20);after,all_now,idle_now=take();now=time.monotonic();row=collections.Counter()
 for identity,(kind,used) in after.items():
  if identity in before:row[kind]+=(used-before[identity][1])/clk
 elapsed=now-last;total.update(row)
 samples.append(dict(seconds=elapsed,busy_cores={k:v/elapsed for k,v in row.items()},actual_sizes=dict(collections.Counter(k for k,_ in after.values())),
                     machine_util=(1-(idle_now-idle_before)/max(1,all_now-all_before))*100,topology_changed=set(before)!=set(after)))
 before,all_before,idle_before,last=after,all_now,idle_now,now
wall=sum(s['seconds'] for s in samples)
values=dict(node=node,primary_pid=p,cpus=os.cpu_count(),affinity=len(os.sched_getaffinity(0)),model=model,flags=[x for x in flags if x in ('avx2','avx512f','avx512_bf16','amx_bf16','amx_tile','avx_vnni','avx512_vnni')],
 measured_seconds=wall,busy_cores={k:v/wall for k,v in total.items()},samples=samples,
 selected={k:args[args.index('--'+k)+1] for k in ('rank0','actors','envs','actor-threads','device')})
print(json.dumps(values))
"""
    result=json.loads(remote(node,cfg+script,timeout=170));save(report/(node+'.json'),result)
    return node,result
with concurrent.futures.ThreadPoolExecutor(max_workers=len(nodes)) as pool:
    jobs={pool.submit(sample,node):node for node in nodes}
    results={}
    for job in concurrent.futures.as_completed(jobs):
        try:
            k,x=job.result();results[k]=x
            print(k,x['model'],x['busy_cores'],flush=True)
        except Exception as e:
            print(jobs[job],type(e).__name__,str(e)[:200],flush=True)
if set(results)!=set(nodes):raise RuntimeError('One or more process census results are incomplete')
save(report/'summary.json',results)
