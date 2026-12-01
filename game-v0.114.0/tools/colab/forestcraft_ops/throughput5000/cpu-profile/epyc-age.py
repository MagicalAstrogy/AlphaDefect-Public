"""Compare process age, native memory footprint and scheduler pressure on the two serving EPYC nodes."""
import concurrent.futures,json,sys,time
from pathlib import Path
d=Path(__file__).resolve().parent;c=d.parents[1]
sys.path.insert(0,str(c/'ritsu-06161'));from stage import remote,root,save
out=root/'python/runs/forestcraft_colab/performance_5000/cpu-collectors'
def visit(n):
 script=r"""
from pathlib import Path
import collections,json,os,psutil,statistics,time
b=Path('/content/sv_rl');p=psutil.Process(int((b/'collector.pid').read_text()));start=time.monotonic()
def snapshot():
 result={};now=time.monotonic()
 for q in p.children(recursive=True):
  try:
   a=q.cmdline();kind='game' if q.name()=='dotnet' and 'serve' in a else 'policy' if any('spawn_main' in x for x in a) else 'other'
   info=q.memory_full_info();cpu=q.cpu_times();result[q.pid]=dict(kind=kind,cpu=cpu.user+cpu.system,rss=info.rss,uss=info.uss,swap=getattr(info,'swap',0),nice=q.nice(),age=time.time()-q.create_time())
  except (psutil.NoSuchProcess,ProcessLookupError,PermissionError):continue
 return now,result,psutil.cpu_times()._asdict()
left,rs,st=snapshot();time.sleep(25);right,rr,ss=snapshot()
groups={}
for k in ('game','policy','other'):
 rows={pid:q for pid,q in rr.items() if q['kind']==k and pid in rs}
 if not rows:continue
 groups[k]=dict(processes=len(rows),median_age_s=statistics.median(x['age'] for x in rows.values()),
  core_seconds_per_second=sum(x['cpu']-rs[pid]['cpu'] for pid,x in rows.items())/(right-left),
  rss_median_mib=statistics.median(x['rss']/(1<<20) for x in rows.values()),private_total_gib=sum(x['uss'] for x in rows.values())/(1<<30),
  private_median_mib=statistics.median(x['uss']/(1<<20) for x in rows.values()),swap_total_gib=sum(x['swap'] for x in rows.values())/(1<<30),
  niceness=sorted({x['nice'] for x in rows.values()}))
m=psutil.virtual_memory();swap=psutil.swap_memory();cpu_delta={k:ss[k]-st[k] for k in ss}
cpu=list(map(float,[line.partition(':')[2].strip() for line in Path('/proc/cpuinfo').read_text().splitlines() if line.startswith('cpu MHz')]))
native_all=0
for q in psutil.process_iter(['name','cmdline']):
 try:
  if q.info['name']=='dotnet' and 'serve' in (q.info['cmdline'] or []):native_all+=1
 except psutil.NoSuchProcess:pass
print(json.dumps(dict(pid=p.pid,date=time.time(),collector_age=time.time()-p.create_time(),collector_nice=p.nice(),groups=groups,
 total_native_servers=native_all,available_gib=m.available/(1<<30),swap_used_gib=swap.used/(1<<30),
 pressure={k:Path('/proc/pressure',k).read_text().splitlines()[0] for k in ('cpu','memory','io') if Path('/proc/pressure',k).is_file()},
 cpu_time_delta=cpu_delta,mean_reported_mhz=statistics.mean(cpu) if cpu else None)))
"""
 return n,json.loads(remote(n,script,timeout=60))
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:pair=dict(pool.map(visit,['sv-elf-cpu','sv-elf-cpu3']))
save(out/'matched-epyc-age.json',pair)
for k,v in pair.items():print(k,v['groups']['game'],v['groups']['policy'],v['available_gib'],v['total_native_servers'],flush=True)
