"""Inspect each serving engine's private memory and process age without pausing the process."""
import concurrent.futures,json,sys,time
from pathlib import Path
d=Path(__file__).resolve().parent;c=d.parents[1]
sys.path.insert(0,str(c/'ritsu-06161'));from stage import remote,root,save
nodes=['sv-elf','sv-elf-cpu','sv-elf-cpu3','gce','aws','sv-elf-gpu1']
def sample(node):
 script=r"""
import json,os,time,statistics,subprocess
from pathlib import Path
b=Path('/content/sv_rl')
if node in ('gce','aws'):pid=int(subprocess.check_output(['systemctl','show','forestcraft-'+node+'-collector','-p','MainPID','--value']))
else:pid=int((b/('forestcraft-job.pid' if node=='sv-elf' else 'collector.pid')).read_text())
def values(p):
 return {k:int(v.split()[0]) for l in p.read_text().splitlines() if ':' in l for k,v in [l.split(':',1)] if v.strip().split() and v.strip().split()[0].isdigit()}
up=float(Path('/proc/uptime').read_text().split()[0]);hz=os.sysconf('SC_CLK_TCK');engines=[];total=0
for pp in Path('/proc').glob('[0-9]*'):
 try:
  if (pp/'comm').read_text().strip()!='dotnet' or b'serve' not in (pp/'cmdline').read_bytes().split(bytes(1)):continue
  parent=int(pp.name);st=(pp/'stat').read_text().rsplit(') ',1)[1].split();total+=1
  while parent>1 and parent!=pid:parent=int(Path('/proc',str(parent),'stat').read_text().rsplit(') ',1)[1].split()[1])
  if parent!=pid:continue
  m=values(pp/'smaps_rollup');dll=next(os.fsdecode(x) for x in (pp/'cmdline').read_bytes().split(bytes(1)) if x.endswith(b'Sts2Headless.dll'));engines.append(dict(dll=dll,pid=int(pp.name),age_s=up-int(st[19])/hz,private_mib=(m.get('Private_Clean',0)+m.get('Private_Dirty',0))/1024,
        anon_mib=m.get('Anonymous',0)/1024,swap_mib=m.get('Swap',0)/1024,rss_mib=m.get('Rss',0)/1024))
 except (OSError,ValueError,IndexError):pass
m=values(Path('/proc/meminfo'));assert engines
print(json.dumps(dict(node=node,boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),pid=pid,total_native_servers=total,engines=engines,observed=time.time(),available_gib=m['MemAvailable']/(1<<20),
 ram_gib=m['MemTotal']/(1<<20),swap_used_gib=(m['SwapTotal']-m['SwapFree'])/(1<<20),psi={k:Path('/proc/pressure',k).read_text().splitlines()[0] for k in ('cpu','memory','io') if Path('/proc/pressure',k).is_file()},
 median_age_s=statistics.median(x['age_s'] for x in engines),median_private_mib=statistics.median(x['private_mib'] for x in engines))))
"""
 return node,json.loads(remote(node,"node="+repr(node)+"\n"+script,timeout=48))
out=root/'python/runs/forestcraft_colab/performance_5000/cpu-collectors'
if __name__=='__main__':
 with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:result=dict(pool.map(sample,nodes))
 save(out/'fleet-native-memory.json',result)
 for n,x in result.items():print(n,len(x['engines']),round(x['median_age_s']/3600,2),round(x['median_private_mib']),round(x['available_gib'],1),x['psi'].get('memory'),flush=True)
