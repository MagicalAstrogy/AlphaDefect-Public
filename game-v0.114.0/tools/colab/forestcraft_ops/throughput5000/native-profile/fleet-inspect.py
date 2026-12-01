"""Read the actual process, engine and mod paths before a rolling Linux update."""
import concurrent.futures
import hashlib
import json
import sys
from pathlib import Path
w=Path(__file__).resolve().parent;c=w.parents[1]
sys.path.insert(0,str(c/'ritsu-06161'))
from stage import remote,root,save
nodes=('sv-elf','sv-elf-cpu','sv-elf-cpu3','gce','aws','sv-elf-gpu1')
def inspect(node):
    text=r"""
import hashlib,json,os,subprocess,sys,time
from pathlib import Path
b=Path('/content/sv_rl');primary=node=='sv-elf'
f=b/('forestcraft-job.pid' if primary else 'collector.pid');pid=(int(subprocess.check_output(['systemctl','show','forestcraft-'+node+'-collector','-p','MainPID','--value'])) if node in ('gce','aws') else int(f.read_text()));pp=Path('/proc')/str(pid)
def argv(p):return [os.fsdecode(v) for v in (p/'cmdline').read_bytes().split(bytes(1)) if v]
def envs(p):return dict(os.fsdecode(v).split('=',1) for v in (p/'environ').read_bytes().split(bytes(1)) if b'=' in v)
args=argv(pp);cwd=Path(os.readlink(pp/'cwd'))
entry=str((cwd/next(a for a in args if a.endswith('/train_defect.py') or a.endswith('/remote_actors.py'))).resolve())
cfg=(cwd/args[args.index('--config')+1]).resolve()
env=envs(pp);engines=[]
for child in Path('/proc').glob('[0-9]*'):
 try:
  if (child/'comm').read_text().strip()!='dotnet':continue
  a=argv(child)
  if 'serve' not in a:continue
  q=int(child.name)
  while q>1 and q!=pid:
   q=int((Path('/proc')/str(q)/'stat').read_text().rsplit(') ',1)[1].split()[1])
  if q!=pid:continue
  dll=(Path(os.readlink(child/'cwd'))/next(n for n in a if n.endswith('Sts2Headless.dll'))).resolve()
  game=Path(envs(child)['STS2_GAME_DIR'])
  library=game/'mods/STS2-RitsuLib/compat/0.114.0/STS2-RitsuLib.Runtime.dll'
  maps=(child/'maps').read_text().splitlines()
  matched=all(any(line.endswith(' '+str(file)) and line.split()[4]==str(file.stat().st_ino) for line in maps) for file in (library,dll))
  engines.append((str(dll),str(game),matched))
 except (ProcessLookupError,PermissionError,FileNotFoundError):pass
sets=set(engines);paths=[]
for dll,game,mapped in sets:
 paths.append(dict(dll=dll,game=game,mapped=mapped,total=engines.count((dll,game,mapped)),sha256=hashlib.sha256(Path(dll).read_bytes()).hexdigest()))
print(json.dumps(dict(node=node,time=time.time(),pid=pid,group=os.getpgid(pid),boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),entry=entry,
 cfg=str(cfg),cfg_hash=hashlib.sha256(cfg.read_bytes()).hexdigest(),override=env.get('STS2_DLL'),revision=(b/'.forestcraft-weight-revision').read_text().strip() if (b/'.forestcraft-weight-revision').exists() else None,
 paths=paths,ranks=[args[args.index('--'+k)+1] for k in ('rank0','actors','envs','device')] if not primary else None,
 observer=next((a for a in args if a.endswith('/ppo-audit.py')),None),cwd=str(cwd),cgroup=(pp/'cgroup').read_text().strip())))
"""
    info=json.loads(remote(node,'node='+repr(node)+'\n'+text,timeout=45))
    assert all(e['mapped'] for e in info['paths']) and info['paths']
    return info
if __name__=='__main__':
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        data=list(pool.map(inspect,nodes))
    save(w/'fleet-before.json',data)
    print([(x['node'],x['entry'],x['paths'][0]['total'],x['paths'][0]['sha256'][:10]) for x in data])
