"""Measure ownership of the sampling host's memory without interrupting the native worlds."""
import json,sys,time
from pathlib import Path
here=Path(__file__).resolve().parent;t=here.parent;c=t.parent
sys.path.insert(0,str(c/'ritsu-06161'));from stage import remote,root,save
out=root/'python/runs/forestcraft_colab/performance_5000/aws-memory';out.mkdir(exist_ok=True)
code="""
from pathlib import Path
import json,os,subprocess,sys,time
if sys.prefix!='/content/sv_rl/.venv':
 os.execv('/content/sv_rl/.venv/bin/python',['/content/sv_rl/.venv/bin/python',*sys.orig_argv[1:]])
import psutil
unit='forestcraft-aws-collector.service'
pid=int(subprocess.check_output(['systemctl','show',unit,'-p','MainPID','--value']))
boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip()
assert boot=='15eee460-f014-4ada-8aa8-6561dd7e8d23'
parent=psutil.Process(pid);procs=parent.children(recursive=True)
eng=[p for p in procs if any(a.endswith('Sts2Headless.dll') for a in p.cmdline())]
def mem(p):
 d={k:int(v.strip().split()[0]) for l in (Path('/proc')/str(p.pid)/'status').read_text().splitlines() if ':' in l for k,v in [l.split(':',1)] if k in ('VmRSS','VmHWM','RssAnon','VmSwap')}
 return dict(pid=p.pid,**d)
args=parent.cmdline();entry=Path(next(a for a in args if a.endswith('remote_actors.py')));project=entry.parents[2];work=Path(parent.cwd())
def val(k):return args[args.index(k)+1] if k in args else None
cfg=Path(val('--config'));env=parent.environ();cache=env.get('STS2_ACTOR_ENGINE_RECYCLE_MIB','0')
import hashlib
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
mm=psutil.virtual_memory();cg=Path('/sys/fs/cgroup')/subprocess.check_output(['systemctl','show',unit,'-p','ControlGroup','--value'],text=True).strip().lstrip('/')
print(json.dumps(dict(boot=boot,pid=pid,time=time.time(),uptime_s=time.time()-parent.create_time(),available_mib=mm.available>>20,total_mib=mm.total>>20,
    swap=psutil.swap_memory()._asdict(),engines=[mem(p) for p in eng],other_children=[mem(p) for p in procs if p not in eng],
    driver=mem(parent),parent_cap=cache,source_support='STS2_ACTOR_ENGINE_RECYCLE_MIB' in (project/'python/sts2rl/actor.py').read_text(),
    env_support='_recycle_before_reset' in (project/'python/sts2env/env.py').read_text(),
    cfg=sha(cfg),actor_sha=sha(project/'python/sts2rl/actor.py'),env_sha=sha(project/'python/sts2env/env.py'),
    world_spec={k:val('--'+k) for k in ('actors','envs','rank0','device','actor-threads')},project=str(project),cwd=str(work),
    cg_current=int((cg/'memory.current').read_text()),cg_events=(cg/'memory.events').read_text(),psi=Path('/proc/pressure/memory').read_text(),
    tmpfs_mib={str(p):psutil.disk_usage(str(p)).used>>20 for p in [Path('/dev/shm'),Path('/tmp')]})))
"""
def observe(name):
    d=json.loads(remote('aws',code,timeout=18));save(here/(name+'.json'),d);save(out/(name+'.json'),d)
    print(d['pid'],d['available_mib'],d['parent_cap'],d['source_support'],d['env_support'],len(d['engines']),
          'native anon MiB',sum(p['RssAnon'] for p in d['engines'])//1024,'largest',max(p['RssAnon'] for p in d['engines'])//1024,d['cg_events'])
    return d
if __name__=='__main__':observe(sys.argv[1])
