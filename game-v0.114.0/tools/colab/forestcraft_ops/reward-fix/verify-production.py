import concurrent.futures,json,subprocess,time
from pathlib import Path
from stage import nodes,meta as m,remote
from roll import latest,ranks,root,write
def probe(node):
 source='node='+repr(node)+'; revision='+repr(m['bundle'])+'; expected='+repr(m['files'])+'\n'+r"""
import hashlib,json,os,subprocess,time
from pathlib import Path
b=Path('/content/sv_rl');w=b/'reward-fix';stage=w/'release';primary=node=='sv-elf'
if primary:pid=int((b/'forestcraft-job.pid').read_text())
elif node in ('gce','aws'):pid=int(subprocess.check_output(['systemctl','show','forestcraft-'+node+'-collector','-p','MainPID','--value']))
else:pid=int((b/'collector.pid').read_text())
def args(i):return [os.fsdecode(x) for x in Path(f'/proc/{i}/cmdline').read_bytes().split(bytes(1)) if x]
a=args(pid);suffix='/train_defect.py' if primary else '/remote_actors.py'
entry=Path(next(x for x in a if x.endswith(suffix)))
assert entry.is_relative_to(stage),(node,entry)
procs=[]
for f in Path('/proc').glob('[0-9]*/cmdline'):
 try:
  if any(x.endswith(suffix) and ' ' not in x for x in args(f.parent.name)):procs.append(int(f.parent.name))
 except (FileNotFoundError,ProcessLookupError,PermissionError):pass
assert procs==[pid],(node,procs,pid)
desc={pid};q=[pid];engines=[]
while q:
 parent=q.pop()
 try:
  aa=args(parent)
  c=next((Path(x) for x in aa if x.endswith('/Sts2Headless.dll')),None)
  if c is not None:
   assert c.is_relative_to(stage),(node,c)
   st=c.stat()
   mappings=[line.split(maxsplit=5) for line in Path(f'/proc/{parent}/maps').read_text().splitlines() if line.endswith('/Sts2Headless.dll')]
   # Colab's overlay reports the loop device in maps and the overlay device in stat.
   proc_root=Path(f'/proc/{parent}/root')
   assert any(int(line[4])==st.st_ino and line[5]==str(c) and (proc_root/line[5].lstrip('/')).samefile(c) for line in mappings),(node,parent,'wrong mapped image')
   engines.append(parent)
 except FileNotFoundError:continue
 for task in Path(f'/proc/{parent}/task').glob('*/children'):
  try:kids=[int(x) for x in task.read_text().split()]
  except FileNotFoundError:continue
  for k in kids:
   if k not in desc:desc.add(k);q.append(k)
for n,h in expected.items():
 with (stage/n).open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==h,n
staged=json.loads((w/'staged.json').read_text());assert staged['bundle']==revision
cfg=json.loads(Path(a[a.index('--config')+1]).read_text());assert cfg['full_card_pool'] and cfg['nostalgic_cards'] and cfg['rolling_archetypes']
r=dict(pid=pid,entry=str(entry),mapped_engines=len(engines),verified_files=staged['files'],release=revision,
       nostalgic=cfg['nostalgic_cards'],full_pool=cfg['full_card_pool'],observed_at=time.time())
if primary:
 sw=json.loads((w/'learner-switch.json').read_text());assert sw['new_pid']==pid
 with (w/'last-before-rewards.pt').open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==sw['sha256']
 log=b/'runs/forestcraft/train.log';needle=f"从检查点继续：版本 {sw['version']}，"
 with log.open('rb') as f:
  f.seek(max(0,log.stat().st_size-4000000));lines=f.read().decode(errors='replace').splitlines()
 assert any(needle in line and str(sw['total_steps']) in line for line in lines),'Missing exact resume evidence'
 assert not (b/'runs/forestcraft/eval_error.txt').is_file()
 r.update(switch=sw,local_envs=cfg['actors']*cfg['envs_per_actor'],minibatch=cfg['minibatch'],grad_accum=cfg['grad_accum'],
          learner_compile=cfg['learner_compile'],save_every=cfg['save_every'],eval_nice=cfg['eval_nice'])
else:
 st=json.loads((b/'runs/collector/collector.json').read_text())
 assert st['connected'] and st['alive']==int(a[a.index('--actors')+1]) and st['restarts']==0 and '--weight-deltas' in a
 r.update(first_rank=int(a[a.index('--rank0')+1]),actors=st['actors'],envs_per_actor=st['envs'],sent=st['sent'],epoch=st['archetype_epoch'])
print(json.dumps(r))
"""
 return node,json.loads(remote(node,source,timeout=35))
if __name__=='__main__':
 with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:hosts=dict(ex.map(probe,nodes))
 assert hosts['sv-elf']['mapped_engines']>=16 and all(hosts[n]['mapped_engines']==10*count for n,(rank,count) in ranks.items())
 sw=hosts['sv-elf']['switch']
 expected={'0','1'}|{str(i) for rank,count in ranks.values() for i in range(rank,rank+count)}
 code="""import json
from pathlib import Path
p=Path('/content/sv_rl/runs/forestcraft/log.jsonl')
with p.open('rb') as f:
 offset=max(0,p.stat().st_size-1750000);f.seek(offset)
 if offset:f.readline()
 rows=[json.loads(line) for line in f if line.endswith(b'\\n')]
r=next((x for x in reversed(rows) if x['version']>boundary and x['remote_bad']==0 and set(x['rank_lag'])==expected and all(n[0]>n[1] for n in x['rank_lag'].values())),None)
assert r is not None,('No completed update with fresh data from all ranks yet',rows[-1]['version'])
print(json.dumps({k:r[k] for k in ('version','total_steps','remote_used','rank_lag')}))
"""
 r=json.loads(remote('sv-elf',f'boundary={sw["version"]+7}\nexpected={expected!r}\n'+code))
 result=dict(runtime_release=m['bundle'],previous_release=m['base'],hosts=hosts,committed_update=r['version'],total_steps=r['total_steps'],remote_used=r['remote_used'],fresh_by_rank={k:x[0]-x[1] for k,x in r['rank_lag'].items()})
 write(root/'runtime.json',result)
 print(r['version'],r['total_steps'],result['fresh_by_rank'])
