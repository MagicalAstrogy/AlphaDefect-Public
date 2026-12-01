import os
from pathlib import Path
import concurrent.futures,hashlib,json,subprocess

PROJECT_ROOT = Path(
    os.environ.get("FORESTCRAFT_PROJECT_ROOT") or Path(__file__).resolve().parents[4]
).expanduser().resolve()

d=Path(__file__).resolve().parent
src="""
from pathlib import Path
import hashlib,json
p=Path('/content/sv_rl');game=p/'game-v0.114.0'
files={'engine':game/'engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll','catalog':game/'engine/catalog/v0.114.0/catalog.json','vocab':game/'engine/catalog/vocab.txt','runtime':p/'dotnet/dotnet','actors':game/'tools/remote/remote_actors.py'}
for x in ['actor','archetypes','bridge','config','curriculum','evaluator','features','model','solver_pool','train','weight_delta']:files[x]=game/f'python/sts2rl/{x}.py'
for x in ['sts2','shadowversebydmod','MinionLib','STS2-RitsuLib']:
 m=list((game/'game/v0.114.0').rglob(x+'.dll'))
 assert m,x
 for f in m:files[str(f.relative_to(game/'game/v0.114.0'))]=f
def h(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
hashes={k:h(f) for k,f in files.items()}
st=files['engine'].stat()
running=[]
for i in Path('/proc').glob('[0-9]*'):
 try:
  if (i/'comm').read_text().strip()!='dotnet':continue
  for l in (i/'maps').read_text().splitlines():
   if l.endswith('/Sts2Headless.dll'):
    if int(l.split()[4])!=st.st_ino:raise ValueError('Engine mapped another inode')
    running.append(i.name);break
 except (PermissionError,FileNotFoundError,ProcessLookupError):continue
print(json.dumps(dict(sha256=hashes,mapped_engines=len(running))))
"""
def probe(node):
 if node in ('aws','gce'):
  conf=d/'aws.conf' if node=='aws' else d.parent/'gce-credit/gce.conf'
  cmd=['ssh','-F',str(conf),'forestcraft-'+node,'python3','-']
 else:
  cmd=['ssh','-S',str(d.parent/(node+'.sock')),'-o','ProxyCommand=false','root@colab-runtime','python3','-']
 cp=subprocess.run(cmd,input=src,text=True,capture_output=True,timeout=30)
 if cp.returncode:raise RuntimeError(node+': '+cp.stderr[-400:])
 return node,json.loads(cp.stdout)
with concurrent.futures.ThreadPoolExecutor() as ex:results=dict(ex.map(probe,('sv-elf','sv-elf-cpu','sv-elf-cpu2','sv-elf-cpu3','gce','aws')))
ref=results['sv-elf']['sha256']
assert all(x['sha256']==ref for x in results.values()),{n:[k for k,v in e['sha256'].items() if ref[k]!=v] for n,e in results.items()}
counts={k:v['mapped_engines'] for k,v in results.items()}
assert counts['aws']==20 and counts['gce']==30 and all(counts[k]>=20 for k in ['sv-elf-cpu','sv-elf-cpu2','sv-elf-cpu3']) and counts['sv-elf']>=16
out=PROJECT_ROOT / "python/runs/forestcraft_colab/collectors/aws-singapore/runtime.json"
out.write_text(json.dumps(dict(sha256=ref,native_processes=counts),indent=2)+'\n')
print(len(ref),'identical files',counts)
