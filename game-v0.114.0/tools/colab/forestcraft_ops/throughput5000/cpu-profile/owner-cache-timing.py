"""Counterbalanced measurements of subsequent complete mixed trajectory passes in the same simulator."""
import collections,gzip,hashlib,json,os,sys,time
from pathlib import Path
d=Path(__file__).resolve().parent;w=d.parent/'native-profile';rt=d/'release-identity/extracted';game=rt/'game-v0.114.0'
os.environ.update(STS2_DOTNET=str(rt/'dotnet/dotnet'),STS2_GAME_DIR=str(game/'game/v0.114.0'),STS2_VOCAB=str(game/'engine/catalog/vocab.txt'),STS2_NO_DOWNSIDE_RELICS=str(game/'engine/catalog/no_downside_relics.txt'),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
sys.path.insert(0,str(game/'python'));from sts2env.env import Sts2Env
assert 'Checked add/remove' in (d/'owner-check.log').read_text()
out=d/'owner-warm';out.mkdir(exist_ok=True);commands=[]
for i in range(6):
 with gzip.open(w/f'actor-fixtures/slot-{i}.jsonl.gz','rt') as src:
  commands.append([json.loads(l) for l in src])
def pressure():
 files=Path('/proc/pressure/memory').read_text().splitlines();return float(files[1].split()[1].split('=')[1])
def memory():return int(next(l.split()[1] for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:')))
runs=[]
for seq,variant in enumerate(('identity-reset','identity-owner-cache','identity-owner-cache','identity-reset')):
 while pressure()>5 or memory()<2_000_000:time.sleep(12)
 dll=w/variant/'publish/Sts2Headless.dll';receipts=[]
 with (out/f'{seq}-game.log').open('wb') as log,Sts2Env(dll,log=log) as env:
  env.vocab();pr=Path('/proc')/str(env._proc.p.pid)
  fields=lambda:(pr/'stat').read_text().rsplit(') ',1)[1].split()
  ticks=lambda:sum(map(int,fields()[11:13]))/os.sysconf('SC_CLK_TCK')
  for turn in range(3):
   h=hashlib.sha256();start=time.monotonic();cpu=ticks();ps=[];n=0
   for batch in commands:
    ps.append(pressure())
    for req,_,expected_bytes in batch:
     env._proc.send(req);raw=env._proc.recv();assert len(raw)==expected_bytes and int.from_bytes(raw[:4],'little')==30
     h.update(len(raw).to_bytes(4,'little'));h.update(raw);n+=1
   entry=dict(pass_number=turn,frames=n,sha256=h.hexdigest(),native_cpu_seconds=ticks()-cpu,wall=time.monotonic()-start,pressure=ps)
   receipts.append(entry);print(seq,variant,turn,n,round(entry['native_cpu_seconds'],2),max(ps),flush=True)
 runs.append(dict(seq=seq,variant=variant,passes=receipts,dll=hashlib.sha256(dll.read_bytes()).hexdigest()))
 (out/'runs.json').write_text(json.dumps(runs,indent=2)+'\n')
for j in range(3):assert len({v['passes'][j]['sha256'] for v in runs})==1
def cost(name):return sum(x['native_cpu_seconds'] for v in runs if v['variant']==name for x in v['passes'][1:])
result=dict(passes=runs,warmups_excluded=True,control_seconds=cost('identity-reset'),candidate_seconds=cost('identity-owner-cache'),speedup=cost('identity-reset')/cost('identity-owner-cache'))
(out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
