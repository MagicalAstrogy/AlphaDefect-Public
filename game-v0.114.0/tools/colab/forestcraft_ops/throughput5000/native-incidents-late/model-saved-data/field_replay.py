"""Replay genuine G4 decisions through a healthy table and a controlled missing-completion table."""
import hashlib,json,os,struct,subprocess,sys
from pathlib import Path

PROJECT_ROOT = Path(
    os.environ.get("FORESTCRAFT_PROJECT_ROOT") or Path(__file__).resolve().parents[6]
).expanduser().resolve()

here=Path(__file__).resolve().parent
t=here.parents[1]
spec=json.loads((t/'closed-hand/g4-release.json').read_bytes())
img=Path(spec['directory'])/'extracted';game=img/'game-v0.114.0'
env=dict(os.environ,STS2_GAME_DIR=str(game/'game/v0.114.0'),STS2_VOCAB=str(game/'engine/catalog/vocab.txt'),
         STS2_NO_DOWNSIDE_RELICS=str(game/'engine/catalog/no_downside_relics.txt'),DOTNET_EnableWriteXorExecute='0',DOTNET_TieredPGO='1')
sys.path.insert(0,str(game/'python'))
from sts2env.protocol import parse
def sha(b):return hashlib.sha256(b).hexdigest()
def replay(dll,tag,miss,*,cases=None,write=True):
 if cases is None:
  path=PROJECT_ROOT / "python/runs/forestcraft_colab/stuck.jsonl"
  cases=[q for l in path.open() if (q:=json.loads(l)).get('req',{}).get('spec',{}).get('seed') in ('S43684_1063373526','S44730_667496305')]
  assert len(cases)==2 and all(q['rank']==0 for q in cases)
 ops=[]
 for q in cases:ops.extend([q['req'],*({'op':'step','action':a} for a in q['actions'])])
 ops.append(dict(op='close'))
 wire=''.join(json.dumps(q)+'\n' for q in ops).encode()
 cmd=[str(img/'dotnet/dotnet'),str(here/'probe/bin/Release/net9.0/Probe.dll'),str(dll),'--serve']
 if miss:cmd.append('--miss-completion')
 p=subprocess.run(cmd,input=wire,capture_output=True,timeout=125,env=env)
 log=p.stderr.decode(errors='replace')
 if write or p.returncode:(here/(tag+'.log')).write_text(log)
 if p.returncode:raise RuntimeError(log[-1200:])
 tables=[json.loads(l.partition('FC_PROPERTY_TABLE ')[2]) for l in log.splitlines() if l.startswith('FC_PROPERTY_TABLE ')]
 assert len(tables)==1
 obs=[];offset=0
 while offset<len(p.stdout):
  n,=struct.unpack_from('<i',p.stdout,offset);frame=p.stdout[offset+4:offset+4+n];offset+=4+n
  assert n==len(frame)
  if len(frame)<4:continue
  if struct.unpack_from('<i',frame)[0]==-1:
   obs.append(dict(error=frame[4:].decode()[:300]));continue
  o=parse(frame)
  obs.append(dict(decision=o.decision.name,choices=o.num_actions,hp=o.hp,floor=o.floor,stuck=bool(o.stuck),done=bool(o.done),frame=sha(frame)))
 errors=[json.loads(l.partition('] ')[2])['error'].splitlines()[:3] for l in log.splitlines() if l.startswith('[stuck-detail]')]
 result=dict(table=tables[0],input=sha(wire),native=sha(Path(dll).read_bytes()),cases=[q['req']['spec']['seed'] for q in cases],frames=obs,errors=errors)
 if write:(here/(tag+'.json')).write_text(json.dumps(result,indent=2)+'\n')
 if write:print(tag,result['table']['names'],[q.get('decision','error') for q in obs], errors[:1],flush=True)
 return result
if __name__=='__main__':
 dll=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else game/'engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll'
 for miss in (False,True):
  replay(dll,('candidate-' if len(sys.argv)>1 else 'field-')+('missing' if miss else 'ordinary'),miss)
