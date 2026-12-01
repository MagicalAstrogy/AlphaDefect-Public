import hashlib,json,os,sys
from pathlib import Path

PROJECT_ROOT = Path(
    os.environ.get("FORESTCRAFT_PROJECT_ROOT") or Path(__file__).resolve().parents[5]
).expanduser().resolve()

here=Path(__file__).resolve().parent
project=PROJECT_ROOT
bundle=json.loads((here.parent/'checkpoint-io/g4-release.json').read_text());release=Path(bundle['directory'])/'extracted';game=release/'game-v0.114.0'
dll=Path(sys.argv[1]) if len(sys.argv)>1 else game/'engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll'
os.environ.update(STS2_DOTNET=str(release/'dotnet/dotnet'),STS2_GAME_DIR=str(game/'game/v0.114.0'),STS2_VOCAB=str(game/'engine/catalog/vocab.txt'),OPENBLAS_NUM_THREADS='1')
sys.path.insert(0,str(project/'python'))
from sts2env.env import _Process
from sts2env.protocol import parse
case=json.loads((here/'original-case.json').read_text());base=dict(case['reset'],labels=True);hist=case['path'];branch=dict(reseed=case['reseed']['reseed'],keep_top=True,rewards=True,first=case['branch'][0])
def request(proc,req):
 proc.send(req);raw=proc.recv();return parse(raw),hashlib.sha256(raw).hexdigest()
def show(tag,pair):
 o,d=pair;print(tag,o.decision.name,'hp',o.hp,'options',o.num_actions,repr(o.labels[:3] if o.labels else None),d[:12],flush=True)
def main():
 ev=[]
 for which in ('full','repeated'):
  with (here/('engine-'+which+'.log')).open('wb') as log:
   p=_Process(dll,log)
   try:
    if which=='full':
     for action in (0,1,2):
      r=request(p,{**base,'replay':hist,**branch,'first':action});show(('replay',action),r)
    else:
     r=request(p,{**base,'replay':hist,'snapshot':0});show('root',r)
     for j in range(15):
      idx=j%min(r[0].num_actions,3)
      y=request(p,{'op':'restore','slot':0,**branch,'first':idx});show(('clone',j,idx),y)
      ev.append([j,y[0].stuck,y[1]])
   finally:p.close()
 (here/'previous-trials.json').write_text(json.dumps(ev,indent=2))
if __name__=='__main__':main()
