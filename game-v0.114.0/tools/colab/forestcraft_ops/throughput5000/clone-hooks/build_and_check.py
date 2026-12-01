import json,os,subprocess,sys
from pathlib import Path

PROJECT_ROOT = Path(
    os.environ.get("FORESTCRAFT_PROJECT_ROOT") or Path(__file__).resolve().parents[5]
).expanduser().resolve()

here=Path(__file__).resolve().parent
root=PROJECT_ROOT
spec=json.loads((here.parent/'sparse-primary/g4-release.json').read_text());image=Path(spec['directory'])/'extracted';game=image/'game-v0.114.0/game/v0.114.0'
def check(cmd,name):
 with (here/name).open('w') as fh:
  subprocess.run(cmd,stdout=fh,stderr=subprocess.STDOUT,check=True,cwd=root)
check(['dotnet','publish','engine/Sts2Headless','-c','Release','-r','linux-x64','--self-contained','false','-p:PublishReadyToRun=true',
       '-p:RuntimeFrameworkVersion=9.0.23','-p:Sts2GameDir='+str(game),'-o',str(here/'published')],'publish.log')
check([sys.executable,str(here/'suite.py'),'published'],'run-focused.log')
r=subprocess.run([sys.executable,str(here/'suite.py'),'baseline'],cwd=root)
negative=(here/'baseline-suite.log').read_text();assert r.returncode==1 and 'test_clone_at_suspended_component_hook' in negative and '1 failed' in negative
check([sys.executable,str(here/'compare.py'),str(here/'published/Sts2Headless.dll')],'r2r-compare.log')
