import hashlib,json,os,subprocess,sys
from pathlib import Path

PROJECT_ROOT = Path(
    os.environ.get("FORESTCRAFT_PROJECT_ROOT") or Path(__file__).resolve().parents[6]
).expanduser().resolve()

here=Path(__file__).resolve().parent;t=here.parents[1];project=PROJECT_ROOT
spec=json.loads((t/'sparse-primary/g4-release.json').read_text());image=Path(spec['directory'])/'extracted';game=image/'game-v0.114.0'
original=game/'engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll';new=here/'published/Sts2Headless.dll'
def env(dll):
 return dict(os.environ,STS2_DLL=str(dll),STS2_DOTNET=str(image/'dotnet/dotnet'),STS2_GAME_DIR=str(game/'game/v0.114.0'),STS2_VOCAB=str(game/'engine/catalog/vocab.txt'),
   STS2_NO_DOWNSIDE_RELICS=str(game/'engine/catalog/no_downside_relics.txt'),PYTHONPATH=str(project/'python'),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
if __name__=='__main__':
 for label,engine in [('original',original),('candidate',new)]:
  with (here/f'{label}-tests.log').open('w') as log:q=subprocess.run([sys.executable,'-m','pytest','-q','python/tests/test_forestcraft_puppets.py'],env=env(engine),cwd=project,stdout=log,stderr=subprocess.STDOUT)
  print(label,q.returncode,flush=True)
  assert q.returncode==(1 if label=='original' else 0)
