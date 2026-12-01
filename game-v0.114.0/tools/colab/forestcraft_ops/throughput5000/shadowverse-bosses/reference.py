import json,os,subprocess,sys
from package_course import here, read, package, record
q=read(here/'g4-release.json')
img=package.tree('g4',q);p=img/'game-v0.114.0'
env=dict(os.environ,STS2_DOTNET=str(img/'dotnet/dotnet'),STS2_DLL=str(p/'engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll'),STS2_GAME_DIR=str(p/'game/v0.114.0'),STS2_VOCAB=str(p/'engine/catalog/vocab.txt'),STS2_NO_DOWNSIDE_RELICS=str(p/'engine/catalog/no_downside_relics.txt'),DOTNET_EnableWriteXorExecute='0',DOTNET_TieredPGO='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
with (here/'reference.log').open('w') as log:
 x=subprocess.run([sys.executable,'-I',str(here/'runtime_probe.py'),str(p)],env=env,stdout=subprocess.PIPE,stderr=log,check=True,timeout=180)
record('reference',json.loads(x.stdout))
