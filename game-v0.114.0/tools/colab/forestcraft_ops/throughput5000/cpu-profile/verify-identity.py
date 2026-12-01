import json,os,shutil,subprocess,sys,time
from pathlib import Path

PROJECT_ROOT = Path(
    os.environ.get("FORESTCRAFT_PROJECT_ROOT") or Path(__file__).resolve().parents[5]
).expanduser().resolve()
TRAINING_PYTHON = os.path.expanduser(os.environ.get("FORESTCRAFT_PYTHON") or sys.executable)

d=Path(__file__).resolve().parent;w=d.parent/'native-profile'
repo=PROJECT_ROOT
release=d.parent/'native-incidents-late/release-room-rewards/extracted';game=release/'game-v0.114.0'
target=w/'identity-reset';publish=target/'publish';target.mkdir(exist_ok=True)
def call(command,log,cwd,env=None):
 with (d/log).open('wb') as out:
  cp=subprocess.run(command,cwd=cwd,env=env,stdout=out,stderr=subprocess.STDOUT)
 if cp.returncode:raise RuntimeError(f'{log} exit {cp.returncode}')
for n in ('game_version.txt','Directory.Build.props','Directory.Build.targets'):
 (target/'engine').mkdir(exist_ok=True);shutil.copy2(repo/'engine'/n,target/'engine'/n)
shutil.copytree(repo/'engine/Sts2Headless',target/'engine/Sts2Headless',dirs_exist_ok=True,ignore=shutil.ignore_patterns('bin','obj'))
call(['dotnet','publish','engine/Sts2Headless','-c','Release','-r','linux-x64','--self-contained','false','-p:PublishReadyToRun=true','-p:RuntimeFrameworkVersion=9.0.23',f'-p:Sts2GameDir={game/"game/v0.114.0"}','-o',str(publish)],'native-identity-build.log',target)
env=dict(os.environ,STS2_DOTNET=str(release/'dotnet/dotnet'),DOTNET_ROOT=str(release/'dotnet'),DOTNET_EnableWriteXorExecute='0',
         DOTNET_TieredPGO='1',STS2_GAME_DIR=str(game/'game/v0.114.0'),STS2_VOCAB=str(game/'engine/catalog/vocab.txt'),
         STS2_NO_DOWNSIDE_RELICS=str(game/'engine/catalog/no_downside_relics.txt'),STS2_DLL=str(publish/'Sts2Headless.dll'),
         PYTHONPATH=str(repo/'python'),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
py=TRAINING_PYTHON
check=d/'identity-check/bin/Release/net9.0'
shutil.copy2(publish/'Sts2Headless.dll',check/'Sts2Headless.dll')
call([env['STS2_DOTNET'],str(check/'IdentityCheck.dll'),'160'],'identity-fixed.log',d,env)
reports=[json.loads(l) for l in (d/'identity-fixed.log').read_text().splitlines() if l.startswith('{')]
assert reports[0]['existing'] and {r['oldRunsAlive'] for r in reports[1:]}=={1} and {r['oldModelsAlive'] for r in reports[1:]}=={1} and {r['registered'] for r in reports[1:]}=={14}
call([py,'-m','pytest','-q','python/tests/test_forestcraft.py'],'identity-source-tests.log',repo,env)
call([py,'-I','-u',str(w/'replay-actor.py'),'identity-reset','identity-reset'],'identity-replay.log',repo,env)
call([py,'-I','-u',str(w/'clone-actor.py'),'identity-reset'],'identity-clone.log',repo,env)
call([py,'-I','-c',"import sys;sys.path.insert(0,sys.argv[1]);import importlib;importlib.import_module('verify-all').verify('identity-reset')",str(w)],'identity-coverage.log',repo,env)
print('Identity lifetime, tests, recorded v30 trajectories, clone roots and 210 combinations complete.',flush=True)
