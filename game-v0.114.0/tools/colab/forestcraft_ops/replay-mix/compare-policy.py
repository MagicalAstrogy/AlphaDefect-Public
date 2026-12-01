import sys
import concurrent.futures,json,os,subprocess
from pathlib import Path

PROJECT_ROOT = Path(
    os.environ.get("FORESTCRAFT_PROJECT_ROOT") or Path(__file__).resolve().parents[4]
).expanduser().resolve()
TRAINING_PYTHON = os.path.expanduser(os.environ.get("FORESTCRAFT_PYTHON") or sys.executable)
CACHE_HOME = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache").expanduser()
CAMPAIGN_CACHE = Path(os.environ.get("FORESTCRAFT_CACHE_DIR") or CACHE_HOME / "forestcraft-colab-v30").expanduser().resolve()

p=CAMPAIGN_CACHE;d=p/'replay-mix';pkg=d/'extracted/game-v0.114.0'
run=(PROJECT_ROOT / "python/runs/.forestcraft_recovery/current").resolve()
def one(x):
 label,src=x
 env=dict(os.environ,PYTHONPATH=str(src/'python'),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONHASHSEED='0',
          STS2_DOTNET=str(d/'extracted/dotnet/dotnet'),STS2_DLL=str(pkg/'engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll'),
          DOTNET_EnableWriteXorExecute='0',DOTNET_TieredPGO='1',STS2_GAME_DIR=str(pkg/'game/v0.114.0'),STS2_VOCAB=str(pkg/'engine/catalog/vocab.txt'),
          STS2_NO_DOWNSIDE_RELICS=str(pkg/'engine/catalog/no_downside_relics.txt'))
 r=subprocess.run(['nice','-n','10',TRAINING_PYTHON,str(d/'policy-trace.py'),str(d/('policy-'+label)),str(run)],cwd=src,env=env,capture_output=True,text=True,timeout=420)
 if r.returncode:raise RuntimeError(label+': '+r.stderr[-1000:])
 return json.loads(r.stdout.strip().splitlines()[-1])
with concurrent.futures.ThreadPoolExecutor() as ex:old,new=ex.map(one,[('previous',p/'local-tools/obs-verified/game-v0.114.0'),('candidate',pkg)])
assert old==new,(old,new)
receipt={'checkpoint':json.loads((run/'recovery.json').read_text())['sha256'],'weights':'ema','policy_runs':old,'identical_decisions':sum(x['steps'] for x in old)}
(d/'policy-trace.json').write_text(json.dumps(receipt,indent=2)+'\n');print(receipt['identical_decisions'],[(r['seed'],r['floor'],r['steps']) for r in old])
