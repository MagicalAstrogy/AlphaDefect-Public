"""Exercise the rank-specific launcher with native actors and a process-local bridge."""
import ctypes
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

PROJECT_ROOT = Path(
    os.environ.get("FORESTCRAFT_PROJECT_ROOT") or Path(__file__).resolve().parents[5]
).expanduser().resolve()

w=Path(__file__).resolve().parent
release=w.parent/'optimized-v2/extracted';game=release/'game-v0.114.0'
sys.path.insert(0,str(game/'python'))
import psutil
from sts2rl.bridge import BridgeServer
ref=w.parent/'hardware/frozen-reference';dest=w/'pair-smoke';dest.mkdir(exist_ok=True)
secret=os.urandom(32);private=dest/'.token'
with os.fdopen(os.open(private,os.O_WRONLY|os.O_CREAT|os.O_TRUNC,0o600),'w') as f:f.write(secret.hex())
rows={700:0,701:0}
def intake(obj):
    kind,rank,body=obj
    assert kind=='traj' and int(rank) in rows and (body['ragged'].header[:,0]==30).all() and (body['vers']==1784).all()
    rows[rank]+=int(body['len'])
server=BridgeServer('127.0.0.1',0,secret,intake,ref/'actor.pt',archetype_path=ref/'course.json');server.set_version(1784)
cfg=PROJECT_ROOT / "python/runs/forestcraft_colab/config.json"
candidate=w/'candidate/publish/Sts2Headless.dll';original=game/'engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll'
env=dict(os.environ,FORESTCRAFT_PAIRED_ENGINE_RANK='700',FORESTCRAFT_PAIRED_ENGINE_DLL=str(candidate),FORESTCRAFT_PAIRED_ENGINE_REPORT=str(dest),
 STS2_DOTNET=str(release/'dotnet/dotnet'),STS2_GAME_DIR=str(game/'game/v0.114.0'),STS2_VOCAB=str(game/'engine/catalog/vocab.txt'),
 STS2_NO_DOWNSIDE_RELICS=str(game/'engine/catalog/no_downside_relics.txt'),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
args=[sys.executable,'-I','-u',str(w/'pair-launch.py'),str(game/'tools/remote/remote_actors.py'),'--config',str(cfg),'--run-dir',str(dest),
      '--host','127.0.0.1','--port',str(server.sock.getsockname()[1]),'--token-file',str(private),'--actors','2','--envs','2','--device','cpu','--rank0','700',
      '--actor-threads','1','--weights',str(dest/'local.pt')]
with (dest/'parent.log').open('ab') as log:
    proc=subprocess.Popen(args,start_new_session=True,env=env,stdout=log,stderr=log)
try:
    deadline=time.monotonic()+140
    while min(rows.values())==0:
        assert proc.poll() is None and time.monotonic()<deadline,rows
        time.sleep(1)
    result={}
    for rank,dll in ((700,candidate),(701,original)):
        a=json.loads((dest/f'actor-{rank}.json').read_text());child=psutil.Process(a['pid'])
        engines=[k for k in child.children(recursive=True) if k.name()=='dotnet' and str(dll) in k.cmdline()]
        assert len(engines)==2,(rank,child.cmdline(),[k.cmdline() for k in child.children()])
        result[rank]=dict(sha256=hashlib.sha256(dll.read_bytes()).hexdigest(),native_engines=len(engines),decisions=rows[rank])
    (dest/'verified.json').write_text(json.dumps(result,indent=2)+'\n');print(result)
finally:
    proc.terminate()
    try:proc.wait(30)
    except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
    server.sock.close();private.unlink(missing_ok=True)
