"""Exercise each packaged Forestcraft policy and native simulator through its ordinary Python entry points."""
import concurrent.futures,subprocess,sys
from build_roles import *
def test(role):
    q=read(w/(role+'-release.json'));base=Path(q['directory']);img=base/'extracted' if role=='g4' else base/'verified'/q['bundle'][:12]
    game=img/'game-v0.114.0';component=game/'engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll'
    assert sha(component)==q['native']
    env=dict(os.environ,PYTHONPATH=str(game/'python'),STS2_DOTNET=str(img/'dotnet/dotnet'),STS2_GAME_DIR=str(game/'game/v0.114.0'),STS2_DLL=str(component),
             STS2_VOCAB=str(game/'engine/catalog/vocab.txt'),STS2_NO_DOWNSIDE_RELICS=str(game/'engine/catalog/no_downside_relics.txt'),
             OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',DOTNET_TieredPGO='1',DOTNET_EnableWriteXorExecute='0')
    log=w/(role+'-suite.log');cpus='1,2,3' if role=='g4' else '4,5,6'
    with log.open('wb') as f:
        subprocess.run(['taskset','-c',cpus,'nice','-n','12',sys.executable,'-m','pytest','-q','python/tests/test_forestcraft.py','tools/remote/test_collector_relay.py'],
                       env=env,cwd=game,stdout=f,stderr=subprocess.STDOUT,timeout=560,check=True)
    summary=next(s for s in reversed(log.read_text().splitlines()) if 'passed' in s)
    record(role+'-suite',dict(bundle=q['bundle'],native=q['native'],result=summary,time=time.time()))
if __name__=='__main__':
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(test,('g4','tpu')))
