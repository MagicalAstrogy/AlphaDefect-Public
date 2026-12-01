"""Resume the isolated boss-course checkpoint; replace the driver with the learner to reduce memory use."""
import json,os,sys
from pathlib import Path
b=Path(__file__).resolve().parent
spec=json.loads((b/'g4-release.json').read_bytes());img=Path(spec['directory'])/'extracted';p=img/'game-v0.114.0'
def launch(cfg, path):
    path.write_text(json.dumps(cfg))
    env=dict(os.environ,STS2_DOTNET=str(img/'dotnet/dotnet'),STS2_DLL=str(p/'engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll'),
            STS2_GAME_DIR=str(p/'game/v0.114.0'),STS2_VOCAB=str(p/'engine/catalog/vocab.txt'),STS2_NO_DOWNSIDE_RELICS=str(p/'engine/catalog/no_downside_relics.txt'),
            DOTNET_EnableWriteXorExecute='0',DOTNET_TieredPGO='1',MALLOC_ARENA_MAX='2',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1')
    os.chdir(p)
    os.execve(sys.executable,[sys.executable,'-I','-u',str(p/'python/train_defect.py'),'--config',str(path)],env)

if __name__ == '__main__':
    cfg=json.loads((b/'transition-smoke-config.json').read_bytes())
    cfg.update(envs_per_actor=1,run_fraction=0.0)
    launch(cfg,b/'transition-smoke-resume-config.json')
