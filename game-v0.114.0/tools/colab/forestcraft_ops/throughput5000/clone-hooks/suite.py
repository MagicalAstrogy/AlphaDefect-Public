from pathlib import Path
import os,subprocess,sys
from probe_root import here,project,game
import json
live_image=Path(json.loads((here.parent/"sparse-primary/g4-release.json").read_text())["directory"])/"extracted/game-v0.114.0"
label=sys.argv[1]
outdir=here/'published'
target={'deployed':live_image/'engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll','baseline':game/'engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll','current':project/'engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll','published':outdir/'Sts2Headless.dll'}[label]
env=dict(os.environ,STS2_DLL=str(target),OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONPATH=str(project/'python'))
with (here/f'{label}-suite.log').open('w') as stream:r=subprocess.run([sys.executable,'-m','pytest','-q',*(sys.argv[2:] or ['python/tests/test_forestcraft_clone.py'])],cwd=project,env=env,stdout=stream,stderr=subprocess.STDOUT)
raise SystemExit(r.returncode)
