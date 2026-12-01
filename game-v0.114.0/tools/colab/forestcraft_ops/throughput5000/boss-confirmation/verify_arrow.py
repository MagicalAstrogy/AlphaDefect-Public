"""Check the current release failure, then the repaired native and the full project regression suite."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

PROJECT_ROOT = Path(
    os.environ.get("FORESTCRAFT_PROJECT_ROOT") or Path(__file__).resolve().parents[5]
).expanduser().resolve()

here=Path(__file__).resolve().parent;t=here.parent;work=here/'arrow-branches'
project=PROJECT_ROOT
pub=project/'python/runs/forestcraft_colab/performance_5000/learning-diagnostics/arrow-boss-chain';pub.mkdir(exist_ok=True)
snapshot=json.loads((t/'macro-cuts/g4-release.json').read_text());img=Path(snapshot['directory'])/'extracted';game=img/'game-v0.114.0'
exe=game/'engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll'
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(name,r):
 for d in (work,pub):
  f=d/(name+'.json');temp=f.with_suffix('.incoming');temp.write_text(json.dumps(r,indent=2)+'\n');temp.replace(f)
def avail():
 return int(next(x for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')).split()[1])/1048576
def test(name,dll,tests,success=True):
 path=work/(name+'.log')
 env=dict(os.environ,STS2_DLL=str(dll),STS2_DOTNET=str(img/'dotnet/dotnet'),STS2_GAME_DIR=str(game/'game/v0.114.0'),
          STS2_VOCAB=str(game/'engine/catalog/vocab.txt'),STS2_NO_DOWNSIDE_RELICS=str(game/'engine/catalog/no_downside_relics.txt'),
          DOTNET_EnableWriteXorExecute='0',DOTNET_TieredPGO='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONPATH=str(project/'python'),PYTHONDONTWRITEBYTECODE='1')
 with path.open('wb') as log:
  args=[sys.executable,'-m','pytest','-q','-p','no:cacheprovider',*tests]
  p=subprocess.run(args,cwd=project,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=1500)
 s=path.read_text()
 if success:assert p.returncode==0,s[-700:]
 else:assert p.returncode==1 and '1 failed' in s and 'assert obs.in_combat and obs.hp == 33' in s,s[-750:]
 return s.strip().splitlines()[-1]
def main():
 while not (work/'candidate-verified.json').is_file() or avail()<1.8:time.sleep(12)
 candidate=work/'candidate/Sts2Headless.dll';e=json.loads((work/'candidate-verified.json').read_text());assert sha(candidate)==e['candidate'] and e['renewed']==42
 focus='python/tests/test_forestcraft.py::test_eradicating_arrow_finishes_aeonglass_and_starts_test_subject'
 cut='python/tests/test_forestcraft.py::test_evaluator_commits_real_fixed_seed_results'
 a=test('regression-original',exe,[focus],False)
 b=test('regression-candidate',candidate,[focus])
 q=test('native-evaluator',candidate,[cut])
 r=test('project-suite',candidate,['python/tests','tools/remote/test_collector_relay.py','tools/colab/test_sync_forestcraft.py',
     'tools/test_value_probe.py','tools/test_sim_pimc.py','--deselect',cut])
 passed=sum(int(re.search(r'(\d+) passed',v)[1]) for v in (q,r))
 assert passed==json.loads((t/'weight-reconnect/local-verified.json').read_text())['passed']+1
 obs=json.loads((work/'observed.json').read_text())
 names=['engine/Sts2Headless/ModShim.cs','python/tests/test_forestcraft.py','python/tests/fixtures/forestcraft_arrow_boss_pair.json']
 save('verified',dict(**e,passed=passed,project_files={s:sha(project/s) for s in names},original_fixture=a,candidate_fixture=b,
   tests=[q,r],native_order_verified=len(obs['states']),all_first_won_before_fault=all(x['sameWonRoom'] and x['sameRewardRoom'] and x['before']==x['atWin'] and x['errors']==x['atWin']+2 and not x['inflightFaults'] for x in obs['states']),
   checked_at=time.time()))
if __name__=='__main__':main()
