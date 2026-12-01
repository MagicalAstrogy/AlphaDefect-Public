import json,os,subprocess,sys,time
from release import here,t,z,case,tree,read,save,sha,root,run,record
sys.path.insert(0,str(z));import stage_reward as old
fixture='game-v0.114.0/python/tests/fixtures/forestcraft_calamity_rewards.json'
def checked(argv,env,payload=None):
 r=subprocess.run([sys.executable,'-I',*map(str,argv)],input=payload,env=env,capture_output=True,timeout=230)
 if r.returncode:raise RuntimeError(r.stderr.decode(errors='replace')[-1800:])
 return json.loads(r.stdout)
def main():
 pf=read(case/'verified.json');wanted=set(map(int,pf['restored']));rows=[]
 for l in (run/'stuck.jsonl').open():
  v=json.loads(l)
  if v['version'] in wanted:
   rows.append({k:v[k] for k in ('version','req','actions')})
 assert len(rows)==len(wanted)
 save(here/'cases.json',rows);all_results={}
 for role in ('g4','tpu'):
  spec=read(here/(role+'-release.json'));img=tree(role,spec);game=img/'game-v0.114.0';dll=game/'engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll'
  env=dict(os.environ,STS2_DOTNET=str(img/'dotnet/dotnet'),STS2_DLL=str(dll),STS2_GAME_DIR=str(game/'game/v0.114.0'),STS2_VOCAB=str(game/'engine/catalog/vocab.txt'),
   STS2_NO_DOWNSIDE_RELICS=str(game/'engine/catalog/no_downside_relics.txt'),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',DOTNET_TieredPGO='1',DOTNET_EnableWriteXorExecute='0')
  observed=checked([t/'forest-training-mix/probe_previews.py','physical','--project',game,'--dll',dll,'--format','30'],env)
  assert observed==dict(old.expected_frames(),native=spec['native']),(list(observed),list(old.expected_frames()))
  reward=checked([z/'probe_reward.py',game,dll],env,(img/fixture).read_bytes())
  assert reward==dict(old.expected(),native=spec['native'])
  puppet=checked([here/'probe.py',game,dll],env,(here/'cases.json').read_bytes())
  for r in puppet['cases']:
   ex=pf['restored'][str(r['version'])];assert [r['floor'],r['hp'],r['choices']]==[ex['floor'],ex['after_hp'],ex['options']]
  all_results[role]=dict(previews=observed,calamity=reward,puppets=puppet,bundle=spec['bundle'])
 for k in ('previews','calamity','puppets'):assert all_results['g4'][k]==all_results['tpu'][k]
 record('expected-behavior',all_results)
if __name__=='__main__':main()
