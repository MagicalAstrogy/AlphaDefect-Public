"""Build verified native puppet and clone corrections over each role's exact running image."""
import gzip,hashlib,io,os,shutil,subprocess,sys,tarfile,tempfile,time
from pathlib import Path
here=Path(__file__).resolve().parent;t=here.parent;c=t.parent;case=t/'native-incidents-late/named-puppet';s=t/'sparse-primary';z=t/'calamity-rewards';q=t/'glade-lesson';u=t/'tpu-v6e1'
sys.path.insert(0,str(q));from build_roles import read,save,sha,root,run,member_hashes
out=run/'performance_5000/puppet-revival'
def record(name,data):
 save(here/(name+'.json'),data);save(out/(name+'.json'),data)
def base(role):
 return read((s if role=='g4' else z)/(role+'-release.json'))
def tree(role,spec):
 d=Path(spec['directory'])
 return d/'extracted' if role=='g4' else d/'verified'/spec['bundle'][:12]
def build(role):
 old=base(role);proof=read(case/'verified.json');mac=read(here/'macro-parity.json')
 assert proof['incumbent']==old['native'] and proof['clone_matches']==6 and len(proof['restored'])==3 and proof['negative_controls']==10
 admission=read((s if role=='g4' else z)/(role+'-admission.json'));assert admission['native_sha']==old['native']
 folder=Path(old['directory']);arc=old['source_archive'];idx=read(folder/'file-hashes.json');prefix='game-v0.114.0/'
 patch={prefix+'engine/Sts2Headless/bin/Release/net9.0/'+n:(case/'published'/n).read_bytes() for n in ('Sts2Headless.dll','Sts2Headless.pdb')}
 for name,pin in proof['regression'].items():
  assert prefix+name not in idx and sha(root/name)==pin;patch[prefix+name]=(root/name).read_bytes()
 if role=='g4':
  name='python/sts2rl/train.py';assert idx[prefix+name][0]==mac['old'] and sha(root/name)==mac['new']
  for name in (name,'python/tests/test_macro_intake.py'):patch[prefix+name]=(root/name).read_bytes()
 delta={k:hashlib.sha256(data).hexdigest() for k,data in patch.items()}
 assert all(k not in idx or delta[k]!=idx[k][0] for k in delta) and sha(folder/arc)==old['bundle']
 index={**idx,**{k:[v,idx.get(k,[None,0o644])[1]] for k,v in delta.items()}}
 dest_receipt=here/(role+'-release.json')
 if dest_receipt.is_file():
  known=read(dest_receipt);assert known['parent']==old['bundle'] and known['changed']==delta and sha(Path(known['directory'])/arc)==known['bundle'];return known
 with tempfile.TemporaryDirectory(dir=here) as tmp:
  folder_new=Path(tmp)/'package';folder_new.mkdir();blob=folder_new/arc
  with blob.open('wb') as raw,gzip.GzipFile(fileobj=raw,mode='wb',filename='',mtime=0,compresslevel=3) as compressed,tarfile.open(fileobj=compressed,mode='w') as out_tar,tarfile.open(folder/arc) as src:
   for obj in src:
    if obj.isdir():out_tar.addfile(obj);continue
    assert obj.isfile()
    if obj.name in patch:
     body=patch[obj.name];obj.size=len(body);out_tar.addfile(obj,io.BytesIO(body))
    else:out_tar.addfile(obj,src.extractfile(obj))
   for n in sorted(patch.keys()-idx.keys()):
    obj=tarfile.TarInfo(n);obj.size=len(patch[n]);obj.mode=index[n][1];out_tar.addfile(obj,io.BytesIO(patch[n]))
  digest=sha(blob);dest=t/('native-'+digest[:12]) if role=='g4' else u/'puppet-compiled-release'
  img=folder_new/'extracted' if role=='g4' else folder_new/'verified'/digest[:12];img.mkdir(parents=True)
  with tarfile.open(blob) as tf:assert member_hashes(tf)==index;tf.extractall(img,filter='data')
  assert all(sha(img/n)==v[0] for n,v in index.items());save(folder_new/'file-hashes.json',index)
  cfg=old['config_member'];assert sha(img/cfg)==old['config_sha']
  if role=='g4':
   pins=read(folder/'source-hashes.json')
   for n,v in proof['source'].items():
    assert pins[n]==v['before'] and sha(root/'engine/Sts2Headless'/n)==v['after'];pins[n]=v['after']
   save(folder_new/'source-hashes.json',pins)
   save(folder_new/'manifest.json',dict(bundle=digest,base=old['bundle'],previous_primary=old['bundle'],files=delta,runtime_version='0.6.16.1',total_files=len(index),
    unchanged=len(index)-len(delta),total_steps=read(img/cfg)['total_steps']))
  else:save(folder_new/'release.json',dict(bundle=digest,parent=old['bundle'],size=blob.stat().st_size,files=len(index),changed=delta,native=proof['candidate'],lesson_config_sha256=old['config_sha']))
  if dest.exists():assert sha(dest/arc)==digest
  else:folder_new.rename(dest)
 spec=dict(role=role,package=dest.name,directory=str(dest),bundle=digest,parent=old['bundle'],previous_primary=old['bundle'],native=proof['candidate'],source_native=old['native'],
    runtime_stage=('throughput5000/'+dest.name if role=='g4' else 'standby-'+digest[:12]),files=len(index),changed=delta,source_archive=arc,
    config_member=cfg,config_sha=old['config_sha'],previous_config=old['config_sha'],at=time.time())
 if role=='g4':spec.update(prior_cap=old['next_cap'],next_cap=old['next_cap'])
 record(role+'-release',spec);return spec
def suite(role):
 spec=(read(here/'g4-release.json') if role=='public' else read(here/(role+'-release.json')));img=tree('g4' if role=='public' else role,spec)
 game=img/'game-v0.114.0';proj=root if role=='public' else game
 env=dict(os.environ,STS2_DOTNET=str(img/'dotnet/dotnet'),STS2_GAME_DIR=str(game/'game/v0.114.0'),STS2_DLL=str(game/'engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll'),
          STS2_VOCAB=str(game/'engine/catalog/vocab.txt'),STS2_NO_DOWNSIDE_RELICS=str(game/'engine/catalog/no_downside_relics.txt'),PYTHONPATH=str(proj/'python'),
          OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',DOTNET_EnableWriteXorExecute='0',DOTNET_TieredPGO='1',PYTHONDONTWRITEBYTECODE='1')
 ev='python/tests/test_forestcraft.py::test_evaluator_commits_real_fixed_seed_results'
 whole=['python/tests','tools/remote/test_collector_relay.py','--deselect',ev]
 if role=='public':whole+=['tools/colab/test_sync_forestcraft.py','tools/test_value_probe.py','tools/test_sim_pimc.py']
 rows=[]
 for i,tests in enumerate([[ev],whole]):
  path=here/f'{role}-suite-{i}.log'
  with path.open('wb') as stream:subprocess.run([sys.executable,'-m','pytest','-q','-p','no:cacheprovider',*tests],cwd=proj,env=env,stdout=stream,stderr=subprocess.STDOUT,check=True,timeout=750)
  rows.append(path.read_text().strip().splitlines()[-1])
 n=sum(int(v.split()[0]) for v in rows);expected={'public':73,'g4':58,'tpu':54}[role]
 assert n==expected,rows
 record(role+'-suite',dict(bundle=spec['bundle'],native=spec['native'],passed=n,skipped=sum('1 skipped' in v for v in rows),rows=rows,at=time.time()))
if __name__=='__main__':
 if sys.argv[1]=='build':
  for k in ('g4','tpu'):print(k,build(k)['bundle'],flush=True)
 else:suite(sys.argv[1])
