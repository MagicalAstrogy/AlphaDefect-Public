"""Roll the fixed native engine on the four existing hosts and verify their actual learner intake."""
import hashlib,json,subprocess,sys,time
from pathlib import Path
from release import here,t,c,case,s,z,q,u,base,tree,read,save,sha,root,run,record
from role_stage import cpu_role,m,g4,overlay
from roll_common import credit
import cpu_roll,tpu_roll
GLADE='game-v0.114.0/python/tests/fixtures/forestcraft_glade_boss_pair.json'
CALAMITY='game-v0.114.0/python/tests/fixtures/forestcraft_calamity_rewards.json'
def checks():
 local=read(case/'verified.json');parity=read(here/'macro-parity.json');smoke=read(here/'macro-native-smoke.json')
 assert sum(c['runs'] for c in parity['cohorts'])==54 and all(c['shared_targets_exact'] for c in parity['cohorts']) and smoke['all_selected']>0
 for role,passed in [('public',73),('g4',58),('tpu',54)]:
  spec=read(here/(('g4' if role=='public' else role)+'-release.json'));test=read(here/(role+'-suite.json'))
  assert test['native']==spec['native']==local['candidate'] and test['bundle']==spec['bundle'] and test['passed']==passed
  assert spec['parent']==base('g4' if role=='public' else role)['bundle']
 return read(here/'g4-release.json')
def stage(role):
 common=checks();p=here/(role+'-preflight.json');expected=read(here/'expected-behavior.json')['g4']
 if p.is_file():
  r=read(p);assert r['native']==common['native'] and all(r['probe'][k]==expected[k] for k in ('calamity','puppets','previews'));return r
 if read(run/'archetypes_state.json')['mastered']:raise RuntimeError('Course already complete')
 payload={'native_probe.py':(q/'native_probe.py').read_bytes(),'probe_previews.py':(t/'forest-training-mix/probe_previews.py').read_bytes(),
          'probe_reward.py':(z/'probe_reward.py').read_bytes(),'probe_puppets.py':(here/'probe.py').read_bytes(),'puppet-cases.json':(here/'cases.json').read_bytes(),
          CALAMITY:(root/CALAMITY.split('/',1)[1]).read_bytes(),GLADE:(root/GLADE.split('/',1)[1]).read_bytes()}
 plan=dict(role=role,native=common['native'],old_native=common['source_native'],ritsu=read(z/(role+'-preflight.json'))['probe']['ritsu'],
           preview_expected=expected['previews'],reward_fixture=CALAMITY,reward_expected=expected['calamity'],puppet_cases=expected['puppets'],work_prefix='native-puppets-')
 if role in ('tpu','g4'):
  spec=read(here/(role+'-release.json'));folder=Path(spec['directory']);img=tree(role,spec);previous=base(role)
  payload.update({n:(img/n).read_bytes() for n in spec['changed']});payload['manifest.json']=(folder/('manifest.json' if role=='g4' else 'release.json')).read_bytes()
  payload['file-hashes.json']=(folder/'file-hashes.json').read_bytes()
  plan.update(stage=spec['runtime_stage'],source_stage=previous['runtime_stage'],parent=spec['parent'],bundle=spec['bundle'],changes=spec['changed'],file_count=spec['files'])
  if role=='g4':
   old=read(s/'g4-started.json');assert old['release']==previous['bundle'];plan.update(boot=old['boot'],pid=old['pid'])
  else:
   assert (t/'tpu-direct-serving/maintenance').is_file();plan['boot']=read(u/'host.json')['boot']
 else:
  plan.update(cpu_role(role));changed={}
  for name in ('Sts2Headless.dll','Sts2Headless.pdb'):
   f=case/'published'/name;payload[name]=f.read_bytes();changed[name]=sha(f)
  plan['changes']=changed
 plan['payload']={n:hashlib.sha256(v).hexdigest() for n,v in payload.items()};program=(q/'stage_guest.py').read_text()
 if role=='g4':node,body=m.leader,g4.remote_program(program,plan=plan)
 elif role=='tpu':node,body=m.name,m.code(program,plan=plan)
 else:node,body=role,'plan='+repr(plan)+'\n'+program
 proof=json.loads(m.remote(node,body,overlay(payload),timeout=360));assert proof['boot']==plan['boot'] and proof['native']==common['native']
 assert all(proof['probe'][k]==expected[k] for k in ('previews','calamity','puppets'))
 record(role+'-preflight',proof);return proof
def transport(role,body,*args,**kwargs):
 pre=read(here/(role+'-preflight.json'));inc=cpu_role(role);assert inc['boot']==pre['boot']
 inc.update(env={'STS2_DLL':str(Path(pre['previous_directory'])/'Sts2Headless.dll')},sha=pre['previous'])
 return credit(role,body,*args,context=dict(inc=inc,newsha=pre['native'],work_prefix='native-puppets-'),**kwargs)
def collectors():
 while not all((here/(role+'-suite.json')).is_file() for role in ('public','g4','tpu')) or not (here/'expected-behavior.json').is_file():
  if read(run/'archetypes_state.json')['mastered']:return
  time.sleep(20)
 for role in ('g4','aws','gce','tpu'):
  if read(run/'archetypes_state.json')['mastered']:return
  if role=='tpu':tpu_roll.manage(here,read(here/'tpu-release.json'),lambda:stage(role),record)
  else:
   stage(role)
   if role in ('aws','gce'):cpu_roll.main(role,receipts=here,resolve=checks,transport=transport,write=record,dropin='zzz-forestcraft-puppets.conf')
if __name__=='__main__':
 if sys.argv[1]=='collectors':collectors()
 else:stage(sys.argv[1])
