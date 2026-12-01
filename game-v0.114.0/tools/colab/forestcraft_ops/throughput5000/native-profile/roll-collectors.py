"""Roll the native engine on one serving collector and attribute its new rows to a completed PPO pass."""
import argparse
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

w=Path(__file__).resolve().parent
sys.path[:0]=[str(w),str(w.parent/'hardware'),str(w.parents[1]/'ritsu-06161')]
from stage import remote,save
from window import native,run
def module(n):
 spec=importlib.util.spec_from_file_location(n.replace('-','_'),w/(n+'.py'));m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
stager=module('stage-fleet');fleet=module('fleet-inspect');out=stager.out/'rolling'
def read(p):return json.loads(p.read_text())
def change(node,direction):
 base=next(x for x in read(stager.before_path) if x['node']==node)
 staged=read(stager.out/'staged'/(node+'.json'))
 rank,actors,envs,device=base['ranks']
 desired=str(Path(staged['root'])/'game-v0.114.0/engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll')
 check=dict(node=node,boot=base['boot'],target=desired,stage_name=stager.runtime_name,bundle=stager.manifest['bundle'],before_entry=base['entry'],
            before_cfg=base['cfg_hash'],prior_override=base['override'],edition=stager.edition,rank=rank,actors=actors,envs=envs,device=device,direction=direction)
 check['codec']=read(run/'performance_5000/weight-slow-clients/aws-trajectory-compatibility.json') if node=='aws' and stager.edition=='final-room' else None
 script=r"""
from pathlib import Path
import fcntl,hashlib,json,os,shlex,subprocess,sys,time
b=Path('/content/sv_rl');w=b/'throughput5000'/stage_name
assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==boot
rec=json.loads((w/'staged.json').read_text());assert rec['bundle']==bundle and Path(target).is_file()
phase=w/direction;phase.mkdir(exist_ok=True)
def put(p,x):
 t=p.with_suffix('.next');t.write_text(json.dumps(x));os.replace(t,p)
managed=node in ('gce','aws');unit='forestcraft-'+node+'-collector.service'
def current():
 return int(subprocess.check_output(['systemctl','show',unit,'-p','MainPID','--value'])) if managed else int((b/'collector.pid').read_text())
lock=(w/'switch.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX)
pid=current();proc=Path('/proc')/str(pid);cwd=Path(os.readlink(proc/'cwd'))
args=[os.fsdecode(v) for v in (proc/'cmdline').read_bytes().split(bytes(1)) if v]
dest=phase/'started.json'
if dest.is_file():
 c=json.loads(dest.read_text());assert c['pid']==pid and c['boot']==boot
 print(json.dumps(c));sys.exit()
codec_entry=str(Path(codec['release'])/'tools/remote/remote_actors.py') if codec else None
assert (codec_entry if codec and direction=='rollback' else before_entry) in args
assert [args[args.index('--'+k)+1] for k in ('rank0','actors','envs','device')]==[rank,actors,envs,device]
cfg=cwd/args[args.index('--config')+1];assert hashlib.sha256(cfg.read_bytes()).hexdigest()==before_cfg
env=dict(os.fsdecode(v).split('=',1) for v in (proc/'environ').read_bytes().split(bytes(1)) if b'=' in v)
assert '--weight-deltas' in args and env.get('STS2_DLL')==(prior_override if direction=='apply' else target)
if node=='sv-elf-gpu1' and edition=='room-rewards':
 pair=b/'candidate/listener-canary'
 assert (rank,actors,envs,device)==('700','2','24','cuda')
 if direction=='apply':
  assert env.get('FORESTCRAFT_PAIRED_ENGINE_RANK')=='701' and str(pair/'pair-launch.py') in args
  args.remove(str(pair/'pair-launch.py'))
  for key in ('FORESTCRAFT_PAIRED_ENGINE_RANK','FORESTCRAFT_PAIRED_ENGINE_DLL','FORESTCRAFT_PAIRED_ENGINE_REPORT'):env.pop(key)
 else:
  assert str(pair/'pair-launch.py') not in args
  args.insert(args.index(before_entry),str(pair/'pair-launch.py'))
  env.update(FORESTCRAFT_PAIRED_ENGINE_RANK='701',FORESTCRAFT_PAIRED_ENGINE_DLL=str(pair/'Sts2Headless.dll'),FORESTCRAFT_PAIRED_ENGINE_REPORT=str(pair/'paired-b'))
record=dict(prior_pid=pid,boot=boot,direction=direction,entry=before_entry,rank=rank,started=time.time(),bundle=bundle)
if managed:
 conf=Path('/etc/systemd/system')/(unit+'.d')/{'listeners':'92-forestcraft-native-listeners.conf','room-rewards':'93-forestcraft-room-rewards.conf','identity-reset':'94-forestcraft-identity-lifetime.conf','final-room':'94z-forestcraft-final-room.conf'}[edition]
 body='[Service]\nEnvironment="STS2_DLL='+target+'"\n'
 if codec:
  assert codec['boot']==boot and codec['exact_header_and_decoded_array_bytes']
  assert all(hashlib.sha256((Path(codec['release'])/name).read_bytes()).hexdigest()==digest for name,digest in codec['sha256'].items())
  if direction=='apply':
   assert '--trajectory-compression-level' not in args and (b/'acceptance.complete').is_file()
   original_wrapper=next(a for a in args if a.endswith('/capture_intake.py'));assert Path(codec['launcher']).is_file()
   args[args.index(before_entry)]=codec_entry;args[args.index(original_wrapper)]=codec['launcher']
   args+=['--trajectory-compression-level','6'];record['entry']=codec_entry;record['trajectory_compression_level']=6
  else:
   assert args[args.index('--trajectory-compression-level')+1]=='6'
  assert all('\n' not in a and '\r' not in a and '%' not in a and '$' not in a for a in args)
  body+='ExecStart=\nExecStart='+shlex.join(args)+'\n'
 if direction=='apply':
  assert not conf.exists() or conf.read_text()==body
  f=phase/'native.conf';f.write_text(body)
  subprocess.run(['sudo','-n','install','-m','0644',str(f),str(conf)],check=True)
 else:
  assert conf.read_text()==body
  subprocess.run(['sudo','-n','rm','--',str(conf)],check=True)
 subprocess.run(['sudo','-n','systemctl','daemon-reload'],check=True)
 subprocess.run(['sudo','-n','systemctl','restart',unit],check=True,timeout=110)
 new=current();assert new>0 and new!=pid
else:
 assert Path('/proc/self/cgroup').read_text().strip()=='0::/' and os.getpgid(pid)==pid
 import shutil
 args[0]=shutil.which(args[0],path=env.get('PATH')) or args[0];assert os.path.samefile(args[0],proc/'exe')
 if direction=='apply':env['STS2_DLL']=target
 elif prior_override is None:env.pop('STS2_DLL')
 else:env['STS2_DLL']=prior_override
 born=(proc/'stat').read_text().rsplit(')',1)[1].split()[19]
 stop=phase/'stop-prior.py'
 stop.write_text("import os,signal,select,sys\nfrom pathlib import Path\n"
  +"pid="+str(pid)+"\np=Path('/proc')/str(pid)\n"
  +"fd=os.pidfd_open(pid)\nassert p.joinpath('stat').read_text().rsplit(')',1)[1].split()[19]=="+repr(born)+"\n"
  +"assert "+repr(os.fsencode(before_entry))+" in p.joinpath('cmdline').read_bytes().split(bytes(1))\n"
  +"signal.pidfd_send_signal(fd,signal.SIGTERM)\npoll=select.poll();poll.register(fd,select.POLLIN)\n"
  +"if not poll.poll(90000):\n signal.pidfd_send_signal(fd,signal.SIGKILL);assert poll.poll(10000)\n")
 script=phase/'collector.sh'
 script.write_text('set -euo pipefail\ncd '+shlex.quote(str(cwd))+'\nexec 8>'+shlex.quote(str(phase/'launch.lock'))+'\nflock -n 8 || exit 1\n'
  +'echo $$ > '+shlex.quote(str(phase/'next.pid'))+'\nmv '+shlex.quote(str(phase/'next.pid'))+' '+shlex.quote(str(b/'collector.pid'))+'\n'
  +shlex.join([sys.executable,str(stop)])+'\nexec 9>'+shlex.quote(str(b/'collector.lock'))+'\nflock 9\nexec '+shlex.join(args)+'\n')
 with (b/('candidate/collector.log' if node=='sv-elf-gpu1' else 'collector.log')).open('ab') as log:
  child=subprocess.Popen(['bash',str(script)],env=env,cwd=cwd,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
 new=child.pid
record['pid']=new;put(dest,record);print(json.dumps(record))
"""
 info=json.loads(remote(node,'\n'.join(k+'='+repr(v) for k,v in check.items())+'\n'+script,timeout=165))
 save(out/node/(direction+'-process.json'),info);return info
def proof(node,direction,bound,ids):
 official={}
 with (run/'log.jsonl').open('rb') as f:
  for line in f:
   if line.endswith(b'\n'):
    v=json.loads(line)
    if v['version']>=bound:official[v['version']]={k:v[k] for k in ('total_steps','epochs','remote_used','nan_skipped')}
 for a in native(bound+1)['records']:
  v=a['version'];roles=a['ranks']
  if v not in official or v-1 not in official or not all(k in roles and roles[k][0]>0 and roles[k][1]>bound for k in ids):continue
  g=official[v]
  if g['epochs']<1 or g['nan_skipped']!=0:continue
  assert a['rows']==sum(x[0] for x in roles.values())==g['total_steps']-official[v-1]['total_steps'] and g['total_steps']==a['steps']
  assert g['remote_used']==sum(x[0] for k,x in roles.items() if int(k)>=100) and a['epochs']==g['epochs'] and a['skipped']==g['nan_skipped']
  return dict(node=node,direction=direction,policy_cutoff=bound,commit=v,steps=a['steps'],rows=a['rows'],epochs=a['epochs'],source_ranks={k:roles[k] for k in ids})
def roll(node,direction):
 receipt=out/node/(direction+'-accepted.json')
 if receipt.is_file():return read(receipt)
 if direction=='apply':
  assert read(stager.out/'listener-decision.json')['decision']=='roll-to-cpu-collectors'
 if not (stager.out/'staged'/(node+'.json')).exists():stager.stage(node,stager.overlay())
 info=change(node,direction)
 before=next(x for x in read(stager.before_path) if x['node']==node);rank,n,envs,_=before['ranks']
 expected=next(v for k,v in stager.manifest['files'].items() if k.endswith('/Sts2Headless.dll')) if direction=='apply' else before['paths'][0]['sha256']
 ids=[str(int(rank)+i) for i in range(int(n))]
 boundary=out/node/(direction+'-native.json')
 end=time.monotonic()+720
 while not boundary.exists() and time.monotonic()<end:
  try:
   now=fleet.inspect(node);amount=sum(x['total'] for x in now['paths'] if x['mapped'] and x['sha256']==expected)
   if now['pid']==info['pid'] and now['entry']==info['entry'] and now['cfg_hash']==before['cfg_hash'] and amount==int(envs)*int(n):
    save(boundary,dict(native=now,cutoff=native(2**31)['version']));break
  except (OSError,RuntimeError,AssertionError,subprocess.SubprocessError,ValueError):pass
  time.sleep(12)
 if not boundary.is_file():raise RuntimeError('Live native process verification is pending on '+node)
 bound=read(boundary)['cutoff'];print(node,'native CPU workers mapped; verifying PPO after',bound,flush=True)
 end=time.monotonic()+1050
 while time.monotonic()<end:
  try:ok=proof(node,direction,bound,ids)
  except (OSError,RuntimeError,subprocess.SubprocessError,ValueError):ok=None
  if ok:
   save(receipt,ok);print(node,ok['commit'],ok['source_ranks'],flush=True);return ok
  time.sleep(20)
 raise RuntimeError('Complete fresh optimizer attribution is pending on '+node)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('nodes',nargs='+',choices=('sv-elf-cpu3','sv-elf-cpu','gce','aws','sv-elf-gpu1'));p.add_argument('--direction',choices=['apply','rollback'],default='apply');a=p.parse_args()
 for node in a.nodes:roll(node,a.direction)
