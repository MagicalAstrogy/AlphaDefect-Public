import asyncio,contextlib,hashlib,json,os,socket,struct,subprocess,sys,time
from pathlib import Path

PROJECT_ROOT = Path(
    os.environ.get("FORESTCRAFT_PROJECT_ROOT") or Path(__file__).resolve().parents[5]
).expanduser().resolve()

d=Path(__file__).resolve().parent;c=d.parents[1];repo=PROJECT_ROOT;sys.path.insert(0,str(repo/'tools/remote'));from collector_relay import WeightFile,REQUEST,RESPONSE,MAX_SIZE
sys.path.insert(0,str(c/'ritsu-06161'));from stage import save
old='forestcraft-weight-relay-disk.service';new='forestcraft-weight-relay-pinned.service';port=json.loads((c/'ports.json').read_text())['relay'];out=repo/'python/runs/forestcraft_colab/performance_5000/weight-slow-clients'
def read(p):return json.loads(p.read_text())
def prop(unit,k):return subprocess.check_output(['systemctl','--user','show',unit,'-p',k,'--value'],text=True).strip()
def run(unit,script,log):
 if subprocess.run(['systemctl','--user','is-active','--quiet',unit]).returncode==0:return
 subprocess.run(['systemd-run','--user','--unit='+unit,'--collect','-p','Restart=on-failure','-p','RestartSec=3s','-p','MemoryHigh=288M','-p','MemoryMax=320M',
  '-p','StandardOutput=append:'+str(log),'-p','StandardError=append:'+str(log),'--setenv=MALLOC_ARENA_MAX=2','/usr/bin/python3','-u',str(script)],capture_output=True,check=True)
def course(p):
 with socket.create_connection(('127.0.0.1',p),timeout=12) as s,s.makefile('rb') as f:
  s.sendall(bytes.fromhex((c/'bridge-token').read_text().strip())+b'C?');h=f.read(20);assert h[:4]==b'SLS2';a,b=struct.unpack('<QQ',h[4:]);assert max(a,b)<2**20
  head=f.read(a);f.read(b);n=struct.unpack_from('<Q',head)[0];v=dict(json.loads(head[8+n:])['__d']);assert v['full_card_pool'] and v['nostalgic_cards'] and v['character'].endswith('FORESTCRAFT_CHARACTER')
  return {k:v[k] for k in ('epoch','phase','focus','character')}
async def qualification(probe):
 reader,writer=await asyncio.open_connection('127.0.0.1',probe)
 token=bytes.fromhex((c/'bridge-token').read_text().strip());writer.write(token+b'D')
 async def fetch(last,sha,base,expect):
  writer.write(REQUEST.pack(last,sha));await writer.drain();v,delta,size,wire,digest=RESPONSE.unpack(await reader.readexactly(RESPONSE.size))
  assert 0<size<=MAX_SIZE and 0<wire<=MAX_SIZE and bool(delta)==expect
  t=time.monotonic();data=await WeightFile.receive(reader,wire,d/'probe-files')
  decoded=await asyncio.to_thread(data.unpack,size,digest,delta,base)
  return v,digest,decoded,dict(version=v,delta=bool(delta),raw=size,wire=wire,seconds=time.monotonic()-t,sha256=digest.hex())
 try:
  v,hash0,base,first=await fetch(-1,bytes(32),None,False)
  while not (d/'head.json').exists() or v in read(d/'head.json')['recent']:await asyncio.sleep(1)
  versions=read(d/'head.json')['recent'];assert min(versions)>v
  v1,hash1,_,second=await fetch(v,hash0,base,True);assert v1>v
  return dict(first=first,second=second,shared_history_before_request=versions)
 finally:writer.close();await writer.wait_closed()
def wait_file(p,seconds):
 end=time.monotonic()+seconds
 while not p.is_file() and time.monotonic()<end:time.sleep(.1)
 if not p.is_file():raise TimeoutError(p.name)
 return read(p)
def main():
 assert '2 passed' in (d/'after.log').read_text() and '1 failed' in (d/'before.log').read_text()
 assert not (d/'takeover').exists() and not (out/'switch.json').is_file()
 source=read(repo/'python/runs/forestcraft_colab/performance_5000/native-identity/aws-path-refresh.json')['source_before']
 assert source['seconds']>100 and not source['delta']
 oldpid=int(prop(old,'MainPID'));assert oldpid>0
 (d/'probe-files').mkdir(mode=0o700,exist_ok=True);run(new,d/'serve.py',d/'active.log')
 switched=False
 try:
  probe=wait_file(d/'probe.json',35);assert int(prop(new,'MainPID'))==probe['pid']
  testing=asyncio.run(asyncio.wait_for(qualification(probe['port']),480))
  save(out/'real-evicted-base.json',testing)
  assert course(probe['port'])==course(port);(d/'takeover').write_text('use independent canonical source forward\n')
  ready=wait_file(d/'ready-to-switch.json',15);assert ready['pid']==probe['pid'] and ready['version']>=testing['second']['version']
  assert int(prop(old,'MainPID'))==oldpid;switched=True
  # A no-block stop lets the standby bind as soon as the old listener closes.
  subprocess.run(['systemctl','--user','stop','--no-block',old],check=True)
  serving=wait_file(d/'serving.json',30);assert serving['pid']==probe['pid'] and serving['port']==port
  state=course(port)
  for _ in range(120):
   head=read(d/'head.json')
   if head['version']>ready['version'] and time.time()-head['at']<30:break
   time.sleep(1)
  else:raise RuntimeError('New relay did not receive from the canonical forward')
  save(out/'switch.json',dict(old_pid=oldpid,new_pid=serving['pid'],port=port,qualification=testing,head=head,course=state,mode='local-warm-then-original-authorized-Colab-upstream',time=time.time(),unchanged_learner=read(repo/'python/runs/forestcraft_colab/performance_5000/native-identity/switch.json')['new_pid']))
  print('Retained verified slow-client base, canonical listener active, upstream advanced to',head['version'],flush=True)
 except BaseException:
  subprocess.run(['systemctl','--user','stop','--no-block',new],check=False)
  if switched:
   for _ in range(30):
    if prop(new,'ActiveState') not in ('active','deactivating'):break
    time.sleep(.5)
   run(old,c/'disk-relay/serve.py',c/'disk-relay/active.log')
  raise
if __name__=='__main__':main()
