import os
import concurrent.futures,hashlib,io,json,shlex,socket,struct,subprocess,sys,time
from pathlib import Path

PROJECT_ROOT = Path(
    os.environ.get("FORESTCRAFT_PROJECT_ROOT") or Path(__file__).resolve().parents[4]
).expanduser().resolve()

d=Path(__file__).resolve().parent;c=d.parent
game=PROJECT_ROOT;sys.path.insert(0,str(game/'python'))
from sts2rl.weight_delta import MAX_SIZE,REQUEST,RESPONSE,unpack_weights
token=bytes.fromhex((c/'bridge-token').read_text().strip())
sys.path.insert(0,str(game/'tools/remote'))
from collector_relay import CHUNK, WeightFile
deadline=time.monotonic()+170
while not (d/'warm.json').exists() and time.monotonic()<deadline:time.sleep(1)
port=json.loads((d/'warm.json').read_text())['probe']
def direct(have):
 src='have='+str(have)+'\n'+r"""
import hashlib,json,socket,struct
from pathlib import Path
s=socket.create_connection(('127.0.0.1',47321),timeout=165)
with s,s.makefile('rb') as f:
 s.sendall(bytes.fromhex(Path('/content/sv_rl/.bridge-token').read_text().strip())+b'W'+struct.pack('<q',have))
 v,n=struct.unpack('<qQ',f.read(16));assert 0<n<=512<<20
 h=hashlib.sha256();left=n
 while left:
  chunk=f.read(min(left,1<<20));assert chunk;h.update(chunk);left-=len(chunk)
 print(json.dumps([v,n,h.hexdigest()]))
"""
 p=subprocess.run(['ssh','-S',str(c/'sv-elf.sock'),'-o','ProxyCommand=false','root@colab-runtime',shlex.join(['nice','-n','12','python3','-c',src])],capture_output=True,text=True,timeout=180)
 if p.returncode:raise RuntimeError(p.stderr[-240:])
 return json.loads(p.stdout)
report=[];have=-1;digest=bytes(32);base=None
with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex,socket.create_connection(('127.0.0.1',port),timeout=165) as s,s.makefile('rb') as f:
 s.sendall(token+b'D')
 for _ in range(7):
  origin=ex.submit(direct,have)
  s.sendall(REQUEST.pack(have,digest))
  v,delta,n,b,digest=RESPONSE.unpack(f.read(RESPONSE.size));assert 0<n<=MAX_SIZE and 0<b<=MAX_SIZE
  t=time.monotonic();wire=WeightFile(d)
  while len(wire)<b:
   block=f.read(min(CHUNK,b-len(wire)));assert block
   wire.write(block)
  wire.file.flush()
  data=wire.unpack(n,digest,delta,base);dt=time.monotonic()-t
  assert data.digest()==digest
  del wire
  source=origin.result()
  if source[0]==v:assert source[1:]==[n,digest.hex()]
  item=dict(version=v,delta=bool(delta),wire_bytes=b,raw_bytes=n,transfer_including_decode_s=round(dt,3),sha256=digest.hex(),direct_learner_version=source[0],direct_learner_sha256=source[2],exact_native_match=source[0]==v,finished=time.time())
  report.append(item);print(v,bool(delta),b,n,round(dt,2),item['exact_native_match'],flush=True)
  base=data;have=v
  if sum(x['delta'] and x['exact_native_match'] for x in report)>=3:break
assert sum(x['delta'] and x['exact_native_match'] for x in report)>=3
(d/'live-canary.json').write_text(json.dumps(report,indent=2)+'\n')
