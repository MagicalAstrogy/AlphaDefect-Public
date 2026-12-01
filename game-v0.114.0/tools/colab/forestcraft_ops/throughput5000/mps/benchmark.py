"""Time two concurrent, fixed FP32 actor workloads with and without a private MPS server."""
import hashlib,json,os,pickle,subprocess,sys,time
from pathlib import Path
w=Path(__file__).resolve().parent
def save(p,v):
 tmp=p.with_suffix('.next');tmp.write_text(json.dumps(v));os.replace(tmp,p)
def load(p):return json.loads(p.read_text())
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def client(role,idx):
 import numpy as np
 import torch
 info=load(w/'bench-input.json')
 sys.path.insert(0,str(Path(info['entry']).parents[2]/'python'))
 from sts2rl.features import collate_ragged
 from sts2rl.model import PolicyValueNet,ModelConfig,load_state
 from sts2rl.actor import use_tf32
 torch.set_num_threads(1);torch.set_num_interop_threads(1);use_tf32()
 cfg=load(Path(info['config']));blob=torch.load(w/'weights.pt',weights_only=False,map_location='cpu',mmap=True)
 net=PolicyValueNet(ModelConfig(**cfg['model'])).eval().to('cuda');load_state(net,blob['state'])
 with (w/'observations.pkl').open('rb') as f:data=pickle.load(f)['data']
 assert np.all(data.header[:,0]==30)
 rng=np.random.default_rng(8184+idx);batches=[]
 for i in range(24):
  width=(2,4,8,12,16,24)[i%6]
  ids=rng.choice(len(data),width,replace=False);batches.append((len(ids),collate_ragged(data.select(ids)).to('cuda')))
 token=f'{role}-{idx}'
 with torch.no_grad():
  out=[]
  for n,b in batches:
   logits,value,phi=net.forward_phi(b)
   out.extend((logits.float().softmax(-1).contiguous().cpu().numpy().ravel(),value.float().cpu().numpy().ravel(),phi.float().cpu().numpy().ravel()))
  arr=np.concatenate(out);assert np.isfinite(arr).all();np.save(w/(token+'-output.npy'),arr)
  for _ in range(2):
   for _,b in batches:net.forward_phi(b)
   torch.cuda.synchronize()
  save(w/(token+'-ready.json'),dict(pid=os.getpid(),version=blob['version'],torch=str(torch.__version__),device=torch.cuda.get_device_name(),rows=sum(n for n,b in batches),size=arr.size))
  prev=0
  while True:
   if (w/'finish').exists():break
   cmd=w/(token+'-cmd.json')
   if not cmd.exists():time.sleep(.02);continue
   rec=load(cmd)
   if rec['seq']<=prev:time.sleep(.02);continue
   prev=rec['seq'];time.sleep(max(0.,rec['start']-time.monotonic()))
   t=time.monotonic();ct=time.process_time()
   for rep in range(rec['passes']):
    for _,b in batches:net.forward_phi(b)
   torch.cuda.synchronize()
   end=time.monotonic();save(w/(token+f'-{prev}.json'),dict(start=t,end=end,cpu=time.process_time()-ct,rows=rec['passes']*sum(n for n,b in batches),cuda_peak=int(torch.cuda.max_memory_reserved())))
  torch.cuda.synchronize()
def main():
 import numpy as np
 env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
 pipe=w/'pipe';logs=w/'daemon-logs';pipe.mkdir(mode=0o700,exist_ok=True);logs.mkdir(mode=0o700,exist_ok=True)
 private=dict(env,CUDA_MPS_PIPE_DIRECTORY=str(pipe),CUDA_MPS_LOG_DIRECTORY=str(logs))
 assert 'CUDA_MPS_PIPE_DIRECTORY' not in env
 def control(line):
  proc=subprocess.run(['nvidia-cuda-mps-control'],input=line+'\n',env=private,text=True,capture_output=True,timeout=12)
  if proc.returncode:raise RuntimeError('MPS control command failed: '+line.split()[0]+' '+proc.stderr[-250:])
  return proc.stdout.strip()
 def gpu():
  return list(map(float,subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used','--format=csv,noheader,nounits'],text=True,timeout=8).strip().split(',')))
 info=load(w/'bench-input.json');children={};results=[];samples=[];server=None;owned=False;deadline=time.monotonic()+330
 try:
  subprocess.run(['nvidia-cuda-mps-control','-d'],env=private,check=True,capture_output=True,timeout=12);owned=True
  for role in ('stock','mps'):
   for idx in (0,1):
    token=f'{role}-{idx}';out=(w/(token+'.log')).open('wb')
    children[token]=subprocess.Popen([sys.executable,'-I','-u',__file__,'client',role,str(idx)],env=private if role=='mps' else env,stdout=out,stderr=out,stdin=subprocess.DEVNULL);out.close()
  def check():
   assert time.monotonic()<deadline
   for name,p in children.items():
    if p.poll() is not None:raise RuntimeError(f'{name} exited {p.returncode} before finishing')
  while not all((w/(t+'-ready.json')).exists() for t in children):check();time.sleep(.2)
  ids=control('get_server_list').split();assert len(ids)==1;server=int(ids[0])
  connected={int(x) for x in control('get_client_list '+str(server)).split() if x.isdigit()}
  assert connected=={children['mps-0'].pid,children['mps-1'].pid},(connected,server)
  ready={k:load(w/(k+'-ready.json')) for k in children};assert len({v['version'] for v in ready.values()})==1
  accuracy={}
  for i in (0,1):
   base=np.load(w/f'stock-{i}-output.npy');other=np.load(w/f'mps-{i}-output.npy');err=float(np.abs(base-other).max());assert err<3e-5
   accuracy[str(i)]=dict(values=base.size,max_abs=err,identical=bool(np.array_equal(base,other)))
  for j,role in enumerate(('stock','mps','mps','stock','mps','stock','stock','mps'),1):
   start=time.monotonic()+.13;group=[f'{role}-{idx}' for idx in (0,1)]
   for k in group:save(w/(k+'-cmd.json'),dict(seq=j,passes=9,start=start))
   while not all((w/(t+f'-{j}.json')).is_file() for t in group):
    check();u,mem=gpu();samples.append(dict(t=time.time(),phase=j,gpu=u,mib=mem));assert mem<19*1024;time.sleep(.65)
   arms=[load(w/(t+f'-{j}.json')) for t in group];elapsed=max(a['end'] for a in arms)-min(a['start'] for a in arms);rows=sum(a['rows'] for a in arms)
   results.append(dict(role=role,phase=j,seconds=elapsed,rows=rows,inference_rows_per_second=rows/elapsed,clients=arms))
  (w/'finish').touch()
  for p in children.values():assert p.wait(timeout=30)==0
  med=lambda k:float(np.median([x['inference_rows_per_second'] for x in results if x['role']==k]))
  report=dict(info=info,input_sha256=sha(w/'observations.pkl'),weights_sha256=sha(w/'weights.pt'),ready=ready,mps_server=server,
              verified_clients=sorted(connected),actual_outputs=accuracy,paired_trials=results,stock_median=med('stock'),mps_median=med('mps'),
              ratio=med('mps')/med('stock'),telemetry=samples,peak_mib=max(s['mib'] for s in samples))
  save(w/'result.json',report)
 finally:
  (w/'finish').touch()
  for p in children.values():
   try:p.wait(timeout=12)
   except subprocess.TimeoutExpired:
    if server and p.pid in {v.pid for k,v in children.items() if k.startswith('mps-')}:
     try:control(f'terminate_client {server} {p.pid}')
     except Exception:pass
    p.terminate()
    try:p.wait(5)
    except subprocess.TimeoutExpired:p.kill();p.wait(5)
  if owned:control('quit')
if __name__=='__main__':
 if len(sys.argv)>1:client(sys.argv[2],int(sys.argv[3]))
 else:main()
