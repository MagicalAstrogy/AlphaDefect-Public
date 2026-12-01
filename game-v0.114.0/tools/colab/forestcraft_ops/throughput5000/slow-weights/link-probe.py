"""Measure independent authorized SSH streams to the same serving collection machines."""
import concurrent.futures,hashlib,json,os,random,select,shlex,subprocess,sys,time
from pathlib import Path
d=Path(__file__).resolve().parent;c=d.parents[1];sys.path.insert(0,str(c/'ritsu-06161'));from stage import ssh,root,save
payload=random.Random(786221).randbytes(6*2**20);expected=hashlib.sha256(payload).hexdigest()
script="import hashlib,sys,time,json\nprint('ready',flush=True)\na=time.monotonic();s=sys.stdin.buffer.read();print(json.dumps([len(s),hashlib.sha256(s).hexdigest(),time.monotonic()-a]),flush=True)"
def probe(node):
 args=ssh(node)
 p=subprocess.Popen([*args,shlex.join(['python3','-c',script])],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL)
 try:
  assert select.select([p.stdout],[],[],15)[0] and p.stdout.readline().strip()==b'ready'
  tm=time.monotonic();out,_=p.communicate(input=payload,timeout=65);wall=time.monotonic()-tm
  assert p.returncode==0
  size,sha,remote=json.loads(out.splitlines()[-1]);assert size==len(payload) and sha==expected
  return dict(node=node,bytes=size,seconds=wall,mib_per_second=size/wall/2**20,receive_seconds=remote,time=time.time())
 finally:
  if p.poll() is None:p.kill();p.wait()
results=[]
# Test a single new stream first. Then test concurrent streams to see whether an individual flow is constrained.
for nodes in [('gce',),('aws',),('aws','aws','aws')]:
 with concurrent.futures.ThreadPoolExecutor(max_workers=len(nodes)) as pool:results.append(list(pool.map(probe,nodes)))
 print([(x['node'],round(x['mib_per_second'],2)) for x in results[-1]],flush=True)
save(root/'python/runs/forestcraft_colab/performance_5000/native-identity/aws-independent-links.json',dict(groups=results))
