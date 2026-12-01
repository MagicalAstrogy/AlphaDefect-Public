import concurrent.futures,importlib,json,os,sys,time
from pathlib import Path
d=Path(__file__).resolve().parent;sys.path.insert(0,str(d));census=importlib.import_module('memory-census')
out=census.out/'native-lifetime.jsonl';end=time.monotonic()+6*3600
while time.monotonic()<end:
 s=json.loads((census.root/'python/runs/forestcraft_colab/archetypes_state.json').read_text())
 if s['mastered']:break
 results={}
 with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
  futures=[pool.submit(census.sample,node) for node in census.nodes]
  for n,f in zip(census.nodes,futures):
   try:k,v=f.result();results[k]=v
   except Exception as exc:results[n]=dict(issue=type(exc).__name__)
 rec=dict(time=time.time(),nodes=results)
 with out.open('a') as f:f.write(json.dumps(rec)+'\n')
 print([(n,len(x.get('engines',[])),round(x.get('median_private_mib',0)),round(x.get('available_gib',0),1)) for n,x in results.items()],flush=True)
 for _ in range(5):
  if time.monotonic()>=end:break
  time.sleep(59)
