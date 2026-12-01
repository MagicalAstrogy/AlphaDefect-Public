"""Measure the real authenticated round-trip on existing actor-to-learner routes."""
import concurrent.futures
import json
import statistics
import sys
import time
from pathlib import Path

d=Path(__file__).resolve().parent;c=d.parents[1]
sys.path.insert(0,str(c/"ritsu-06161"))
from stage import remote,root,save
program = '''
import json,socket,statistics,struct,time,zlib
from pathlib import Path
b=Path("/content/sv_rl")
def exact(s,n):
 data=bytearray()
 while len(data)<n:
  block=s.recv(n-len(data))
  if not block:raise EOFError("course route closed")
  data.extend(block)
 return bytes(data)
tok=bytes.fromhex((b/".bridge-token").read_text().strip())
assert len(tok)==32
with socket.create_connection(("127.0.0.1",47321),timeout=15) as s:
 s.settimeout(10);s.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1);s.sendall(tok+b"C")
 timings=[];sizes=[]
 for _ in range(12):
  begin=time.monotonic_ns();s.sendall(b"?")
  assert exact(s,4)==b"SLS2"
  head,pay=struct.unpack("<QQ",exact(s,16));assert 0<head<100000 and pay<100000
  encoded=exact(s,head);msg=exact(s,pay);timing=(time.monotonic_ns()-begin)/1e6
  ns=struct.unpack_from("<Q",encoded,0)[0];tree=json.loads(encoded[8+ns:])
  doc=dict(tree["__d"]);assert doc["character"].endswith("FORESTCRAFT_CHARACTER") and doc["nostalgic_cards"] and doc["full_card_pool"]
  assert not zlib.decompress(msg)
  timings.append(timing);sizes.append(20+head+pay)
print(json.dumps(dict(node=node,epoch=doc["epoch"],bytes=sizes,first_including_channel_ms=timings[0],roundtrip_ms=timings[1:],
 median_ms=statistics.median(timings[1:]),min_ms=min(timings[1:]),observed=time.time())))
'''
def check(node):
    for attempt in range(3):
        try:return json.loads(remote(node,"node="+repr(node)+"\n"+program,timeout=65))
        except Exception as err:
            if attempt==2:return dict(node=node,error=type(err).__name__,reason=str(err)[-180:])
            time.sleep(5)
nodes=("sv-elf-cpu","sv-elf-cpu3","sv-elf-gpu1","gce","aws")
with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:rows=list(pool.map(check,nodes))
result=dict(probe="Repeated identical course requests on the existing authenticated training channels; no weights, trajectory data or synthetic inference were sent.",nodes=rows)
save(root/"python/runs/forestcraft_colab/performance_5000/cpu-collectors/inference-route-rtt.json",result)
for x in rows:print(x["node"],x.get("median_ms",x.get("reason")),flush=True)
