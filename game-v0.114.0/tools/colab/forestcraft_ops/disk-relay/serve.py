"""Warm the verified upstream before replacing the existing loopback fanout listener."""
import asyncio,contextlib,json,os,sys,time
from pathlib import Path

PROJECT_ROOT = Path(
    os.environ.get("FORESTCRAFT_PROJECT_ROOT") or Path(__file__).resolve().parents[4]
).expanduser().resolve()

d=Path(__file__).resolve().parent;c=d.parent
sys.path.insert(0,str(PROJECT_ROOT / "tools/remote"))
from collector_relay import CollectorRelay
def save(name,data):
 t=d/(name+'.next');t.write_text(json.dumps(data,indent=2));os.replace(t,d/name)
async def main():
 ports=json.loads((c/'ports.json').read_text());delta=json.loads((c/'upstream-delta/ports.json').read_text())
 r=CollectorRelay(ports['local'],bytes.fromhex((c/'bridge-token').read_text().strip()),upstream_delta_port=delta['forward'], cache_dir=d/'files')
 pull=asyncio.create_task(r.pull_weights())
 try:
  async with await asyncio.start_server(r.serve,'127.0.0.1',0) as probe:
   if not (d/'enable').is_file():
    async with r.updated:await r.updated.wait_for(lambda:len(r.recent)>=3)
    save('warm.json',dict(pid=os.getpid(),probe=probe.sockets[0].getsockname()[1],versions=list(r.recent),digests={v:x[0].hex() for v,x in r.recent.items()},time=time.time()))
    while not (d/'enable').is_file():await asyncio.sleep(.1)
   while True:
    try:
     canonical=await asyncio.start_server(r.serve,'127.0.0.1',ports['relay'])
     break
    except OSError as e:
     if e.errno!=98:raise
     await asyncio.sleep(.1)
   async with canonical:
    save('listener.json',dict(pid=os.getpid(),port=ports['relay'],have=r.latest[0],time=time.time()))
    await canonical.serve_forever()
 finally:
  pull.cancel()
  with contextlib.suppress(asyncio.CancelledError):await pull
if __name__=='__main__':asyncio.run(main())
