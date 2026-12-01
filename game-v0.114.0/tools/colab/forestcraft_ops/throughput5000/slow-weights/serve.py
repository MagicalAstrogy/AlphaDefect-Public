"""Warm from the existing local relay, then serve the same loopback listener using the source mirror."""
import asyncio,contextlib,json,os,sys,time
from pathlib import Path

PROJECT_ROOT = Path(
    os.environ.get("FORESTCRAFT_PROJECT_ROOT") or Path(__file__).resolve().parents[5]
).expanduser().resolve()

d=Path(__file__).resolve().parent;c=d.parents[1];repo=PROJECT_ROOT
sys.path.insert(0,str(repo/'tools/remote'));from collector_relay import CollectorRelay
def put(name,v):
 dest=d/name;tmp=dest.with_suffix('.next');tmp.write_text(json.dumps(v));os.replace(tmp,dest)
async def main():
 ports=json.loads((c/'ports.json').read_text());origin=json.loads((c/'upstream-delta/ports.json').read_text())['forward']
 activate=d/'takeover';r=CollectorRelay(ports['local'],bytes.fromhex((c/'bridge-token').read_text().strip()),upstream_delta_port=origin if activate.exists() else ports['relay'],cache_dir=d/'weights')
 async def versions():
  previous=-1
  while True:
   async with r.updated:
    await r.updated.wait_for(lambda:r.latest[0]!=previous);previous=r.latest[0]
    put('head.json',dict(pid=os.getpid(),version=previous,recent=list(r.recent),at=time.time()))
 pull=asyncio.create_task(r.pull_weights());state=asyncio.create_task(versions())
 try:
  async with await asyncio.start_server(r.serve,'127.0.0.1',0) as probe:
   put('probe.json',dict(pid=os.getpid(),port=probe.sockets[0].getsockname()[1]))
   while not activate.exists():await asyncio.sleep(.1)
   r.upstream_delta_port=origin
   put('ready-to-switch.json',dict(pid=os.getpid(),port=origin,version=r.latest[0]))
   while True:
    try:server=await asyncio.start_server(r.serve,'127.0.0.1',ports['relay']);break
    except OSError as exc:
     if exc.errno!=98:raise
     await asyncio.sleep(.1)
   async with server:
    put('serving.json',dict(pid=os.getpid(),port=ports['relay'],version=r.latest[0],at=time.time()))
    await server.serve_forever()
 finally:
  for task in (state,pull):task.cancel()
  for task in (state,pull):
   with contextlib.suppress(asyncio.CancelledError):await task
if __name__=='__main__':asyncio.run(main())
