"""Serve compatible, checksum-verified snapshots after the current listener handoff."""
import asyncio
import contextlib
import json
import os
import sys
import time
from pathlib import Path

d=Path(__file__).resolve().parent
cache=d.parents[2]
sys.path.insert(0,str(d/"release/tools/remote"))
from collector_relay import CollectorRelay
def put(name,data):
    p=d/name;t=p.with_suffix(".incoming");t.write_text(json.dumps(data));os.replace(t,p)
async def main():
    sys.path.insert(0,str(cache))
    from direct_routing import workstation_data_allowed
    if not workstation_data_allowed(cache):return
    port=json.loads((cache/"ports.json").read_text())
    forward=json.loads((d/"ports.json").read_text())["forward"]
    selection=cache/"selected-learner-ingress.json"
    if selection.is_file():
        route=json.loads(selection.read_text())
        port["local"]=int(route["raw"])
        forward=int(route["weights"])
    token=bytes.fromhex((cache/"bridge-token").read_text().strip())
    r=CollectorRelay(port["local"],token,forward,d/"weights",upstream_weight_codec="zstd")
    async def track():
        last=None
        while True:
            async with r.updated:
                await r.updated.wait_for(lambda:r.latest[0]!=last);last=r.latest[0]
                put("head.json",dict(pid=os.getpid(),version=last,recent=list(r.recent),at=time.time()))
    pull=asyncio.create_task(r.pull_weights());monitor=asyncio.create_task(track())
    try:
        async with await asyncio.start_server(r.serve,"127.0.0.1",0) as probe:
            put("probe.json",dict(pid=os.getpid(),port=probe.sockets[0].getsockname()[1]))
            while not (d/"takeover").is_file():await asyncio.sleep(.1)
            while True:
                try:live=await asyncio.start_server(r.serve,"127.0.0.1",port["relay"]);break
                except OSError as exc:
                    if exc.errno!=98:raise
                    await asyncio.sleep(.1)
            async with live:
                put("serving.json",dict(pid=os.getpid(),port=port["relay"],at=time.time(),version=r.latest[0]))
                await live.serve_forever()
    finally:
        for t in (pull,monitor):t.cancel()
        for t in (pull,monitor):
            with contextlib.suppress(asyncio.CancelledError):await t
if __name__=="__main__":asyncio.run(main())
