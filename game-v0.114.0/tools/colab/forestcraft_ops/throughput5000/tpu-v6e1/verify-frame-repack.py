import asyncio,contextlib,hashlib,importlib,json,os,struct,zlib
from pathlib import Path
from frame_repack import Relay,LENGTHS,MAGIC
m=importlib.import_module("tpu-control")
async def test():
 frames=[p.read_bytes() for p in sorted((m.t/"corpus").glob("trajectory-*.bin"))];token=os.urandom(32);received=[];calls=[]
 async def sink(r,w):
  try:
   h=await r.readexactly(33);assert h[:32]==token;calls.append(h[-1:])
   if h[-1:]==b"T":
    for src in frames:
     a=await r.readexactly(20);assert a[:4]==MAGIC;cl,body=LENGTHS.unpack(a[4:]);head=await r.readexactly(cl);data=await r.readexactly(body);ll,_=LENGTHS.unpack(src[4:20])
     assert head==src[20:20+ll] and zlib.decompress(data)==zlib.decompress(src[20+ll:])
     received.append(20+len(head)+len(data))
    w.write(b"OK")
   else:w.write(await r.readexactly(7))
   await w.drain()
  finally:w.close()
 async with await asyncio.start_server(sink,"127.0.0.1",0) as target:
  relay=Relay(token,target.sockets[0].getsockname()[1])
  async with await asyncio.start_server(relay.serve,"127.0.0.1",0) as prox:
   port=prox.sockets[0].getsockname()[1]
   async def call(role,body,expect,credential=token):
    reader,writer=await asyncio.open_connection("127.0.0.1",port)
    try:
     writer.write(credential+role+body);await writer.drain()
     ans=await asyncio.wait_for(reader.read(len(expect) or 1),20);assert ans==expect
    finally:writer.close();await writer.wait_closed()
   await call(b"T",b"",b"",bytes(32))
   await asyncio.gather(call(b"T",b"".join(frames),b"OK"),*(call(role,b"fixture",b"fixture") for role in (b"C",b"Z",b"W",b"D")))
   assert len(received)==len(frames)==relay.frames and set(calls)==set((b"T",b"C",b"Z",b"W",b"D"))
   assert sum(map(len,frames))==relay.input_bytes and sum(received)==relay.output_bytes
   doc=dict(real_trajectories=len(frames),input_bytes=relay.input_bytes,output_bytes=relay.output_bytes,
            identical_metadata_and_decompressed_payloads=len(received),passthrough_roles=["W","C","Z","D"],unauthenticated_forwarded=False)
   m.record("trajectory-relay-regression",doc);print(doc)
asyncio.run(test())
