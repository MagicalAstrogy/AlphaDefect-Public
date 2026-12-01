"""Measure lossless byte layouts on actual actor checkpoints at two publication distances."""
import asyncio,collections,ctypes,hashlib,json,os,struct,sys,time,zlib
from pathlib import Path

PROJECT_ROOT = Path(
    os.environ.get("FORESTCRAFT_PROJECT_ROOT") or Path(__file__).resolve().parents[5]
).expanduser().resolve()

d=Path(__file__).resolve().parent;t=d.parent;c=t.parent;repo=PROJECT_ROOT;sys.path.insert(0,str(repo/'tools/remote'))
from collector_relay import REQUEST,RESPONSE,WeightFile,CHUNK
import numpy as np
samples=d/'checkpoints';samples.mkdir(exist_ok=True);token=bytes.fromhex((c/'bridge-token').read_text().strip());port=json.loads((c/'ports.json').read_text())['relay']
def digest(p):
 with p.open('rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
async def capture():
 reader,writer=await asyncio.open_connection('127.0.0.1',port);writer.write(token+b'D');await writer.drain()
 async def grab(minimum):
  while json.loads((d/'head.json').read_text())['version']<minimum:await asyncio.sleep(1)
  writer.write(REQUEST.pack(-1,bytes(32)));await writer.drain()
  version,delta,raw,compressed,sha=RESPONSE.unpack(await reader.readexactly(RESPONSE.size));assert not delta and version>=minimum
  block=await WeightFile.receive(reader,compressed,samples)
  unpacked=await asyncio.to_thread(block.unpack,raw,sha,False,None)
  path=samples/f'{version}.pt'
  with path.open('wb') as dst:
   for offset in range(0,raw,CHUNK):dst.write(unpacked.read_at(offset,min(CHUNK,raw-offset)))
  assert digest(path)==sha.hex()
  return dict(version=version,sha=sha.hex(),file=str(path),bytes=raw)
 try:
  first=await grab(0);second=await grab(first['version']+1);third=await grab(first['version']+10)
  return [first,second,third]
 finally:writer.close();await writer.wait_closed()
record=samples/'manifest.json'
if not record.is_file():record.write_text(json.dumps(asyncio.run(capture()),indent=2)+'\n')
checkpoints=json.loads(record.read_text())
z=ctypes.CDLL('libzstd.so.1');C=ctypes.c_size_t;P=ctypes.c_void_p
for name,args in [('ZSTD_compress',[P,C,P,C,ctypes.c_int]),('ZSTD_decompress',[P,C,P,C]),('ZSTD_compressBound',[C]),('ZSTD_isError',[C])]:
 fn=getattr(z,name);fn.argtypes=args;fn.restype=C
buf=ctypes.create_string_buffer(z.ZSTD_compressBound(CHUNK+256));decomp=ctypes.create_string_buffer(CHUNK+256)
def codec(data,decompress=False):
 if decompress:
  n=z.ZSTD_decompress(decomp,len(decomp),data,len(data));assert not z.ZSTD_isError(n);return decomp.raw[:n]
 n=z.ZSTD_compress(buf,len(buf),data,len(data),1);assert not z.ZSTD_isError(n);return buf.raw[:n]
def layout(cur,base,mode,reverse=False):
 if mode=='xor':return np.bitwise_xor(np.frombuffer(cur,'u1'),np.frombuffer(base,'u1')).tobytes()
 n=len(cur)//4;lim=4*n;tail=bytes(x^y for x,y in zip(cur[lim:],base[lim:]))
 ref=np.frombuffer(base[:lim],'<u4')
 if reverse:
  flat=np.frombuffer(cur[:lim],'u1').reshape(4,n).T.copy().view('<u4').ravel()
  if mode=='xor-shuffle':res=flat^ref
  else:
   if mode=='zigzag-shuffle':flat=(flat>>1)^np.negative(flat&1,dtype=np.uint32)
   res=flat+ref
  return res.tobytes()+tail
 arr=np.frombuffer(cur[:lim],'<u4')
 vals=arr^ref if mode=='xor-shuffle' else arr-ref
 if mode=='zigzag-shuffle':vals=(vals<<1)^np.negative(vals>>31,dtype=np.uint32)
 return vals.view('u1').reshape(n,4).T.copy().tobytes()+tail
groups=[('historical-adjacent',t/'corpus/actor-1305.pt',t/'corpus/actor-1306.pt'),('current-adjacent',Path(checkpoints[0]['file']),Path(checkpoints[1]['file'])),('current-wide',Path(checkpoints[0]['file']),Path(checkpoints[2]['file']))]
results=[]
for label,a,b in groups:
 sha=digest(b)
 for mode in ('zlib-current','xor','xor-shuffle','subtract-shuffle','zigzag-shuffle'):
  before=time.monotonic();wire=0;rows=[];encoder=zlib.compressobj(level=1) if mode=='zlib-current' else None
  with a.open('rb') as ref,b.open('rb') as target:
   while raw:=target.read(CHUNK):
    bas=ref.read(len(raw));layoutname='xor' if encoder else mode
    payload=layout(raw,bas,layoutname)
    if encoder:
     blocks=encoder.compress(payload);rows.append(blocks);wire+=len(blocks)
    else:
     blocks=codec(payload);rows.append(blocks);wire+=4+len(blocks)
   if encoder:rows.append(encoder.flush());wire+=len(rows[-1])
  enc=time.monotonic()-before;start=time.monotonic();h=hashlib.sha256()
  with a.open('rb') as ref:
   if encoder:
    decoder=zlib.decompressobj()
    for block in rows:
     delta=decoder.decompress(block)
     if delta:h.update(layout(delta,ref.read(len(delta)),'xor',True))
    assert decoder.eof
   else:
    for block in rows:
     delta=codec(block,True);h.update(layout(delta,ref.read(len(delta)),mode,True))
  dec=time.monotonic()-start;assert h.hexdigest()==sha
  results.append(dict(cohort=label,algorithm=mode,base_sha=digest(a),verified_sha=sha,raw=b.stat().st_size,wire_bytes=wire,encode_s=enc,decode_and_sha_s=dec))
  print(label,mode,wire,round(enc,3),round(dec,3),flush=True)
p=repo/'python/runs/forestcraft_colab/performance_5000/weight-slow-clients/lossless-layouts.json';p.write_text(json.dumps(dict(checkpoints=checkpoints,block_bytes=CHUNK,measurements=results),indent=2)+'\n')
