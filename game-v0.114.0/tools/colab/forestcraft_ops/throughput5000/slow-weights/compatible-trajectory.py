"""Compare encoders readable by the deployed learner's unmodified SLS2/zlib decoder."""
import argparse
import ctypes
import ctypes.util
import hashlib
import json
import random
import statistics
import struct
import time
import zlib
from pathlib import Path

p=argparse.ArgumentParser()
p.add_argument("directory",type=Path)
p.add_argument("output",type=Path)
a=p.parse_args()
frames=[]
for path in sorted(a.directory.glob("trajectory-*.bin")):
    packet=path.read_bytes()
    hlen,plen=struct.unpack_from("<QQ",packet,4)
    offset=20+hlen
    assert packet[:4]==b"SLS2" and len(packet)==offset+plen
    raw=zlib.decompress(packet[offset:])
    frames.append((offset,raw,hashlib.sha256(packet).hexdigest(),plen))
assert len(frames)==32
algos={f"zlib-{level}": lambda data,k=level:zlib.compress(data,k) for level in (1,2,3,4,5,6,9)}
lib=ctypes.util.find_library("deflate")
if lib:
    api=ctypes.CDLL(lib)
    ptr=ctypes.c_void_p;size=ctypes.c_size_t
    new=api.libdeflate_alloc_compressor;new.argtypes=[ctypes.c_int];new.restype=ptr
    compress=api.libdeflate_zlib_compress;compress.argtypes=[ptr,ptr,size,ptr,size];compress.restype=size
    bound=api.libdeflate_zlib_compress_bound;bound.argtypes=[ptr,size];bound.restype=size
    release=api.libdeflate_free_compressor;release.argtypes=[ptr];release.restype=None
    clients=[]
    def packed(data,client):
        cap=bound(client,len(data));dest=ctypes.create_string_buffer(cap)
        n=compress(client,data,len(data),dest,cap)
        if not n:raise RuntimeError("libdeflate output failed")
        return dest[:n]
    for level in (1,2,3,4,6,9):
        handle=new(level);assert handle;clients.append(handle)
        algos[f"libdeflate-{level}"]=lambda data,h=handle:packed(data,h)
rng=random.Random(134959)
results={k:[] for k in algos}
for j in range(6):
    methods=list(algos);rng.shuffle(methods)
    order=frames.copy();rng.shuffle(order)
    for name in methods:
        enc=dec=wall=wire=0
        for header,raw,_,_ in order:
            t=time.thread_time_ns();start=time.perf_counter_ns()
            comp=algos[name](raw)
            done=time.thread_time_ns()
            wall+=time.perf_counter_ns()-start;enc+=done-t
            decoded=zlib.decompress(comp)
            dec+=time.thread_time_ns()-done
            assert decoded==raw
            wire+=header+len(comp)
        if j:results[name].append(dict(encode_cpu_s=enc/1e9,decode_cpu_s=dec/1e9,encode_wall_s=wall/1e9,bytes=wire))
if lib:
    for client in clients:release(client)
data=dict(frames=len(frames),frame_hashes=[q[2] for q in frames],input_bytes=sum(len(q[1]) for q in frames),
          captured_wire_bytes=sum(q[0]+q[3] for q in frames),zlib_runtime=zlib.ZLIB_RUNTIME_VERSION,
          optional_libdeflate=lib,legacy_decoder="zlib.decompress",verified_bit_exact=True,
          summary={k:{field:statistics.median(v[field] for v in arm) for field in arm[0]} for k,arm in results.items()},blocks=results)
tmp=a.output.with_suffix(".new");tmp.write_text(json.dumps(data,indent=2)+"\n");tmp.replace(a.output)
for name,row in data["summary"].items():
    print(name,int(row["bytes"]),round(1000*row["encode_cpu_s"],1),flush=True)
