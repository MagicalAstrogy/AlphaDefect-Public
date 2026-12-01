"""Measure byte and bit transposition on genuine lossless actor updates."""
import os
import hashlib
import json
import statistics
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from backports import zstd

CACHE_HOME = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache").expanduser()
CAMPAIGN_CACHE = Path(os.environ.get("FORESTCRAFT_CACHE_DIR") or CACHE_HOME / "forestcraft-colab-v30").expanduser().resolve()

root=CAMPAIGN_CACHE / "throughput5000/weight-distribution"
corpus=root/"corpus"
block=256<<10

def transpose(a, unit, inverse):
    if not a.size:
        return a.tobytes()
    if unit=="byte":
        return (a.reshape(4,-1).T if inverse else a.reshape(-1,4).T).copy().tobytes()
    # Each of the 32 bit planes is stored contiguously within a complete group of eight words.
    n=a.size//32*32
    if not n:
        return a.tobytes()
    if inverse:
        planes=np.unpackbits(a[:n].reshape(32,-1),axis=1,bitorder="little")
        body=np.packbits(planes.T.copy().reshape(-1,8),axis=1,bitorder="little").tobytes()
    else:
        planes=np.unpackbits(a[:n].reshape(-1,4),axis=1,bitorder="little")
        body=np.packbits(planes.T,axis=1,bitorder="little").tobytes()
    return body+a[n:].tobytes()

def transform(data,before,mode,inverse):
    words=len(data)//4
    stop=words*4
    shape,unit=mode.split("-")
    if inverse:data=transpose(np.frombuffer(data[:stop],np.uint8),unit,True)+data[stop:]
    x=np.frombuffer(data[:stop],"<u4")
    base=np.frombuffer(before[:stop],"<u4")
    if shape=="xor":out=x^base
    elif inverse:out=base+((x>>1)^(-(x&1)))
    else:
        diff=x-base
        out=(diff<<1) ^ (-(diff>>31))
    tail=bytes(x^y for x,y in zip(data[stop:],before[stop:]))
    return (out.tobytes() if inverse else transpose(out.view(np.uint8),unit,False))+tail

def run(base,target,mode):
    ti=time.perf_counter()
    new=corpus/f"{target}.pt";old=corpus/f"{base}.pt"
    h=hashlib.sha256()
    with old.open("rb") as previous, new.open("rb") as current, tempfile.TemporaryFile() as file:
        enc=zstd.ZstdCompressor(level=1)
        while chunk:=current.read(block):
            old_chunk=previous.read(len(chunk))
            assert len(old_chunk)==len(chunk)
            file.write(enc.compress(transform(chunk,old_chunk,mode,False)))
            h.update(chunk)
        assert not previous.read(1)
        file.write(enc.flush());size=file.tell();et=time.perf_counter()
        file.seek(0); previous.seek(0);dec=zstd.ZstdDecompressor()
        rebuilt=hashlib.sha256();buf=bytearray();count=0;total=new.stat().st_size
        while compressed:=file.read(64<<10):
            buf.extend(dec.decompress(compressed))
            while count<total and len(buf)>=min(block,total-count):
                n=min(block,total-count);recovered=transform(bytes(buf[:n]),previous.read(n),mode,True)
                del buf[:n];count+=len(recovered);rebuilt.update(recovered)
        assert dec.eof and not dec.unused_data and not buf and count==total and h.digest()==rebuilt.digest()
    return dict(base=base,target=target,mode=mode,wire=size,raw=total,sha=h.hexdigest(),
                encode_hash_s=round(et-ti,4),decode_hash_s=round(time.perf_counter()-et,4))

if __name__=="__main__":
    cases=[(3535,3536),(3544,3554),(3562,3569)]
    for a,b in cases:
        for m in ("xor-byte","xor-bit","zigzag-byte","zigzag-bit"):
            print(json.dumps(run(a,b,m)),flush=True)
