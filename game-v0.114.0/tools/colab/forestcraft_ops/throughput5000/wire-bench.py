"""Offline byte-exact codec comparison using adjacent actor snapshots and captured trajectory frames."""
import argparse
import hashlib
import json
import statistics
import struct
import tempfile
import time
import zlib
from compression import zstd
from pathlib import Path


def xor(a,b):
    assert len(a)==len(b)
    return (int.from_bytes(a,"little")^int.from_bytes(b,"little")).to_bytes(len(a),"little")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def codec(name,level):
    if name=="zlib":
        return zlib.compressobj(level),zlib.decompressobj()
    return zstd.ZstdCompressor(level=level),zstd.ZstdDecompressor()


def weights(new,base,name,level):
    pack,unpack=codec(name,level)
    rawhash=hashlib.sha256()
    elapsed=time.perf_counter()
    with tempfile.TemporaryFile(dir=new.parent) as encoded, new.open("rb") as target, base.open("rb") as old:
        while chunk:=target.read(256<<10):
            encoded.write(pack.compress(xor(chunk,old.read(len(chunk)))))
        encoded.write(pack.flush())
        encode_time=time.perf_counter()-elapsed
        size=encoded.tell()
        encoded.seek(0);old.seek(0)
        elapsed=time.perf_counter()
        while chunk:=encoded.read(64<<10):
            raw=unpack.decompress(chunk)
            rawhash.update(xor(raw,old.read(len(raw))))
        assert unpack.eof and not unpack.unused_data and old.read(1)==b""
        decode_time=time.perf_counter()-elapsed
    return size,encode_time,decode_time,rawhash.hexdigest()


def trajectories(paths,name,level):
    count=total_bytes=original=rawsize=0
    enc=dec=0.
    for p in paths:
        packet=p.read_bytes()
        assert packet[:4]==b"SLS2"
        h,s=struct.unpack_from("<QQ",packet,4)
        assert len(packet)==20+h+s
        raw=zlib.decompress(packet[20+h:])
        start=time.perf_counter()
        if name=="zlib": compressed=zlib.compress(raw,level)
        else: compressed=zstd.compress(raw,level=level)
        enc+=time.perf_counter()-start
        start=time.perf_counter()
        recovered=zlib.decompress(compressed) if name=="zlib" else zstd.decompress(compressed)
        dec+=time.perf_counter()-start
        assert recovered==raw
        rawsize+=len(raw)
        total_bytes+=20+h+len(compressed)
        original+=len(packet);count+=1
    return dict(encode_s=enc,decode_s=dec,bytes=total_bytes,original_bytes=original,frames=count,raw_bytes=rawsize)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("input",type=Path)
    ap.add_argument("output",type=Path)
    a=ap.parse_args()
    snapshots=sorted(a.input.glob("actor-*.pt"),key=lambda p:int(p.stem.split("-")[1]))
    assert len(snapshots)==2 and snapshots[0].stat().st_size==snapshots[1].stat().st_size
    assert int(snapshots[1].stem.split("-")[1])==int(snapshots[0].stem.split("-")[1])+1
    paths=sorted(a.input.glob("trajectory-*.bin"))
    assert len(paths)==32
    sha=digest(snapshots[1])
    data={}
    for name,level in [("zlib",1),("zstd",-3),("zstd",1),("zstd",3)]:
        results=[weights(snapshots[1],snapshots[0],name,level) for _ in range(3)]
        for row in results:assert row[3]==sha
        frames=[trajectories(paths,name,level) for _ in range(5)]
        data[f"{name}{level}"]=dict(weight_bytes=results[0][0],
                                    weight_encode_s=statistics.median(r[1] for r in results),
                                    weight_decode_s=statistics.median(r[2] for r in results),
                                    trajectory={k:statistics.median(r[k] for r in frames) for k in frames[0]})
    report=dict(weights={p.name:digest(p) for p in snapshots},weight_raw_bytes=snapshots[1].stat().st_size,
                trajectory_hashes={p.name:digest(p) for p in paths},results=data)
    a.output.write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(data))


if __name__=="__main__":
    main()
