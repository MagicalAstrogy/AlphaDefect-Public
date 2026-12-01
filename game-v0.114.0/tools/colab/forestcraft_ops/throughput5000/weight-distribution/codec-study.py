"""Compare complete, byte-exact weight deliveries with independent sender and receiver processes."""
import contextlib,hashlib,json,os,resource,shutil,statistics,struct,subprocess,sys,time,zlib
from compression import zstd
from pathlib import Path

PROJECT_ROOT = Path(
    os.environ.get("FORESTCRAFT_PROJECT_ROOT") or Path(__file__).resolve().parents[5]
).expanduser().resolve()

HERE=Path(__file__).resolve().parent
REPORT=PROJECT_ROOT / "python/runs/forestcraft_colab/performance_5000/weight-distribution"
CHUNK=256*1024
METHODS=("live-zlib-xor","shuffle-block-zstd","shuffle-update-zstd","shuffle-stream","shuffle-stream-128M","acknowledged-prefix-128M","acknowledged-block-prefix")
STREAMS={"shuffle-stream","shuffle-stream-128M"}
BLOCKS={"shuffle-block-zstd","acknowledged-block-prefix"}
PREFIX={"acknowledged-prefix-128M","acknowledged-block-prefix"}
LONG={"shuffle-stream-128M","acknowledged-prefix-128M"}
def load(p):return json.loads(p.read_text())
def put(p,v):
    q=p.with_suffix(".next");q.write_text(json.dumps(v,indent=2)+"\n");os.replace(q,p)
def digest(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def xor(a,b):
    if not b:return a
    if len(a)!=len(b):raise ValueError("delta base block size")
    return (int.from_bytes(a,"little")^int.from_bytes(b,"little")).to_bytes(len(a),"little")
def shuffle(data,reverse=False):
    n=len(data)//4;end=4*n;v=data[:end]
    if not reverse:return b"".join(v[j::4] for j in range(4))+data[end:]
    out=bytearray(end)
    for j in range(4):out[j::4]=v[j*n:(j+1)*n]
    return bytes(out)+data[end:]
def options(name):
    opt={zstd.CompressionParameter.compression_level:1}
    if name in LONG:
        opt[zstd.CompressionParameter.window_log]=27
        opt[zstd.CompressionParameter.enable_long_distance_matching]=1
    return opt
def mem():return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
def ns():return time.perf_counter_ns(),time.process_time_ns()
def elapsed(start):
    w,c=ns();return dict(wall_s=(w-start[0])/1e9,cpu_s=(c-start[1])/1e9,peak_rss_mib=mem())
def rawdict(data):return zstd.ZstdDict(data,is_raw=True).as_prefix if data else None

class Encoder:
    def __init__(self,method,where):self.method=method;self.where=where;self.stream=None
    def send(self,q):
        m=self.method;start=ns();wire=self.where/"wire.bin"
        prior=Path(q["reference"]) if q.get("reference") else None
        if q["fresh"]:self.stream=None
        with open(q["target"],"rb") as source, (prior.open("rb") if prior else contextlib.nullcontext()) as old,wire.open("wb") as dest:
            if m=="live-zlib-xor":encoder=zlib.compressobj(1)
            elif m not in BLOCKS:
                if self.stream is None or m not in STREAMS:
                    prefix=rawdict(old.read()) if m=="acknowledged-prefix-128M" and old else None
                    if old:old.seek(0)
                    self.stream=zstd.ZstdCompressor(options=options(m),zstd_dict=prefix)
                encoder=self.stream
            while data:=source.read(CHUNK):
                base=old.read(len(data)) if old and m!="acknowledged-prefix-128M" else None
                if m=="live-zlib-xor":dest.write(encoder.compress(xor(data,base)))
                elif m in BLOCKS:
                    if m=="acknowledged-block-prefix":encoded=zstd.compress(shuffle(data),level=1,zstd_dict=rawdict(shuffle(base)) if base else None)
                    else:encoded=zstd.compress(shuffle(xor(data,base)),level=1)
                    dest.write(struct.pack("<I",len(encoded)));dest.write(encoded)
                else:dest.write(encoder.compress(data if m=="acknowledged-prefix-128M" else shuffle(xor(data,base))))
            if m=="live-zlib-xor":dest.write(encoder.flush())
            elif m not in BLOCKS:
                keep=m in STREAMS and not q["finish"]
                dest.write(encoder.flush(encoder.FLUSH_BLOCK if keep else encoder.FLUSH_FRAME))
                if not keep:self.stream=None
        return dict(payload_bytes=wire.stat().st_size,**elapsed(start))

class Decoder:
    def __init__(self,method,where):
        self.method=method;self.where=where;self.stream=None
        self.active=where/"acknowledged.pt";self.tmp=where/"received.partial"
    def receive(self,q):
        m=self.method;start=ns();self.tmp.unlink(missing_ok=True)
        if q["fresh"]:self.stream=None
        size=q["size"];file=self.where/"wire.bin";valid_base=q.get("reference") is not None
        if valid_base and self.active.stat().st_size!=size:raise ValueError("receiver base size")
        sha=hashlib.sha256();pos=0;buf=bytearray()
        try:
            with (self.active.open("rb") if valid_base else contextlib.nullcontext()) as old, file.open("rb") as src,self.tmp.open("wb") as dest:
                def takes(n):
                    available=max(0,q["available"]-src.tell());return src.read(min(n,available))
                def consume(block):
                    nonlocal pos
                    if pos+len(block)>size:raise ValueError("too many decoded bytes")
                    sha.update(block);dest.write(block);pos+=len(block)
                def feed(data):
                    buf.extend(data)
                    while pos<size:
                        n=min(CHUNK,size-pos)
                        if len(buf)<n:break
                        b=bytes(buf[:n]);del buf[:n]
                        if m=="acknowledged-prefix-128M":consume(b)
                        else:
                            if m!="live-zlib-xor":b=shuffle(b,True)
                            consume(xor(b,old.read(n) if old else None))
                if m in BLOCKS:
                    while pos<size:
                        hdr=takes(4)
                        if len(hdr)!=4:raise EOFError("partial block header")
                        count=struct.unpack("<I",hdr)[0]
                        if count>CHUNK+4096:raise ValueError("block length")
                        packed=takes(count)
                        if len(packed)!=count:raise EOFError("partial block payload")
                        n=min(CHUNK,size-pos);base=old.read(n) if old else None
                        prefix=rawdict(shuffle(base)) if base and m=="acknowledged-block-prefix" else None
                        block=shuffle(zstd.decompress(packed,zstd_dict=prefix),True)
                        if len(block)!=n:raise ValueError("block shape")
                        consume(block if m=="acknowledged-block-prefix" else xor(block,base))
                elif m=="live-zlib-xor":
                    decoder=zlib.decompressobj()
                    while chunk:=takes(64*1024):
                        while True:
                            raw=decoder.decompress(chunk,CHUNK);feed(raw);chunk=decoder.unconsumed_tail
                            if not chunk and len(raw)<CHUNK:break
                    if not decoder.eof or decoder.unused_data:raise EOFError("partial zlib frame")
                else:
                    if self.stream is None or m not in STREAMS:
                        prefix=rawdict(old.read()) if m=="acknowledged-prefix-128M" and old else None
                        if old:old.seek(0)
                        self.stream=zstd.ZstdDecompressor(zstd_dict=prefix)
                    decoder=self.stream
                    while chunk:=takes(64*1024):
                        while True:
                            raw=decoder.decompress(chunk,max_length=CHUNK);feed(raw);chunk=b""
                            if decoder.needs_input or decoder.eof:break
                    if m not in STREAMS or q["finish"]:
                        if not decoder.eof or decoder.unused_data:raise EOFError("partial zstd frame")
                        self.stream=None
                if pos!=size or buf or src.tell()!=q["available"] or sha.hexdigest()!=q["digest"]:
                    raise ValueError("unverified update")
            os.replace(self.tmp,self.active);return dict(accepted=True,digest=sha.hexdigest(),bytes=pos,**elapsed(start))
        except (ValueError,EOFError,zlib.error,zstd.ZstdError) as exc:
            self.tmp.unlink(missing_ok=True);self.stream=None
            return dict(accepted=False,error=type(exc).__name__,bytes=pos,**elapsed(start))

def worker(role,method,where):
    instance=(Encoder if role=="sender" else Decoder)(method,where)
    print(json.dumps(dict(initial_rss=mem())),flush=True)
    for line in sys.stdin:
        q=json.loads(line)
        if q["op"]=="close":break
        if q["op"]=="reset":
            instance.stream=None
            if role=="receiver":
                instance.active.unlink(missing_ok=True)
                if q.get("base"):os.link(q["base"],instance.active)
            result={}
        else:result=instance.send(q) if role=="sender" else instance.receive(q)
        print(json.dumps(result),flush=True)

class Pipe:
    def __init__(self,role,method,where):
        self.proc=subprocess.Popen([sys.executable,"-u",__file__,role,method,str(where)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
        self.baseline=json.loads(self.proc.stdout.readline())["initial_rss"]
    def call(self,**q):
        self.proc.stdin.write(json.dumps(q)+"\n");self.proc.stdin.flush();line=self.proc.stdout.readline()
        if not line:raise RuntimeError("codec subprocess exited")
        return json.loads(line)
    def close(self):
        self.proc.stdin.close();self.proc.wait(timeout=20)
        if self.proc.returncode:raise RuntimeError("codec subprocess failed")

def select(records):
    groups=[];group=[]
    for v in sorted(records):
        if group and v!=group[-1]+1:groups.append(group);group=[]
        group.append(v)
    groups.append(group)
    longest=sorted((q for q in groups if len(q)>=4),key=len,reverse=True)[:2]
    assert len(longest)==2 and len(longest[0])>=8
    a=longest[0][:9];b=longest[1][:8];allv=sorted(records)
    slow=[allv[0]]
    for gap in (8,9):
        later=next(v for v in allv if v>=slow[-1]+gap);slow.append(later)
    if slow[-1]!=allv[-1]:slow.append(allv[-1])
    return [("consecutive-a",a),("consecutive-b",b),("slow",slow),("one-jump",[a[0],a[-1]]),("reconnect",[a[0],a[1],a[2],a[-1]]),("cold",[None,a[-1]])]

def study(records,method,plans):
    where=HERE/"codec-work"/method;where.mkdir(parents=True,exist_ok=True)
    sender=Pipe("sender",method,where);receiver=Pipe("receiver",method,where)
    rows=[];baseline=dict(encoder=sender.baseline,decoder=receiver.baseline)
    try:
        for scenario,chain in plans:
            old=chain[0];base=records[old]["file"] if old is not None else None
            sender.call(op="reset",base=None);receiver.call(op="reset",base=base)
            fresh=True
            for idx,target in enumerate(chain[1:]):
                broken=scenario=="reconnect" and idx==1
                entry=records[target];prior=records[old] if old is not None else None
                q=dict(op="transfer",target=entry["file"],reference=prior["file"] if prior else None,digest=entry["sha256"],size=entry["bytes"],
                       fresh=fresh,finish=idx==len(chain)-2)
                en=sender.call(**q);sent=en["payload_bytes"];available=sent//2 if broken else sent
                de=receiver.call(**q,available=available)
                row=dict(scenario=scenario,base=old,target=target,transmitted=available,attempt_payload=sent,encoded=en,decoded=de)
                if broken:
                    assert not de["accepted"] and digest(where/"acknowledged.pt")==prior["sha256"]
                    if method in STREAMS:
                        retry=dict(q,fresh=True)
                        invalid=receiver.call(**retry,available=sent)
                        assert not invalid["accepted"] and digest(where/"acknowledged.pt")==prior["sha256"]
                        row["fresh_decoder_rejected_old_continuation"]=invalid["error"]
                    # Reconnection starts fresh compression contexts at both endpoints.
                    sender.call(op="reset",base=None);receiver.call(op="reset",base=prior["file"]);fresh=True
                else:
                    assert de["accepted"] and de["digest"]==entry["sha256"];old=target;fresh=False
                rows.append(row)
            assert digest(where/"acknowledged.pt")==records[chain[-1]]["sha256"]
    finally:sender.close();receiver.close()
    for n in ("acknowledged.pt","wire.bin","received.partial"):(where/n).unlink(missing_ok=True)
    result=dict(method=method,process_baseline_rss_mib=baseline,rows=rows)
    put(REPORT/("codec-"+method+".json"),result);return result

def main():
    REPORT.mkdir(exist_ok=True)
    capture=load(HERE/"corpus/capture.json");assert capture["complete"]
    data={int(k):v for k,v in capture["snapshots"].items()};plans=select(data)
    for v in {n for _,chain in plans for n in chain if n is not None}:
        assert digest(Path(data[v]["file"]))==data[v]["sha256"]
    put(REPORT/"codec-plan.json",dict(zstd=zstd.zstd_version,zlib=zlib.ZLIB_RUNTIME_VERSION,python=sys.version,chunk_bytes=CHUNK,scenarios=dict(plans),
        snapshots={v:dict(bytes=q["bytes"],sha256=q["sha256"]) for v,q in data.items()},previous_results="../weight-slow-clients/lossless-layouts.json"))
    results={}
    for m in METHODS:
        path=REPORT/("codec-"+m+".json");result=load(path) if path.is_file() else study(data,m,plans)
        rows=result["rows"];seq=[r for r in rows if r["scenario"].startswith("consecutive")]
        report=dict(updates=len(seq),mean_payload_MB=statistics.mean(r["transmitted"] for r in seq)/1e6,
            sender_cpu_s=statistics.mean(r["encoded"]["cpu_s"] for r in seq),receiver_cpu_s=statistics.mean(r["decoded"]["cpu_s"] for r in seq),
            sender_wall_s=statistics.mean(r["encoded"]["wall_s"] for r in seq),receiver_wall_s=statistics.mean(r["decoded"]["wall_s"] for r in seq),
            max_sender_rss_mib=max(r["encoded"]["peak_rss_mib"] for r in rows),max_receiver_rss_mib=max(r["decoded"]["peak_rss_mib"] for r in rows),
            wire_by_scenario={name:sum(r["transmitted"] for r in rows if r["scenario"]==name) for name,_ in plans},
            catchup_from_fast_stream_bytes=sum(r["transmitted"] for r in rows if r["scenario"]=="consecutive-a"),
            recovery_verified=True)
        results[m]=report;put(REPORT/"codec-comparison.json",results);print(m,report,flush=True)
if __name__=="__main__":
    if len(sys.argv)==4:worker(sys.argv[1],sys.argv[2],Path(sys.argv[3]))
    else:main()
