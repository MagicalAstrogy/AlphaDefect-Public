"""Copy only this campaign relay's verified, completed, disk-backed actor snapshots."""
import hashlib,json,os,pickletools,shutil,sys,time,zipfile
from pathlib import Path
d=Path(__file__).resolve().parent;t=d.parent;weights=d/"corpus";weights.mkdir(exist_ok=True,mode=0o700)
source=t/"slow-weights";head=source/"head.json"
def put(p,v):
    temp=p.with_suffix(".new");temp.write_text(json.dumps(v,indent=2)+"\n");os.replace(temp,p)
def digest(p):
    with p.open("rb") as file:return hashlib.file_digest(file,"sha256").hexdigest()
meta=weights/"capture.json"
if meta.is_file():report=json.loads(meta.read_text())
else:
    current=json.loads(head.read_text());report=dict(minimum=current["version"]-5,first_head=current["version"],snapshots={},began=time.time())
seen={};deadline=time.monotonic()+480
while time.monotonic()<deadline:
    current=json.loads(head.read_text());pid=current["pid"];proc=Path("/proc")/str(pid)
    assert any(a.endswith(b"/slow-weights/serve.py") for a in (proc/"cmdline").read_bytes().split(bytes(1)))
    for fd in (proc/"fd").iterdir():
        try:
            if not os.readlink(fd).startswith(str(source/"weights")+"/"):continue
            with fd.open("rb") as file:
                st=os.fstat(file.fileno());key=(st.st_dev,st.st_ino,st.st_size)
                if key in seen or not 110_000_000<st.st_size<120_000_000:continue
                with zipfile.ZipFile(file) as z:
                    entry=next(k for k in z.namelist() if k.endswith("/data.pkl"))
                    ops=iter(pickletools.genops(z.read(entry)));next(a for a in ops if a[1]=="version")
                    ver=next(arg for op,arg,_ in ops if op.name in ("BININT","BININT1","BININT2"))
                if ver>current["version"]:continue
                seen[key]=ver
                if ver<report["minimum"] or str(ver) in report["snapshots"]:continue
                dest=weights/(str(ver)+".pt");pending=dest.with_suffix(".incoming")
                file.seek(0)
                with pending.open("wb") as out:
                    shutil.copyfileobj(file,out,length=2**20)
                assert pending.stat().st_size==st.st_size
                sha=digest(pending);os.replace(pending,dest)
                report["snapshots"][str(ver)]=dict(file=str(dest),bytes=st.st_size,sha256=sha,observed=time.time())
                put(meta,report);print(ver,sha[:12],flush=True)
        except (FileNotFoundError,StopIteration,zipfile.BadZipFile):continue
    versions=sorted(map(int,report["snapshots"]))
    best=[];seq=[]
    for ver in versions:
        if seq and ver!=seq[-1]+1:seq=[]
        seq.append(ver)
        if len(seq)>len(best):best=seq.copy()
    if len(versions)>=16 and len(best)>=8 and versions[-1]-versions[0]>=16:
        report.update(longest_consecutive=best,complete=True,ended=time.time());put(meta,report);break
    time.sleep(.75)
else:
    report.update(longest_consecutive=best,complete=False,ended=time.time());put(meta,report)
