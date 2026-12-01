"""Provision and test a host-key-pinned, command-restricted learner-to-collector weight link."""
import argparse,datetime,hashlib,importlib.util,ipaddress,json,os,shlex,struct,subprocess,sys,time,zlib
from pathlib import Path
d=Path(__file__).resolve().parent;t=d.parent;c=t.parent
sys.path.insert(0,str(c/"ritsu-06161"));from stage import remote,ssh,root,save
out=root/"python/runs/forestcraft_colab/performance_5000/weight-distribution";scope=d/"direct-gce";scope.mkdir(exist_ok=True,mode=0o700)
rd="/content/sv_rl/throughput5000/direct-weights-gce";node="gce"
read=lambda p:json.loads(p.read_text())
def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
top=read(out/"topology-initial.json");lboot=top["roles"]["sv-elf"]["boot"];gboot=top["roles"][node]["boot"]
host=next(l.split()[1] for l in (c/"gce-credit/gce.conf").read_text().splitlines() if l.strip().startswith("HostName "))
marker="forestcraft-weights-"+lboot[:10]+"-gce"
def call(name,body,**args):
    pre=dict(rd=rd,boot=lboot if name=="sv-elf" else gboot,**args)
    code="\n".join(k+"="+repr(v) for k,v in pre.items())+'''
from pathlib import Path
import hashlib,json,os,subprocess,sys,time
w=Path(rd);assert Path("/proc/sys/kernel/random/boot_id").read_text().strip()==boot
w.mkdir(parents=True,exist_ok=True,mode=0o700)
'''+body
    return remote(name,code,timeout=120)
def upload(name,path,filename):
    expected=sha(path)
    test=call(name,'''dest=w/filename
with dest.open("rb") if dest.is_file() else open(os.devnull,'rb') as f:print(dest.is_file() and hashlib.file_digest(f,'sha256').hexdigest()==expected)''',filename=filename,expected=expected)
    if test.strip()==b"True":return
    code='''from pathlib import Path
import hashlib,os,sys
w=Path(rd);assert Path("/proc/sys/kernel/random/boot_id").read_text().strip()==boot
dest=w/filename;tmp=w/(filename+".incoming");h=hashlib.sha256()
with tmp.open("wb") as f:
 while data:=sys.stdin.buffer.read(1<<20):f.write(data);h.update(data)
assert h.hexdigest()==digest;os.chmod(tmp,0o600);os.replace(tmp,dest)
'''
    vals=dict(rd=rd,filename=filename,boot=lboot if name=="sv-elf" else gboot,digest=expected)
    script="\n".join(k+"="+repr(v) for k,v in vals.items())+"\n"+code
    with path.open("rb") as src:
        cp=subprocess.run(ssh(name)+[shlex.join(["python3","-c",script])],stdin=src,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,timeout=240)
    if cp.returncode:raise RuntimeError("verified upload to "+name+" failed "+str(cp.returncode))
def authorize(pub,expiry,peer=None,remove=False):
    opts='restrict,command="/usr/bin/python3 -I -u '+rd+'/gce-endpoint.py",expiry-time="'+expiry+'"'
    if peer:opts='from="'+str(ipaddress.ip_address(peer))+'",'+opts
    assert pub.split()[0]=="ssh-ed25519" and pub.split()[-1]==marker and len(pub.split())==3
    return json.loads(call(node,'''import fcntl,tempfile
folder=Path.home()/".ssh";assert folder.is_dir() and folder.stat().st_uid==os.geteuid()
path=folder/"authorized_keys2";assert not path.is_symlink()
guard=(w/"ssh-key.lock").open("a");fcntl.flock(guard,fcntl.LOCK_EX)
old=path.read_bytes() if path.exists() else b""
if path.exists():assert path.stat().st_uid==os.geteuid()
lines=old.splitlines(keepends=True);selected=[line for line in lines if line.rstrip().endswith((" "+marker).encode())]
assert all((" "+pub).encode() in line for line in selected)
remain=b"".join(line for line in lines if line not in selected)
if not remove:
 if remain and not remain.endswith(b"\\n"):remain+=b"\\n"
 remain+=(opts+" "+pub+"\\n").encode()
if remain!=old:
 fd,tmp=tempfile.mkstemp(dir=folder,prefix=".forestcraft-weights-")
 with os.fdopen(fd,"wb") as f:f.write(remain)
 os.chmod(tmp,0o600);os.replace(tmp,path)
print(json.dumps(dict(unrelated_lines=len(lines)-len(selected),installed=not remove,restricted=opts.startswith('from='),forced_command=True,allow_ssh_forwarding=False)))
''',pub=pub,expiry=expiry,peer=peer,marker=marker,opts=opts,remove=remove))
def fixture():
    manifest=scope/"fixture.json"
    if manifest.is_file():return read(manifest)
    rec=read(d/"corpus/capture.json")["snapshots"];v0,v1=read(out/"codec-plan.json")["scenarios"]["consecutive-a"][:2]
    before=Path(rec[str(v0)]["file"]);after=Path(rec[str(v1)]["file"])
    with before.open("rb") as fin,(scope/"base.zlib").open("wb") as base,after.open("rb") as new,(scope/"sample.zlib").open("wb") as wire:
        a=zlib.compressobj(1);b=zlib.compressobj(1)
        while old:=fin.read(256<<10):
            nxt=new.read(len(old));assert len(nxt)==len(old)
            base.write(a.compress(old));wire.write(b.compress((int.from_bytes(old,"little")^int.from_bytes(nxt,"little")).to_bytes(len(old),"little")))
        base.write(a.flush());wire.write(b.flush());assert not new.read(1)
    info=dict(base=v0,target=v1,base_sha256=sha(before),target_sha256=sha(after),raw_bytes=after.stat().st_size,
              wire_sha256=sha(scope/"sample.zlib"),wire_bytes=(scope/"sample.zlib").stat().st_size)
    save(manifest,info);return info
def start():
    cfg=dict(learner_boot=lboot,node=node,host=host,alias="forestcraft-gce",user="forestcraft",source_port=47322,expires_at=int(time.time()+4*3600))
    if (scope/"link.json").is_file():cfg=read(scope/"link.json")
    else:save(scope/"link.json",cfg)
    expiry=datetime.datetime.fromtimestamp(cfg["expires_at"],datetime.timezone.utc).strftime("%Y%m%d%H%M%SZ")
    ep=dict(boot=gboot,port=47324);save(scope/"endpoint.json",ep)
    upload(node,d/"gce-endpoint.py","gce-endpoint.py");upload(node,scope/"endpoint.json","endpoint.json")
    upload("sv-elf",d/"l4-channel.py","l4-channel.py");upload("sv-elf",scope/"link.json","link.json")
    upload("sv-elf",c/"gce-credit/known_hosts","known_hosts")
    raw=call("sv-elf",'''key=w/"link_ed25519"
if not key.exists():subprocess.run(["ssh-keygen","-q","-t","ed25519","-N","","-C",marker,"-f",str(key)],check=True)
assert key.stat().st_mode&0o077==0
public=key.with_suffix(".pub");print(json.dumps(dict(public=public.read_text().strip(),fingerprint=subprocess.check_output(["ssh-keygen","-lf",str(public)],text=True).split()[1])))
''',marker=marker)
    identity=json.loads(raw);pub=identity["public"]
    if (scope/"source.json").exists():
        peer=read(scope/"source.json")["peer"]
    else:
        authorize(pub,expiry)
        s=call("sv-elf",'''import runpy
app=runpy.run_path(str(w/"l4-channel.py"));z=subprocess.run(app["ssh"]("identify"),capture_output=True,text=True,timeout=16)
if z.returncode:raise RuntimeError("pinned SSH identification failed: "+z.stderr[-230:])
print(z.stdout.strip())
''')
        peer=str(ipaddress.ip_address(s.decode().strip()));save(scope/"source.json",dict(peer=peer))
        (scope/"source.json").chmod(0o600)
    auth=authorize(pub,expiry,peer)
    verified=call("sv-elf",'''import runpy
app=runpy.run_path(str(w/"l4-channel.py"));z=subprocess.run(app["ssh"]("identify"),capture_output=True,text=True,timeout=16,check=True)
assert z.stdout.strip()==peer;print("ok")
''',peer=peer)
    assert verified.strip()==b"ok"
    rec=dict(launcher_boot=lboot,collector_boot=gboot,private_key_location="learner only",fingerprint=identity["fingerprint"],verified_host_alias=cfg["alias"],
             restrictions=auth,source_ip_restricted=True,expires_at=cfg["expires_at"],collector_port=ep["port"],source_port=cfg["source_port"])
    save(out/"gce-direct-enrolment.json",rec);print("Verified command-only learner identity and collector host key",flush=True)
    ft=fixture();upload(node,scope/"fixture.json","fixture.json");upload(node,scope/"base.zlib","base.zlib");upload("sv-elf",scope/"sample.zlib","sample.zlib")
    ok=call(node,'''import zlib
meta=json.loads((w/"fixture.json").read_text());out=w/"base.pt";tmp=w/"base.incoming"
def sha(p):
 with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
if not out.is_file() or sha(out)!=meta["base_sha256"]:
 dec=zlib.decompressobj()
 with (w/"base.zlib").open("rb") as raw,tmp.open("wb") as output:
  while chunk:=raw.read(64<<10):
   while True:
    x=dec.decompress(chunk,256<<10);output.write(x);chunk=dec.unconsumed_tail
    if not chunk and len(x)<256<<10:break
 assert dec.eof and not dec.unused_data and sha(tmp)==meta["base_sha256"];os.replace(tmp,out)
print(sha(out))
''')
    assert ok.decode().strip()==ft["base_sha256"]
    save(out/"gce-direct-frozen-fixture.json",ft)
    # The same sender procedure times the actual application-ready path on both physical sources.
    sender='''import json,subprocess,time,sys
from pathlib import Path
start=time.monotonic();p=subprocess.Popen(command,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
try:
 if p.stdout.readline()!=b"READY\\n":raise RuntimeError("receiver did not become ready: "+p.stderr.read(250).decode(errors="replace"))
 ready=time.monotonic()
 with sample.open("rb") as f:
  while q:=f.read(256<<10):p.stdin.write(q)
 p.stdin.close();result=json.loads(p.stdout.readline());p.wait(timeout=30);assert p.returncode==0
 result.update(handshake_s=ready-start,delivery_and_ack_s=time.monotonic()-ready)
 print(json.dumps(result))
finally:
 if p.poll() is None:p.terminate();p.wait()
'''
    results=[]
    for n,route in enumerate(("management","direct","direct","management","management","direct")):
        if route=="management":
            setup="from pathlib import Path\nsample=Path("+repr(str(scope/"sample.zlib"))+")\ncommand="+repr(ssh(node)+[shlex.join(["/usr/bin/python3","-I","-u",rd+"/gce-endpoint.py","sample"])])+"\n"
            result=json.loads(subprocess.check_output([sys.executable,"-c",setup+sender],timeout=65))
        else:
            result=json.loads(call("sv-elf","import runpy\napp=runpy.run_path(str(w/'l4-channel.py'));command=app['ssh']('sample');sample=w/'sample.zlib'\n"+sender))
        assert result["target_sha256"]==ft["target_sha256"] and result["wire_bytes"]==ft["wire_bytes"]
        peer_seen=result.pop("peer")[0]
        if route=="direct":assert peer_seen==peer
        result.update(route=route,sequence=n);results.append(result)
        save(out/"gce-direct-paired-transfers.json",dict(fixture=ft,measurements=results,completed=len(results)==6))
        print(route,"matched frozen delta",round(result["receive_s"],3),round(result["delivery_and_ack_s"],3),flush=True)
    live=json.loads(call("sv-elf",'''import fcntl
lock=(w/"enqueue.lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX)
file=w/"supervisor.json"
if file.is_file():
 s=json.loads(file.read_text());p=Path("/proc")/str(s["pid"])/"cmdline"
 if p.is_file() and os.fsencode(w/"l4-channel.py") in p.read_bytes().split(bytes(1)):print(json.dumps(s));sys.exit()
with (w/"link.log").open("ab") as log:
 p=subprocess.Popen([sys.executable,"-I","-u",str(w/"l4-channel.py")],cwd=w,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
s=dict(pid=p.pid,started=time.time());file.write_text(json.dumps(s));print(json.dumps(s))
'''))
    save(out/"gce-direct-supervisor.json",live);print("Authenticated live weight endpoint",live["pid"],flush=True)
if __name__=="__main__":start()
