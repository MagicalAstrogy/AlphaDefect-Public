"""Bootstrap and address a verified candidate through its own official SSH management session."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from locate import t,here,record,read,save,ident,leader,active,candidate,gpu_candidate,list_now
from bootstrap import unit
from prepare import c,sha
from stage import remote,ssh
from verified_upload import transfer_file


def identify(node, allocation, *, collector):
    assert node in (candidate,gpu_candidate) and bool(collector)==(node==candidate)
    expected=allocation["assigned"]
    assert node in list_now() and ident(node)==expected
    save(c/("host-generation-"+node+".json"),dict(session=node,endpoint_sha=expected["endpoint_sha"]))
    if collector:
        ingress=read(c/"selected-learner-ingress.json")
        save(c/("collector-upstream-"+node+".json"),dict(session=node,local_port=ingress["weights"],guest_port=47327,route="origin"))
    tag="tpu" if collector else "g4"
    argv=["/usr/bin/python3","-u",str(c/"tunnels.py"),node]
    if not collector:argv.append("control-only")
    unit("forestcraft-zone-"+tag+"-control",argv,here/(tag+"-control.log"))
    end=time.monotonic()+260
    while time.monotonic()<end:
        try:
            output=remote(node,r"""
from pathlib import Path
import json,os,subprocess,urllib.request,urllib.error,re
boot=Path("/proc/sys/kernel/random/boot_id").read_text().strip()
metadata=None
try:
 q=urllib.request.Request("http://metadata.google.internal/computeMetadata/v1/instance/zone",headers={"Metadata-Flavor":"Google"})
 with urllib.request.urlopen(q,timeout=3) as f:
  if f.headers.get("Metadata-Flavor")=="Google":
   s=f.read(512).decode().strip().split("/")[-1]
   if re.fullmatch(r"[a-z]+-[a-z]+[0-9]+-[a-z]",s):metadata=s
except (urllib.error.URLError,OSError):pass
gpus=subprocess.run(["sh","-c","command -v nvidia-smi"],capture_output=True,text=True)
gpu=subprocess.check_output(["nvidia-smi","--query-gpu=name,memory.total,driver_version","--format=csv,noheader,nounits"],text=True).strip() if gpus.returncode==0 else None
affinity=sorted(os.sched_getaffinity(0));physical=set()
for item in affinity:
 d=Path(f"/sys/devices/system/cpu/cpu{item}/topology")
 physical.add(((d/"physical_package_id").read_text(),(d/"core_id").read_text()))
quota=Path("/sys/fs/cgroup/cpu.max").read_text().strip().split()
usable=len(affinity) if quota[0]=="max" else min(len(affinity),float(quota[0])/float(quota[1]))
pci=[d.name for d in Path("/sys/bus/pci/devices").glob("*") if (d/"vendor").read_text().strip()=="0x1ae0" and (d/"device").read_text().strip()=="0x006f"]
mem=int(re.search(r"^MemTotal:\s*(\d+)",Path("/proc/meminfo").read_text(),re.M)[1])
print(json.dumps(dict(boot=boot,metadata_zone=metadata,cgroup=Path("/proc/self/cgroup").read_text().strip(),affinity=affinity,
        usable_vcpus=usable,physical_cores=len(physical),ram_gib=mem/2**20,v6e_pci=pci,gpu=gpu)))
""",timeout=20)
            h=json.loads(output)
            assert h["cgroup"]=="0::/"
            assert h["boot"] not in {read(t/"g4-replacement/hardware.json")["boot"],read(t/"tpu-v6e1/host.json")["boot"]}
            if collector:assert h["v6e_pci"] and expected["kind"]=="V6E1"
            else:assert "RTX PRO 6000" in (h["gpu"] or "") and expected["kind"]=="G4"
            if h["metadata_zone"] and expected["zone_from_backend"]:assert h["metadata_zone"]==expected["zone_from_backend"]
            result=dict(h,session=node,region=expected["region"],label=expected["backend_zone_code"],
                zone_from_backend=expected["zone_from_backend"],endpoint_sha=expected["endpoint_sha"],time=time.time())
            path=here/(tag+"-hardware.json")
            if path.is_file() and read(path)["endpoint_sha"]==expected["endpoint_sha"]:assert read(path)["boot"]==h["boot"]
            record(tag+"-hardware",result)
            return result
        except (OSError,RuntimeError,subprocess.SubprocessError):time.sleep(5)
    raise RuntimeError("The verified candidate did not establish its management SSH session")


def program(h,body,**params):
    tag=read(c/"campaign-ownership.json")["tag"]
    values=dict(expected_boot=h["boot"],campaign=tag,is_tpu=h["session"]==candidate,**params)
    return "\n".join(k+"="+repr(v) for k,v in values.items())+"""
from pathlib import Path
import hashlib,json,os,shutil,sys,subprocess,time
assert Path("/proc/sys/kernel/random/boot_id").read_text().strip()==expected_boot and Path("/proc/self/cgroup").read_text().strip()=="0::/"
b=Path("/content/sv_rl")
w=b/"tpu-v6e1" if is_tpu else Path("/content/forestcraft-zone-"+expected_boot[:12])
if is_tpu:
 if b.exists():
  assert (b/".forestcraft-campaign-id").read_text().strip()==campaign
 else:
  b.mkdir(mode=0o700)
  (b/".forestcraft-campaign-id").write_text(campaign+"\\n")
w.mkdir(mode=0o700,parents=True,exist_ok=True)
def sha(path):
 with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def read(path):return json.loads(path.read_bytes())
def put(path,obj):
 temp=path.with_suffix(".next");temp.write_text(json.dumps(obj));os.replace(temp,path)
"""+body


def call(h,body,data=b"",timeout=90,**params):
    return json.loads(remote(h["session"],program(h,body,**params),data,timeout=timeout))


def transfer(h,member,src):
    transfer_file(member,src,call=lambda body,**v:call(h,body,**v),
         code=lambda body,**v:program(h,body,**v),connection=ssh(h["session"]))


def install_app_token(h):
    body=(c/"bridge-token").read_bytes()
    r=call(h,"""
data=sys.stdin.buffer.read();assert len(bytes.fromhex(data.decode().strip()))==32
p=b/".bridge-token"
if p.is_file():assert p.read_bytes()==data
else:
 with os.fdopen(os.open(p,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600),"wb") as f:f.write(data)
assert p.stat().st_mode&0o077==0 and sha(p)==digest
print(json.dumps(True))
""",body,digest=hashlib.sha256(body).hexdigest())
    assert r
