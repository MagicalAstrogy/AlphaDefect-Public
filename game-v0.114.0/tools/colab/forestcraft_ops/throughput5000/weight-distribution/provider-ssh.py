"""Use only an authorized collector-specific, short-lived ticket and the established SSH host pin."""
import datetime
import hashlib
import io
import json
import os
import secrets
import subprocess
import sys
import tarfile
import time
from pathlib import Path

d=Path(__file__).resolve().parent;c=d.parents[1]
sys.path.insert(0,str(c/"ritsu-06161"))
from stage import remote,save,root
out=root/"python/runs/forestcraft_colab/performance_5000/weight-distribution"
top=json.loads((out/"topology-initial.json").read_text())["roles"]
allowed=("sv-elf-gpu1","sv-elf-cpu","sv-elf-cpu3")
source="/content/sv_rl/throughput5000/colab-weight-ssh"
def ssh_state(node):
    p=subprocess.run(["ssh-keygen","-F","forestcraft-"+node,"-f",str(c/"tunnel_hosts")],capture_output=True,check=True,timeout=8)
    lines=[l for l in p.stdout.splitlines() if l and not l.startswith(b"#")]
    assert lines and all(len(l.split())>=3 for l in lines)
    return b"\n".join(lines)+b"\n"
def call(code,data=b"",**fields):
    script="\n".join(k+"="+repr(v) for k,v in dict(source=source,boot=top["sv-elf"]["boot"],**fields).items())+"\n"+"""
import ctypes,hashlib,io,json,os,resource,subprocess,sys,tarfile,time
from pathlib import Path
resource.setrlimit(resource.RLIMIT_CORE,(0,0));ctypes.CDLL(None).prctl(4,0,0,0,0);os.umask(0o077)
assert Path("/proc/sys/kernel/random/boot_id").read_text().strip()==boot
w=Path(source)/node/pair
"""
    return remote("sv-elf",script+code,data,timeout=55)
def ticket(node,trial,carry=False,serving_trial=False):
    assert node in allowed
    interpreter=Path.home()/".local/share/uv/tools/google-colab-cli/bin/python"
    script="""
import contextlib,datetime,io,json,logging,resource,sys,urllib.parse
from colab_cli.auth import AuthProvider
from colab_cli.common import state
from colab_cli.commands.ssh import _build_ws_url
from colab_cli.client import COLAB_CLIENT_AGENT_HEADER
resource.setrlimit(resource.RLIMIT_CORE,(0,0))
logging.disable(logging.CRITICAL)
name=sys.argv[1]
with contextlib.redirect_stdout(io.StringIO()):
 state.auth_provider=AuthProvider.ADC
 session=state.get_session(name,ignore_missing_session=True)
assert session and session.name==name and session.token_expires_at and session.token
url=_build_ws_url(session,"proxy")
host=urllib.parse.urlsplit(session.url).hostname
assert urllib.parse.urlsplit(url).hostname==host and session.url.startswith("https://")
data=dict(node=name,boot=sys.argv[2],url=url,expected_host=host,expiry=session.token_expires_at.timestamp(),trial_seconds=int(sys.argv[3]),carry_legacy=sys.argv[4]=="carry",serving_trial=sys.argv[5]=="serving",agent_key=COLAB_CLIENT_AGENT_HEADER["key"],agent_value=COLAB_CLIENT_AGENT_HEADER["value"])
sys.stdout.buffer.write(json.dumps(data).encode())
"""
    p=subprocess.run([str(interpreter),"-I","-c",script,node,top["sv-elf"]["boot"],str(trial),"carry" if carry else "solo","serving" if serving_trial else "probe"],stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,timeout=35)
    if p.returncode:raise RuntimeError("The official client could not resolve a valid ticket for "+node)
    return p.stdout
def info(node,pair):
    return json.loads(call('''
def read(n):return json.loads((w/n).read_text()) if (w/n).is_file() else None
p=read("process.json");proc=Path("/proc")/str(p["pid"])/"cmdline" if p else None
live=bool(proc and proc.is_file() and os.fsencode(w/"colab-ssh-channel.py") in proc.read_bytes().split(bytes(1)))
print(json.dumps(dict(live=live,process=p,handshake=read("handshake.json"),ready=read("ready.json"),closed=read("closed.json"),counters=read("counters.json"))))
''',node=node,pair=pair))
def start(node,origin=47322,trial=4900,acquire_slot=None,*,serving_trial=False):
    assert node in allowed and origin in (47322,47325) and 120<=trial<=5100
    lab=out/"provider-ssh";state=lab/(node+"-current.json")
    if state.is_file():
        prev=json.loads(state.read_text())
        if info(node,prev["pair"])["live"]:return prev
    peer_boot=remote(node,"from pathlib import Path;print(Path('/proc/sys/kernel/random/boot_id').read_text().strip())").decode().strip()
    assert peer_boot==top[node]["boot"]
    pair=str(int(time.time()))+"-"+secrets.token_hex(3)
    files={"colab-ssh-channel.py":(d/"colab-ssh-channel.py").read_bytes(),"known_hosts":ssh_state(node)}
    digests={n:hashlib.sha256(v).hexdigest() for n,v in files.items()}
    buf=io.BytesIO()
    with tarfile.open(fileobj=buf,mode="w") as archive:
        for n,b in files.items():
            x=tarfile.TarInfo(n);x.size=len(b);archive.addfile(x,io.BytesIO(b))
    call('''
w.mkdir(exist_ok=False,mode=0o700,parents=True)
with tarfile.open(fileobj=io.BytesIO(sys.stdin.buffer.read())) as tf:
 assert set(tf.getnames())==set(digests)
 for n,h in digests.items():
  raw=tf.extractfile(n).read();assert hashlib.sha256(raw).hexdigest()==h
  (w/n).write_bytes(raw)
(w/"origin.json").write_text(json.dumps(dict(port=origin)))
''',buf.getvalue(),node=node,pair=pair,digests=digests,origin=origin)
    capability=ticket(node,trial,acquire_slot is not None,serving_trial)
    try:
        if acquire_slot:acquire_slot(node,pair)
        launched=json.loads(call('''
data=sys.stdin.buffer.read(65536);assert len(data)<65536
with (w/"channel.log").open("ab") as log:
 child=subprocess.Popen([sys.executable,"-I","-u",str(w/"colab-ssh-channel.py"),node,str(w)],stdin=subprocess.PIPE,stdout=log,stderr=log,start_new_session=True)
 try:child.stdin.write(data);child.stdin.close()
 finally:del data
rec=dict(pid=child.pid,started=time.time());(w/"process.json").write_text(json.dumps(rec));print(json.dumps(rec))
''',capability,node=node,pair=pair))
    finally:del capability
    end=time.monotonic()+65
    while time.monotonic()<end:
        view=info(node,pair)
        if view["ready"] or not view["live"]:break
        time.sleep(1)
    record=dict(node=node,pair=pair,collector_boot=peer_boot,launcher_boot=top["sv-elf"]["boot"],origin=origin,
        ticket_scope="named collector runtime",authorization="short-lived ticket in the learner connection process memory for this bounded trial",
        provider_url_logged=False,credential_persisted_on_learner=False,verification=view,trial_seconds=trial,at=time.time(),assets=digests)
    save(lab/(node+"-"+pair+".json"),record)
    if not view["ready"]:raise RuntimeError("Provider trial did not establish a pinned remote forward: "+str(view["handshake"]))
    save(state,record);print(node,"provider transport ready",view["ready"]["pid"],view["ready"]["ssh_pid"],flush=True)
    return record
if __name__=="__main__":start(sys.argv[1],int(sys.argv[2]) if len(sys.argv)>2 else 47322)
