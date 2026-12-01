"""Deploy on the identity returned by Compute, reconnect the existing collector channels and prove all three ranks."""
import base64,fcntl,importlib,ipaddress,shutil
from common import *

def wait_file(p,seconds):
    until=time.monotonic()+seconds
    while not p.exists() and time.monotonic()<until:time.sleep(3)
    if not p.exists():raise RuntimeError("Waiting for "+p.name)

def pins(v):
    until=time.monotonic()+300
    while time.monotonic()<until:
        try:
            data=info("compute","instances","get-guest-attributes",new,"--zone="+v["zone"],"--query-path=hostkeys/")
            rows=[(r["key"],r["value"]) for r in data if r["namespace"]=="hostkeys" and r["key"] in ("ssh-ed25519","ecdsa-sha2-nistp256","ssh-rsa")]
            if any(k=="ssh-ed25519" for k,p in rows):break
        except (RuntimeError,ValueError):pass
        time.sleep(5)
    else:raise RuntimeError("The replacement has not published its host keys in Google guest attributes")
    assert vm(new,v["zone"])["id"]==v["id"] and all(len(base64.b64decode(p,validate=True))>40 for _,p in rows)
    old_pins={r["value"] for r in read(old/"hostkeys.json")}
    assert not any(key in old_pins for _,key in rows)
    hostkeys=w/"known_hosts";hostkeys.write_text("".join("forestcraft-gce "+k+" "+p+"\n" for k,p in rows));hostkeys.chmod(0o600)
    prior=(w/"old-conf").read_text().splitlines();template=[]
    for l in prior:
        key=l.strip().split()[0] if l.strip() else ""
        if key=="HostName":l="  HostName "+str(ipaddress.ip_address(v["public_address"]))
        if key=="UserKnownHostsFile":l="  UserKnownHostsFile "+str(hostkeys)
        template.append(l)
    conf=w/"gce.conf";conf.write_text("\n".join(template)+"\n");conf.chmod(0o600)
    probe="""
import json,os,platform,subprocess,time,urllib.request
from pathlib import Path
def meta(p):
 req=urllib.request.Request('http://metadata.google.internal/computeMetadata/v1/instance/'+p,headers={'Metadata-Flavor':'Google'})
 return urllib.request.urlopen(req,timeout=5).read().decode()
dev=next(p.name for p in Path('/sys/class/net').iterdir() if p.name.startswith('en'))
print(json.dumps(dict(id=meta('id'),zone=meta('zone').split('/')[-1],name=meta('name'),boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
 architecture=platform.machine(),cpus=len(os.sched_getaffinity(0)),memory_gib=int(next(l for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemTotal:')).split()[1])/2**20,
 traffic_limit=subprocess.check_output(['tc','qdisc','show','dev',dev],text=True).splitlines(),at=time.time())))
"""
    for _ in range(45):
        try:
            q=json.loads(remote(probe,timeout=16))
            assert (q["id"],q["zone"],q["name"],q["architecture"],q["cpus"])==(v["id"],v["zone"],new,"x86_64",12)
            if any("4700Kbit" in l or "4.7Mbit" in l or "4700kbit" in l for l in q["traffic_limit"]):break
        except (RuntimeError,OSError,subprocess.SubprocessError):pass
        time.sleep(4)
    else:raise RuntimeError("Waiting for the verified SSH identity and egress cap")
    assert q["boot"]!=read(w/"source-process.json")["boot"]
    fp=subprocess.check_output(["ssh-keygen","-lf",str(hostkeys)],text=True).splitlines()
    record("host",dict(**q,provider_host_keys=[l.split()[1] for l in fp]))
    return q

def setup(v,host):
    rel=read(w/"release.json");stage=base+"/throughput5000/native-"+rel["bundle"][:12];role=stage+"/release/game-v0.114.0"
    payload="\n".join(k+"="+repr(a) for k,a in dict(base=base,stage=stage,boot=host["boot"]).items())+"\n"
    remote(payload+"""
import os,subprocess
from pathlib import Path
assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==boot
subprocess.run(['sudo','-n','install','-d','-m','0750','-o','forestcraft','-g','forestcraft',base,base+'/throughput5000',stage],check=True)
""")
    for p,dest in [(w/"runtime.tar.gz",stage+"/runtime.tar.gz"),(w/"file-hashes.json",stage+"/file-hashes.json"),(w/"release.json",stage+"/manifest.json"),
                   (old/"train-config.json",base+"/train-config.json"),(old/"health.py",base+"/health.py")]:
        has=json.loads(remote("import hashlib,json\nfrom pathlib import Path\np=Path("+repr(dest)+")\nprint(json.dumps(p.is_file() and hashlib.file_digest(p.open('rb'),'sha256').hexdigest()=="+repr(sha(p))+"))"))
        if not has:copy(p,dest,timeout=750 if p.name=="runtime.tar.gz" else 70)
    code=payload+"""
import hashlib,json,os,shutil,sys,tarfile,tempfile,time
from pathlib import Path
assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==boot
d=Path(stage);b=Path(base);idx=json.loads((d/'file-hashes.json').read_text());m=json.loads((d/'manifest.json').read_text())
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
assert sha(d/'runtime.tar.gz')==m['bundle'] and sha(b/'train-config.json')==m['config_sha']
if not (d/'release').exists():
 with tempfile.TemporaryDirectory(dir=d) as tmp:
  root=Path(tmp)/'release';root.mkdir()
  with tarfile.open(d/'runtime.tar.gz') as tf:tf.extractall(root,filter='data')
  assert all(sha(root/n)==z[0] and (root/n).stat().st_mode&0o111==z[1]&0o111 for n,z in idx.items())
  root.rename(d/'release')
assert len(idx)==m['files'] and all(sha(d/'release'/n)==s[0] for n,s in idx.items())
r=dict(bundle=m['bundle'],files=len(idx),boot=boot,native=m['native'],at=time.time());(d/'staged.json').write_text(json.dumps(r))
(b/'.forestcraft-release').write_text(m['bundle']+'\\n');print(json.dumps(r))
"""
    staged=json.loads(remote(code,timeout=160));assert staged["bundle"]==rel["bundle"]
    # Transfer only the application bridge authentication over this host-key-verified SSH connection.
    secret=c/"bridge-token";assert secret.stat().st_mode&0o077==0
    remote(payload+"""
import os,sys
from pathlib import Path
assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==boot
s=sys.stdin.buffer.read(128).strip();assert len(bytes.fromhex(s.decode()))==32
p=Path(base)/'.bridge-token';tmp=p.with_suffix('.incoming');old=os.umask(0o077)
try:tmp.write_bytes(s);tmp.chmod(0o600);tmp.replace(p)
finally:os.umask(old)
""",secret.read_bytes())
    gd=base+"/throughput5000/direct-weights-gce"
    remote("from pathlib import Path\nPath("+repr(gd)+").mkdir(mode=0o700,exist_ok=True)")
    copy(t/"weight-distribution/gce-endpoint.py",gd+"/gce-endpoint.py")
    save(w/"endpoint.json",dict(boot=host["boot"],port=47324));copy(w/"endpoint.json",gd+"/endpoint.json")
    args=list(read(w/"source-process.json")["argv"]);entry=next(i for i,a in enumerate(args) if a.endswith("/tools/remote/remote_actors.py"))
    args[entry]=role+"/tools/remote/remote_actors.py";assert args[args.index("--weight-port")+1]=="47324"
    lib=role+"/engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll";dotnet=stage+"/release/dotnet";game=role+"/game/v0.114.0"
    template=(old/"forestcraft-gce-collector.service").read_text().splitlines();lines=[]
    for line in template:
        if line.startswith("Environment=DOTNET_TieredPGO"):
            line=f"Environment=DOTNET_TieredPGO=1 DOTNET_EnableWriteXorExecute=0 DOTNET_ROOT={dotnet} STS2_DOTNET={dotnet}/dotnet"
        elif line.startswith("Environment=STS2_GAME_DIR"):
            line=f"Environment=STS2_GAME_DIR={game} STS2_DLL={lib} STS2_VOCAB={role}/engine/catalog/vocab.txt STS2_NO_DOWNSIDE_RELICS={role}/engine/catalog/no_downside_relics.txt"
        elif line.startswith("ExecStart="):line="ExecStart="+shlex.join(args)
        lines.append(line)
    (w/unit).write_text("\n".join(lines)+"\n");copy(w/unit,stage+"/"+unit)
    remote(payload+"unit="+repr(unit)+"\n"+"""
from pathlib import Path
import subprocess
assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==boot
subprocess.run(['sudo','-n','install','-m','0644',str(Path(stage)/unit),'/etc/systemd/system/'+unit],check=True)
subprocess.run(['sudo','-n','systemctl','daemon-reload'],check=True)
""")
    rec=dict(**staged,instance_id=v["id"],updated_project=role,engine_dll=lib,game_dir=game,config_sha=rel["config_sha"])
    record("active-stage",rec)
    # Preserve the old host pin for its stopped boot disk, and route only the active GCE alias to the new guest.
    tmp=old/"gce.conf.eu-pending";shutil.copyfile(w/"gce.conf",tmp);tmp.chmod(0o600);tmp.replace(old/"gce.conf")
    return rec

def local_unit(name,script):
    unit_name=name+".service"
    if subprocess.run(["systemctl","--user","is-active","--quiet",unit_name]).returncode==0:return
    if subprocess.run(["systemctl","--user","cat",unit_name],capture_output=True).returncode==0:
        subprocess.run(["systemctl","--user","start",unit_name],check=True,timeout=40)
    else:
        subprocess.run(["systemd-run","--user","--unit="+name,"--collect","-p","Restart=on-failure","-p","RestartSec=12s",
                        "/usr/bin/python3","-u",str(script)],check=True,capture_output=True,timeout=45)

def connect(v,host):
    sys.path.insert(0,str(t/"tpu-v6e1"));m=importlib.import_module("tpu-control");x=importlib.import_module("gce-own-weights")
    assert x.host==v["public_address"] and x.gce.stage["boot"]==host["boot"]
    local_unit("forestcraft-gce-tunnel",old/"tunnel.py")
    if not (w/"direct.json").is_file():
        x.enroll();channel=x.start_link();lease=read(m.w/"gce-own-weight-lease.json")
        assert channel["boot"]==lease["learner_boot"] and lease["collector_boot"]==host["boot"] and lease["receipt"]["source_restricted"]
        record("direct",dict(boot=host["boot"],learner_boot=channel["boot"],collector_port=47324,source_port=47325,
               source_restricted=True,forced_weight_command=True,lease_deadline=lease["expiry"] if "expiry" in lease else read(m.w/"gce-own-link-state.json")["until"],at=time.time()))
    until=time.monotonic()+350
    while time.monotonic()<until:
        ok=json.loads(remote("from pathlib import Path\nimport json\nprint(json.dumps(Path('/content/sv_rl/eu-deps.ready').is_file()))"))
        if ok:break
        time.sleep(5)
    else:raise RuntimeError("The new guest has not completed its CPU dependency installation")
    body="""
from pathlib import Path
import json,socket,sys,subprocess
assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==boot
sys.path.insert(0,role+'/python');from sts2rl.bridge import recv_frame
with socket.create_connection(('127.0.0.1',47321),timeout=15) as sock:
 sock.sendall(bytes.fromhex(Path('/content/sv_rl/.bridge-token').read_text().strip())+b'C?');q,_=recv_frame(sock)
assert q['nostalgic_cards'] and q['full_card_pool'] and 'FORESTCRAFT' in q['character']
print(json.dumps(dict(epoch=q['epoch'],phase=q['phase'],focus=q['focus'])))
"""
    expanded="boot="+repr(host["boot"])+"\nrole="+repr(read(w/"active-stage.json")["updated_project"])+"\n"+body
    cmd=shlex.join([base+"/.venv/bin/python","-I","-c",expanded]);rep=subprocess.run(["ssh","-F",str(w/"gce.conf"),"forestcraft-gce",cmd],capture_output=True,timeout=42)
    if rep.returncode:raise RuntimeError(rep.stderr.decode(errors="replace")[-500:])
    course=json.loads(rep.stdout)
    if not (w/"cut.json").exists():
        n=m.native(2**31,node=m.leader);assert n["native"] and n["pid"]==m.current_learner()["pid"]
        record("cut",dict(version=n["version"],learner=n["pid"],course=course,at=time.time()))
    boot=host["boot"]
    rec=json.loads(remote("boot="+repr(boot)+"\nunit="+repr(unit)+"\n"+"""
from pathlib import Path
import json,subprocess,time
assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==boot
subprocess.run(['sudo','-n','systemctl','enable','--now',unit],check=True,timeout=75)
pid=int(subprocess.check_output(['systemctl','show',unit,'-p','MainPID','--value']))
print(json.dumps(dict(pid=pid,boot=boot,at=time.time())))
"""))
    record("process",rec)
    local_unit("forestcraft-gce-monitor",old/"monitor.py")
    local_unit("forestcraft-g4-gce-weight-retention",t/"tpu-v6e1/retain-gce-own.py")

def main():
    lock=(w/"deploy.lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    wait_file(w/"created.json",330);v=read(w/"created.json")
    host=pins(v) if not (w/"host.json").exists() else read(w/"host.json")
    if not (w/"active-stage.json").exists():setup(v,host)
    if not (w/"process.json").exists():connect(v,host)
if __name__=="__main__":main()
