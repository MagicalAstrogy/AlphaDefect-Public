"""Check the previously used GCE collector's pinned SSH endpoint from the current G4 learner."""
import base64,hashlib,importlib,json,subprocess,time
m=importlib.import_module("tpu-control")
host=next(s.split()[1] for s in (m.c/"gce-credit/gce.conf").read_text().splitlines() if s.strip().startswith("HostName "))
state=m.current_learner();record=m.read(m.root/"python/runs/forestcraft_colab/collectors/gce-singapore/provision.json")
key=m.remote("gce",'''from pathlib import Path
print(Path("/etc/ssh/ssh_host_ed25519_key.pub").read_text().split()[1])''',timeout=25).strip().decode()
source=r'''
from pathlib import Path
import base64,hashlib,json,socket,subprocess,time
assert Path("/proc/sys/kernel/random/boot_id").read_text().strip()==boot
start=time.monotonic()
try:
 with socket.create_connection((host,22),timeout=7) as s:banner=s.recv(100).startswith(b"SSH-2.0-")
 p=subprocess.run(["ssh-keyscan","-T","6","-t","ed25519",host],capture_output=True,text=True,timeout=10)
 found=any(len(k.split())>=3 and k.split()[1]=="ssh-ed25519" and k.split()[2]==key for k in p.stdout.splitlines())
 print(json.dumps(dict(reachable=banner,host_key_matches=found,seconds=time.monotonic()-start,at=time.time())))
except (OSError,subprocess.TimeoutExpired) as e:print(json.dumps(dict(reachable=False,host_key_matches=False,error=type(e).__name__,at=time.time())))
'''
s=json.loads(m.remote(m.leader,"host="+repr(host)+"\nboot="+repr(state["boot"])+"\nkey="+repr(key)+"\n"+source,timeout=28))
s.update(source=m.leader,destination="existing GCE collector",gce_zone=record["zone"],gce_egress_guard_gib_h=record["estimate"]["guard_gib_h"],
         new_egress_role=False,authorized_key_installed=False)
m.record("g4-gce-connectivity",s);print(s)
