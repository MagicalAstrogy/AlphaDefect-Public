"""After an accepted, restorable G4 production run, release only the four fenced Colab assignments."""
import base64
import hashlib
import importlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from controller import c,d,name,out,read,remote,save
from provision import list_now,live_rates,provider
sys.path.insert(0,str(d.parent/"weight-distribution"))

def system(*args):
    if args[0]=="stop":
        units=[u for u in args[1:] if subprocess.run(["systemctl","--user","is-active","--quiet",u]).returncode==0]
        if not units:return
        args=("stop",*units)
    subprocess.run(["systemctl","--user",*args],capture_output=True,timeout=65,check=True)

def local_endpoint(node):
    code="from colab_cli.common import state;from colab_cli.auth import AuthProvider;import sys,hashlib;state.auth_provider=AuthProvider.ADC;s=state.store.get(sys.argv[1]);assert s and s.name==sys.argv[1];print(hashlib.sha256(s.endpoint.encode()).hexdigest())"
    value=subprocess.check_output([provider.cli_python,"-I","-c",code,node],timeout=20).decode().strip()
    assert len(value)==64 and all(c in "0123456789abcdef" for c in value)
    return value

def retired_target(node,expected,owner,held):
    code=r'''
from pathlib import Path
import json,os
b=Path("/content/sv_rl");assert Path("/proc/sys/kernel/random/boot_id").read_text().strip()==boot
assert (b/".forestcraft-campaign-id").read_text().strip()==tag
p=Path("/proc")/str(pid)
stat=(p/"stat").read_text().rsplit(")",1)[1].split()
assert stat[0] in ("T","t") and os.getpgid(pid)==pid
assert int((b/("forestcraft-job.pid" if primary else "collector.pid")).read_text())==pid
assert any(x.endswith(b"/train_defect.py" if primary else b"/remote_actors.py") for x in (p/"cmdline").read_bytes().split(bytes(1)))
print(json.dumps(dict(boot=boot,pid=pid,held=True)))
'''
    args=dict(boot=expected["boot"],tag=owner["tag"],pid=held["pid"],primary=node=="sv-elf")
    return json.loads(remote(node,"\n".join(k+"="+repr(v) for k,v in args.items())+"\n"+code,timeout=35))

def revoke_old_gce():
    direct=importlib.import_module("direct-gce")
    enrol=read(out.parent/"weight-distribution/gce-serving-enrolment.json")
    pub=direct.call("sv-elf",'print((w/"link_ed25519.pub").read_text().strip())').decode().strip()
    fields=pub.split();assert len(fields)==3 and fields[-1]==direct.marker
    fingerprint="SHA256:"+base64.b64encode(hashlib.sha256(base64.b64decode(fields[1])).digest()).decode().rstrip("=")
    assert fingerprint==enrol["fingerprint"]
    receipt=direct.authorize(pub,enrol["expires_utc"],remove=True)
    save(out/"old-gce-key-revoked.json",dict(fingerprint=fingerprint,receipt=receipt,at=time.time()))

def main():
    production=read(out/"canonical-throughput.json");cold=read(out/"canonical-cold-recovery.json");exam=read(out/"canonical-evaluation.json")
    accepted=read(out/"canonical-accepted.json");assert cold["version"]>accepted["boundary"] and exam["runs"]>=40
    assert production["valid_sps"]>0 and not production["retired_colab_rows"] and production["colab_cost_per_committed_row_ratio"]>0
    assert exam["version"]>accepted["boundary"] and len(read(out/"canonical-cpu-ownership.json")["actors"])==8
    old=read(d/"ownership-before-handoff.json");owner=read(c/"campaign-ownership.json");assert owner["learner_session"]==name
    previous=["sv-elf-cpu","sv-elf-cpu3","sv-elf-gpu1","sv-elf"]
    assert set(previous)==set(old["colab"]) and name not in previous
    directory=out/"old-colabs-released";directory.mkdir(exist_ok=True)
    if not (out/"pre-retirement-backup.json").exists():
        subprocess.run([sys.executable,str(d/"preserve-history.py"),*previous],check=True,timeout=680)
        saves={n:read(out/"history-preserved"/(n+".json")) for n in previous}
        assert all(s["boot"]==old["colab"][n]["boot"] and s["files"]>0 for n,s in saves.items())
        save(out/"pre-retirement-backup.json",saves)
    if not (out/"old-gce-key-revoked.json").is_file():revoke_old_gce()
    # New canonical ingress already serves the active GCE/AWS collectors. Release old legacy-port forwarders first.
    system("stop","forestcraft-weight-forward.service","forestcraft-weight-zstd-forward.service")
    (d/"compatibility-ports").touch()
    for node in previous:
        proof_file=directory/(node+".json")
        if proof_file.exists():continue
        names=list_now();detail={}
        if node in names:
            ep=local_endpoint(node)
            hold=read(out/"source-held.json") if node=="sv-elf" else read(out/"colab-standby"/(node+".json"))
            detail=retired_target(node,old["colab"][node],old,hold);assert local_endpoint(node)==ep
            if node!="sv-elf":
                suffix=node.removeprefix("sv-elf-")
                system("stop","forestcraft-colab-monitor-"+suffix+".service")
            try:provider.official(["stop","-s",node],timeout=100)
            except (OSError,RuntimeError,subprocess.SubprocessError):
                if node in list_now():raise
            detail["endpoint_sha256"]=ep
        assert node not in list_now()
        save(proof_file,dict(session=node,confirmed_absent=True,identity=detail,at=time.time()))
    system("stop","forestcraft-colab-tunnels.service","forestcraft-colab-tunnels-cpu3.service","forestcraft-colab-tunnels-gpu1.service")
    remaining=list_now();assert name in remaining and not set(remaining)&set(previous)
    owner=read(c/"campaign-ownership.json")
    for node in previous:
        if node in owner["colab"]:owner.setdefault("retired_colab",{})[node]=owner["colab"].pop(node)
    save(c/"campaign-ownership.json",owner)
    for _ in range(24):
        billing=live_rates()
        if billing["count"]==len(remaining):break
        time.sleep(5);remaining=list_now()
    assert billing["count"]==len(remaining)
    compat={read(c/"ports.json")["local"],read(c/"upstream-delta/ports.json")["forward"],read(d.parent/"weight-distribution/management/ports.json")["forward"]}
    for _ in range(15):
        links=read(d/"primary-links-state.json")
        if compat<=set(links["ports"]):break
        time.sleep(2)
    assert compat<=set(links["ports"])
    save(out/"single-colab-confirmed.json",dict(active_assignments=remaining,official_billing=billing,new_primary=name,
            learner_generation=cold["version"],configured_nodes=[name,"gce","aws"],legacy_forward_ports=sorted(compat),at=time.time()))
    print("Confirmed one campaign Colab",name,"official consumption",billing["rate"],flush=True)

if __name__=="__main__":main()
