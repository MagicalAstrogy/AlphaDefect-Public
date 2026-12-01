"""Keep the GCE weight-only connection within the lifetime of the already scheduled GCE machine."""
import datetime
import importlib
import json
import time
from pathlib import Path

d=Path(__file__).resolve().parent
app=importlib.import_module("direct-gce")
out=app.out
def main():
    assert (out/"field-complete.json").is_file() and (out/"single-source.json").is_file()
    until=int(datetime.datetime.fromisoformat(json.loads((app.c/"gce-credit/estimate.json").read_text())["termination_utc"]).timestamp())
    assert time.time()<until
    current=app.read(out/"gce-direct-enrolment.json")
    state=json.loads(app.call("sv-elf",'''
cfg=json.loads((w/"link.json").read_text());assert cfg["source_port"]==47325 and cfg["learner_boot"]==boot
pub=(w/"link_ed25519.pub").read_text().strip()
fp=subprocess.check_output(["ssh-keygen","-lf",str(w/"link_ed25519.pub")],text=True).split()[1];assert fp==fingerprint
print(json.dumps(dict(cfg=cfg,pub=pub)))
''',fingerprint=current["fingerprint"]))
    peer=app.read(app.scope/"source.json")["peer"];stamp=datetime.datetime.fromtimestamp(until,datetime.timezone.utc).strftime("%Y%m%d%H%M%SZ")
    restricted=app.authorize(state["pub"],stamp,peer);assert restricted["restricted"] and restricted["forced_command"] and not restricted["allow_ssh_forwarding"]
    cfg=dict(state["cfg"],expires_at=until)
    app.save(app.scope/"link.json",cfg)
    app.upload("sv-elf",app.scope/"link.json","link.json")
    proof=json.loads(app.call("sv-elf",'''
import runpy
cfg=json.loads((w/"link.json").read_text())
args=runpy.run_path(str(w/"l4-channel.py"))["ssh"]("identify")
z=subprocess.run(args,capture_output=True,text=True,timeout=16,check=True)
assert z.stdout.strip()==peer and cfg["expires_at"]==until
print(json.dumps(dict(source_port=cfg["source_port"],authenticated=True,expires_at=cfg["expires_at"],boot=boot)))
''',peer=peer,until=until))
    app.save(out/"gce-serving-enrolment.json",dict(proof=proof,fingerprint=current["fingerprint"],key_scope=restricted,collector_boot=current["collector_boot"],
        expires_utc=stamp,reason="The dedicated GCE role was retained after the measured field; this restricts its existing credential to the same pinned collector and the paid VM's scheduled termination."))
    print("GCE weight-only identity verified through existing VM termination",stamp)
if __name__=="__main__":main()
