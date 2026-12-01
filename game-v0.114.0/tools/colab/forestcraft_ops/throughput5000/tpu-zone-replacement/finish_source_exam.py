"""Finish the live exam and keep the incumbent peer connected until the actual transfer boundary."""
from pathlib import Path
import hashlib
import json
import os
import time
from primary_move import here,t,read,record,source,source_direct,staged_source,c

def hold_exam():
    code=(t/"shadowverse-bosses/hold_next_exam.py").read_text()
    marker='    proc = psutil.Process(plan["source_pid"])'
    assert code.count(marker)==1
    code=code.replace(marker,'    plan.update(source_pid=plan["pid"], source_birth=plan["birth"], bundle=plan["target_boot"])\n'+marker)
    code=code.replace('"gate-error.json"', '"gate-error.json","error.json","abort","resumed.json"')
    body=code.encode()
    return source("""
data=sys.stdin.buffer.read();assert hashlib.sha256(data).hexdigest()==digest
f=w/'hold-source-exam.py'
if f.exists():assert sha(f)==digest
else:f.write_bytes(data)
proof=w/'held-next-exam.json'
if not proof.is_file() and not any((w/n).exists() for n in ('error.json','fenced.json','abort','retired.json')):
 with (w/'hold-source-exam.log').open('ab') as log:
  p=subprocess.Popen([sys.executable,str(f)],stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
 for _ in range(35):
  if proof.is_file() or p.poll() is not None:break
  time.sleep(.1)
print(json.dumps(read(proof) if proof.exists() else dict(fenced=(w/'fenced.json').exists(),paused=(b/'runs/forestcraft/PAUSE').exists())))
""",body,digest=hashlib.sha256(body).hexdigest())

def main():
    original,_=staged_source()
    direct=source_direct();marker=direct/"maintenance"
    accepted=read(here/"source-gate.json")
    status=hold_exam();record("source-exam-handoff",status)
    if "source_pid" not in status:return
    assert status["source_pid"]==original["pid"] and original["boot"]==accepted["boot"]
    if marker.is_file():
        stat=marker.stat()
        # The legacy transfer gate created its own empty marker before starting.
        if marker.read_bytes()!=b"" or abs(stat.st_mtime-accepted["at"])>180:return
        row=source("""
p=read(w/'plan.json');st=read(b/'runs/forestcraft/status.json')
print(json.dumps(dict(active=st['pid']==p['pid'] and time.time()-st['time']<90 and not (w/'fenced.json').exists()
 and not (w/'error.json').exists(),version=st['version'],time=time.time())))
""")
        if row["active"] and marker.stat().st_ino==stat.st_ino:
            marker.unlink()
            record("source-direct-until-boundary",dict(old_boot=original["boot"],learner=original["pid"],
                           release=original["release"],version=row["version"],at=time.time()))
    # The standing pair supervisor will bind the new learner after its actual restore.
    while read(c/"campaign-ownership.json")["learner_session"]==read(c/"active-direct-state.json")["source"]:
        if (here/"source-fenced.json").is_file():
            fence=read(here/"source-fenced.json")
            assert fence["pid"]==original["pid"] and fence["boot"]==original["boot"]
            with marker.open("a"):pass
            record("source-direct-fenced",dict(pid=fence["pid"],version=fence["version"],at=time.time()))
            return
        phase=source("print(json.dumps(dict(error=(w/'error.json').exists(),resumed=(w/'resumed.json').exists(),closed=(w/'abort').exists())))")
        if any(phase.values()):return
        time.sleep(10)

if __name__=="__main__":main()

