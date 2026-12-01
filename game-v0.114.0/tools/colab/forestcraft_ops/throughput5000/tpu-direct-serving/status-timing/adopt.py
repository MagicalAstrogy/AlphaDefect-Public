"""Reload only the desktop status reader on the existing training connection."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
d=Path(__file__).resolve().parent
sys.path.insert(0,str(d.parent))
import serving as s
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
evidence=json.loads((d/'checked.json').read_text());assert evidence['candidate']==digest(s.d/'serving.py')
old=s.read(s.d/'active.json')
assert old['deadline']-time.time()>210 and not (s.d/'maintenance').exists() and s.assignments()
cur=s.o.info(old['pair']);assert cur['live'] and cur['ack_count'] and cur['ready']
began=time.monotonic()
tip=s.check_primary()
row=s.fresh(tip['version']-22)
audit_seconds=time.monotonic()-began
assert row and row['ranks']['900'][0]>0
try:device=s.monitor_status()
except (RuntimeError,subprocess.SubprocessError) as err:device={'error':type(err).__name__}
start=dict(pair=old['pair'],deadline=old['deadline'],driver=old['driver'],ack=cur['ack_count'],source_boot=tip['boot'],learner_pid=tip['pid'],
           cut=tip['version'],measured_ppo=row['version'],measure_seconds=audit_seconds,kernel_sample=device,at=time.time(),candidate=evidence['candidate'])
s.m.save(d/'before.json',start)
assert s.read(s.d/'active.json')['pair']==old['pair']
subprocess.run([sys.executable,str(s.d/'upgrade_manager.py')],check=True,timeout=160)
new=s.read(s.d/'active.json');now=s.o.info(new['pair'])
assert new['pair']==old['pair'] and new['deadline']==old['deadline'] and old['driver']!=new['driver'] and now['live'] and now['ack_count']>=cur['ack_count']
after=dict(pair=new['pair'],deadline=new['deadline'],driver=new['driver'],ack=now['ack_count'],at=time.time(),candidate=evidence['candidate'])
s.m.save(d/'adopted.json',after)
print('Same broker and deadline',old['pair'],cur['ack_count'],now['ack_count'],'numeric collection',round(audit_seconds,2),device.get('read_seconds'),flush=True)
