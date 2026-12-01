"""Check the fallback telemetry reader against a recorded TPU measurement and a real kernel read."""
import json
import subprocess
import sys
import time
from pathlib import Path
from unittest.mock import patch
d=Path(__file__).resolve().parent
sys.path.insert(0,str(d.parent))
import serving as s
original=s.read(s.d/'fallback-one-5620e4a0af26c3db.json')['device']
frame='FORESTCRAFT_DEVICE '+json.dumps(original)
ok=subprocess.CompletedProcess([],0,stdout=frame.encode())
with patch.object(s.o,'master',return_value=123),patch.object(s.m,'remote',return_value=frame.encode()) as link,patch.object(s.subprocess,'run',side_effect=AssertionError):
 m=s.monitor_status(managed=True);assert m['read_method']=='managed_ssh' and m['status']==original['status']
 link.assert_called_once_with(s.o.peer,(s.d/'read_status.py').read_text(),timeout=8)
with patch.object(s.o,'master',side_effect=RuntimeError),patch.object(s.m,'remote',side_effect=AssertionError),patch.object(s.subprocess,'run',return_value=ok):
 m=s.monitor_status(managed=True);assert m['read_method']=='official_kernel' and m['measured']==original['measured']
with patch.object(s.o,'master',side_effect=[12,13]),patch.object(s.m,'remote',return_value=frame.encode()),patch.object(s.subprocess,'run',return_value=ok):
 assert s.monitor_status(managed=True)['read_method']=='official_kernel'
with patch.object(s.o,'master',side_effect=AssertionError),patch.object(s.m,'remote',side_effect=AssertionError),patch.object(s.subprocess,'run',return_value=ok):
 assert s.monitor_status()['read_method']=='official_kernel'
for key,value in [('boot','different'),('rank',901),('role','different'),('worlds',1)]:
 try:s.device_status('FORESTCRAFT_DEVICE '+json.dumps(dict(original,**{key:value})))
 except AssertionError:pass
 else:raise AssertionError(key)
print('Eight status reader cases passed',flush=True)
report=dict(previous=__import__('hashlib').sha256((d/'serving-before.py').read_bytes()).hexdigest(),
            candidate=__import__('hashlib').sha256((s.d/'serving.py').read_bytes()).hexdigest(),
            check_cases=8,at=time.time())
s.m.save(d/'checked.json',report)
