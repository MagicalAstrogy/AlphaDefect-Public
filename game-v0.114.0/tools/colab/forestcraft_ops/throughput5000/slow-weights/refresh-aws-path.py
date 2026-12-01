import json,os,subprocess,sys,time
from pathlib import Path
d=Path(__file__).resolve().parent;c=d.parents[1];sys.path.insert(0,str(c/'ritsu-06161'));from stage import remote,root,save
r=root/'python/runs/forestcraft_colab';out=r/'performance_5000/native-identity/aws-path-refresh.json';unit='forestcraft-aws-tunnel.service'
def prop(k):return subprocess.check_output(['systemctl','--user','show',unit,'-p',k,'--value'],text=True).strip()
def remote_state():
 return json.loads(remote('aws',r"""
import json,time,subprocess
from pathlib import Path
r=Path('/content/sv_rl/runs/collector');v=json.loads((r/'collector.json').read_text());pid=int(subprocess.check_output(['systemctl','show','forestcraft-aws-collector','-p','MainPID','--value']))
print(json.dumps(dict(pid=pid,version=v['version'],seconds=v.get('weight_transfer_s'),delta=v.get('weight_delta'),bytes=v.get('weight_wire_bytes'),sent=v['sent'],time=v['time'],alive=v['alive'])))
""",timeout=25))
v=remote_state();latest=json.loads((c/'remote_status.json').read_text())['version']
before=prop('MainPID');assert os.fsencode(c/'aws-credit/tunnel.py') in Path('/proc',before,'cmdline').read_bytes().split(bytes(1))
probe=json.loads((r/'performance_5000/native-identity/aws-independent-links.json').read_text());fresh=probe['groups'][1][0]['mib_per_second']
rec=dict(source_before=v,learner_before=latest,fresh_stream_mib_s=fresh,old_tunnel=int(before),samples=[],started=time.time())
if latest-v['version']<6:
 print('Serving AWS source already recovered',latest,v['version']);save(out,rec);sys.exit()
assert v['alive']==2 and v['seconds']>25 and fresh>v['bytes']/v['seconds']/2**20*2
save(out,rec);subprocess.run(['systemctl','--user','restart',unit],check=True,timeout=30)
rec['new_tunnel']=int(prop('MainPID'));assert rec['new_tunnel']!=int(before);save(out,rec)
print('Refreshed the single AWS management tunnel, preserving collector PID',v['pid'],flush=True)
for _ in range(30):
 try:s=remote_state()
 except Exception:time.sleep(8);continue
 assert s['pid']==v['pid'] and s['alive']==2
 rec['samples'].append(s);save(out,rec)
 if s['version']>latest and s['seconds']<20:print('Fresh policy loaded',s,flush=True);break
 time.sleep(9)
