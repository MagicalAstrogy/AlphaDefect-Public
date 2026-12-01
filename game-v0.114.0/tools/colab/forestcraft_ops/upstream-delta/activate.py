"""Change only the management-host listener after the standby is serving a verified live course."""
import hashlib,json,os,socket,struct,subprocess,time
from pathlib import Path

PROJECT_ROOT = Path(
    os.environ.get("FORESTCRAFT_PROJECT_ROOT") or Path(__file__).resolve().parents[4]
).expanduser().resolve()

d=Path(__file__).resolve().parent;c=d.parent
old='forestcraft-colab-weight-relay.service';new='forestcraft-weight-relay-delta.service'
ports=json.loads((c/'ports.json').read_text());token=bytes.fromhex((c/'bridge-token').read_text().strip())
def show(unit,key):
 return subprocess.check_output(['systemctl','--user','show',unit,'-p',key,'--value'],text=True).strip()
def course(port):
 with socket.create_connection(('127.0.0.1',port),timeout=8) as s,s.makefile('rb') as f:
  s.sendall(token+b'C?');header=f.read(20);assert header[:4]==b'SLS2'
  a,b=struct.unpack('<QQ',header[4:]);assert max(a,b)<1048576
  head=f.read(a);f.read(b);n=struct.unpack_from('<Q',head)[0];state=dict(json.loads(head[8+n:])['__d'])
  assert state['character'].endswith('FORESTCRAFT_CHARACTER') and state['nostalgic_cards'] and state['full_card_pool']
  return {k:state[k] for k in ['character','epoch','phase','focus']}
def rollback():
 subprocess.run(['systemctl','--user','stop',new],capture_output=True)
 (d/'enable').unlink(missing_ok=True)
 q=subprocess.run(['systemctl','--user','start',old],capture_output=True)
 if q.returncode:
  program=PROJECT_ROOT / "tools/remote/collector_relay.py"
  subprocess.run(['systemd-run','--user','--unit='+old,'--collect','-p','Restart=on-failure','-p','RestartSec=3s','-p',f'StandardOutput=append:{c}/weight-relay.log','-p',f'StandardError=append:{c}/weight-relay.log','/usr/bin/python3','-u',str(program),'--upstream-port',str(ports['local']),'--listen-port',str(ports['relay']),'--token-file',str(c/'bridge-token')],check=True,capture_output=True)
def main():
 if (d/'cutover.json').exists():raise SystemExit('An activation receipt already exists; inspect the live service')
 direct_proof=json.loads((d/'live-canary.json').read_text())
 assert sum(v['delta'] and v['exact_native_match'] for v in direct_proof)>=3
 waiter=time.monotonic()+180
 while time.monotonic()<waiter and not (d/'warm.json').exists():
  assert show(new,'ActiveState')=='active';time.sleep(1)
 w=json.loads((d/'warm.json').read_text());assert len(w['versions'])>=5 and int(show(new,'MainPID'))==w['pid']
 assert '(delta, raw=' in (d/'active.log').read_text()
 prior=course(ports['relay']);assert course(w['probe'])==prior
 oldpid=int(show(old,'MainPID'));assert oldpid>0
 now=time.time();(d/'enable').write_text(str(now)+'\n')
 try:
  subprocess.run(['systemctl','--user','stop',old],capture_output=True,check=True,timeout=25)
  until=time.monotonic()+25
  while time.monotonic()<until:
   try:
    listener=json.loads((d/'listener.json').read_text());ep=course(ports['relay'])
    if listener['pid']==w['pid'] and ep==prior:break
   except (OSError,ValueError,EOFError):pass
   time.sleep(.2)
  else:raise RuntimeError('Warm standby did not acquire the production listener')
 except BaseException:
  rollback();raise
 result=dict(old_pid=oldpid,new_pid=w['pid'],warm=w,serving=listener,course=ep,started=now,confirmed=time.time(),producer_restarts=0,source=json.loads((d/'source.json').read_text()),code_sha256=hashlib.sha256((PROJECT_ROOT / "tools/remote/collector_relay.py").read_bytes()).hexdigest())
 (d/'cutover.json').write_text(json.dumps(result,indent=2)+'\n')
 print(w['pid'],listener['port'],round(result['confirmed']-now,2),'seconds',ep['phase'],ep['epoch'])
if __name__=='__main__':main()
