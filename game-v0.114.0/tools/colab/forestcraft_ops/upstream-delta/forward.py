"""Maintain the extra loopback channel on the same authenticated Colab SSH master."""
import json,os,re,signal,subprocess,time
from pathlib import Path
d=Path(__file__).resolve().parent;p=json.loads((d/'ports.json').read_text())
spec=f"127.0.0.1:{p['forward']}:127.0.0.1:{p['source']}"
ssh=['ssh','-S',str(d.parent/'sv-elf.sock'),'-o','ProxyCommand=false']
def control(which):
 cmd=[*ssh,'-O',which]
 if which!='check':cmd+=['-L',spec]
 return subprocess.run([*cmd,'root@colab-runtime'],capture_output=True,text=True,timeout=8)
def owner(pid):
 for line in Path('/proc/net/tcp').read_text().splitlines()[1:]:
  a=line.split()
  if a[1].upper()==f"0100007F:{p['forward']:04X}" and a[3]=='0A':
   wanted='socket:['+a[9]+']'
   for f in Path(f'/proc/{pid}/fd').glob('*'):
    try:
     if os.readlink(f)==wanted:return True
    except FileNotFoundError:pass
   return False
 return False
stop=False
def end(*unused):
 global stop
 stop=True
signal.signal(signal.SIGTERM,end);signal.signal(signal.SIGINT,end)
known=None
while not stop:
 try:
  q=control('check')
  hit=re.search(r'Master running \(pid=(\d+)\)',q.stderr)
  if q.returncode==0 and hit:
   pid=int(hit.group(1))
   if not owner(pid):
    z=control('forward')
    if z.returncode==0 and owner(pid):known=pid;print('Forward connected',pid,flush=True)
   else:known=pid
 except (OSError,subprocess.TimeoutExpired):pass
 for _ in range(6):
  if stop:break
  time.sleep(1)
if known and owner(known):control('cancel')
