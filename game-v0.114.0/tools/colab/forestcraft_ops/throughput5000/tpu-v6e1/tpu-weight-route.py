"""Move one TPU's existing loopback forward between the shared cache and the G4 weight origin."""
import argparse,fcntl,importlib,json,os,socket,subprocess,sys,time
from pathlib import Path
m=importlib.import_module("tpu-control")
unit="forestcraft-colab-tunnels-tpu-v6e1.service"
def ports():
 main=m.read(m.c/"selected-learner-ingress.json");core=m.read(m.c/"ports.json");s=m.read(m.g/"primary-links-state.json")
 assert main["session"]==m.leader and main["weights"] in s["ports"] and main["boot"]==m.current_learner()["boot"]
 return dict(cache=int(core["relay"]),origin=int(main["weights"]))
def ctrl(method,guest,local):
 cmd=["ssh","-S",str(m.c/(m.name+".sock")),"-o","ProxyCommand=false","-O",method,"-R",f"127.0.0.1:{guest}:127.0.0.1:{local}","root@colab-runtime"]
 return subprocess.run(cmd,capture_output=True,timeout=12)
def canary():
 target=ports()["origin"];guest=47326
 if not (m.w/"origin-canary-forward.json").exists():
  call=ctrl("forward",guest,target)
  if call.returncode:raise RuntimeError("The private origin test port could not be bound")
  m.record("origin-canary-forward",dict(guest=guest,local=target,boot=m.read(m.w/"host.json")["boot"],at=time.time()))
 # Small normal authenticated curriculum request exercises the G4 source's pass-through to the real learner.
 doc=m.call('''
import socket
sys.path.insert(0,str(w/"release/game-v0.114.0/python"))
from sts2rl.bridge import recv_frame
token=bytes.fromhex((b/".bridge-token").read_text().strip())
with socket.create_connection(("127.0.0.1",port),timeout=10) as s:
 s.sendall(token+b"C?");data,_=recv_frame(s)
print(json.dumps(dict(character=data["character"],epoch=data["epoch"],phase=data["phase"],nostalgic=data["nostalgic_cards"],full=data["full_card_pool"],time=time.time())))
''',port=guest)
 assert doc["nostalgic"] and doc["full"] and "FORESTCRAFT" in doc["character"]
 m.record("origin-course-canary",doc)
if __name__=="__main__":canary()
