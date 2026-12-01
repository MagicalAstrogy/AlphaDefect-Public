"""Serve the existing GCE sampler's own weights from the current G4 using a command-only, pinned SSH identity."""
import datetime,fcntl,hashlib,importlib,ipaddress,json,os,shlex,subprocess,sys,time
from pathlib import Path
m=importlib.import_module("tpu-control");wlib=m.t/"weight-distribution";sys.path.insert(0,str(wlib))
gce=importlib.import_module("gce-field");prof=m.read(m.g4report/"bounded-engine-start.json")
gd="/content/sv_rl/throughput5000/direct-weights-gce";ram="/dev/shm/forestcraft-g4-gce-own-weights"
marker="forestcraft-own-weights-"+prof["boot"].split("-")[0]
host=next(s.split()[1] for s in (m.c/"gce-credit/gce.conf").read_text().splitlines() if s.strip().startswith("HostName "))
def g4(body,**params):
 prefix="\n".join(k+"="+repr(v) for k,v in dict(boot=prof["boot"],ram=ram,**params).items())+"\n"
 return json.loads(m.remote(m.leader,prefix+'''
from pathlib import Path
import hashlib,json,os,subprocess,sys,time
assert Path("/proc/sys/kernel/random/boot_id").read_text().strip()==boot
base=Path("/content/sv_rl");loc=Path(ram);loc.mkdir(mode=0o700,exist_ok=True);assert loc.stat().st_uid==os.geteuid() and not loc.stat().st_mode&0o077
'''+body,timeout=45))
def lease(pub,until,peer=None,remove=False):
 assert pub.split()[0]=="ssh-ed25519" and len(pub.split())==3 and pub.split()[-1]==marker
 stamp=datetime.datetime.fromtimestamp(until,datetime.timezone.utc).strftime("%Y%m%d%H%M%SZ")
 runner="gce-endpoint.py" if peer else "g4-identify-only.py"
 options='restrict,command="/usr/bin/python3 -I -u '+gd+'/'+runner+'",expiry-time="'+stamp+'"'
 if peer:options='from="'+str(ipaddress.ip_address(peer))+'",'+options
 return gce.node(gce.inspect_code+'''
import tempfile
target=Path(folder);assert target.is_dir()
only=target/"g4-identify-only.py"
source='import ipaddress,os'+chr(10)+'print(ipaddress.ip_address(os.environ["SSH_CONNECTION"].split()[0]))'+chr(10)
if not only.is_file():only.write_text(source);only.chmod(0o600)
assert only.read_text()==source
assert hashlib.sha256((target/"gce-endpoint.py").read_bytes()).hexdigest()==endpoint_sha
home=Path.home()/".ssh";file=home/"authorized_keys2";assert home.stat().st_uid==os.geteuid() and not file.is_symlink()
lock=(target/"ssh-key.lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX)
raw=file.read_bytes() if file.exists() else b"";rows=raw.splitlines(keepends=True);matches=[line for line in rows if line.rstrip().endswith((" "+marker).encode())]
assert len(matches)<=1 and all((" "+pub).encode() in line for line in matches)
prior=b"".join(line for line in rows if line not in matches)
if not remove:
 if prior and not prior.endswith(bytes([10])):prior+=bytes([10])
 prior+=(options+" "+pub).encode()+bytes([10])
if raw!=prior:
 fd,tmp=tempfile.mkstemp(dir=home,prefix=".g4-weights-")
 with os.fdopen(fd,"wb") as f:f.write(prior)
 os.chmod(tmp,0o600);os.replace(tmp,file)
print(json.dumps(dict(installed=not remove,source_restricted=options.startswith("from="),forced_command=True,
 original_unrelated=len(rows)-len(matches),scope=runner,expires=stamp)))
''',folder=gd,pub=pub,marker=marker,options=options,remove=remove,runner=runner,stamp=stamp,endpoint_sha=m.sha(wlib/"gce-endpoint.py"))
def enroll(directory=None,report=None,limit=None):
 # Only the public key and its fingerprint leave G4. The initial identify-only lease cannot run commands or forward traffic.
 pin=m.remote("gce",'from pathlib import Path;print(" ".join(Path("/etc/ssh/ssh_host_ed25519_key.pub").read_text().split()[:2]))',timeout=20).decode().strip()
 directory=m.w if directory is None else directory
 report=m.record if report is None else report
 end=limit if limit is not None else datetime.datetime.fromisoformat(m.read(m.c/"gce-credit/estimate.json")["termination_utc"]).timestamp()
 until=int(min(time.time()+2*3600,end));assert until-time.time()>1800
 settings=dict(learner_boot=prof["boot"],node="gce",host=host,alias="forestcraft-gce",user="forestcraft",source_port=47325,expires_at=until)
 source=(wlib/"l4-channel.py").read_text()
 ident=g4('''
def put(file,txt,mode):
 p=loc/file;tmp=p.with_suffix(".new");tmp.write_text(txt);tmp.chmod(mode);os.replace(tmp,p)
put("l4-channel.py",src,0o600);put("known_hosts","forestcraft-gce "+pin+chr(10),0o600)
put("link.json",json.dumps(settings),0o600)
p=loc/"link_ed25519"
if not p.is_file():subprocess.run(["ssh-keygen","-q","-t","ed25519","-N","","-C",marker,"-f",str(p)],check=True)
assert p.stat().st_mode&0o077==0
pub=p.with_suffix(".pub")
print(json.dumps(dict(public=pub.read_text().strip(),fingerprint=subprocess.check_output(["ssh-keygen","-lf",str(pub)],text=True).split()[1])))
''',settings=settings,src=source,pin=pin,marker=marker)
 pub=ident["public"];receipt=None
 try:
  lease(pub,min(until,int(time.time()+300)))
  peer=g4('''
import runpy
tool=runpy.run_path(str(loc/"l4-channel.py"))
z=subprocess.run(tool["ssh"]("identify"),capture_output=True,text=True,timeout=16,check=True)
print(json.dumps(z.stdout.strip()))
''');peer=str(ipaddress.ip_address(peer));receipt=lease(pub,until,peer)
  ok=g4('''
import runpy
tool=runpy.run_path(str(loc/"l4-channel.py"));z=subprocess.run(tool["ssh"]("identify"),capture_output=True,text=True,timeout=16,check=True)
assert z.stdout.strip()==peer;print(json.dumps(True))
''',peer=peer);assert ok
 except Exception:
  lease(pub,until,remove=True);raise
 private=directory/"gce-own-link-state.json";m.save(private,dict(pub=pub,peer=peer,until=until));private.chmod(0o600)
 report("gce-own-weight-lease",dict(learner_boot=prof["boot"],collector_boot=gce.stage["boot"],fingerprint=ident["fingerprint"],host_key_pinned=True,
     tmpfs_identity=True,collector_only=True,ssh_forwarding=False,arbitrary_commands=False,receipt=receipt,at=time.time()))
def start_link():
 return g4('''
p=loc/"channel-pid.json";prior=json.loads(p.read_text()) if p.exists() else {};cmd=Path("/proc")/str(prior.get("pid",-1))/"cmdline";entry=loc/"l4-channel.py"
if cmd.is_file() and os.fsencode(entry) in cmd.read_bytes().split(bytes(1)):print(json.dumps(prior))
else:
 with (loc/"channel.log").open("ab") as log:
  child=subprocess.Popen([sys.executable,"-I","-u",str(entry)],cwd=loc,stdout=log,stderr=log,stdin=subprocess.DEVNULL,start_new_session=True)
 rec=dict(pid=child.pid,boot=boot,at=time.time());p.write_text(json.dumps(rec));print(json.dumps(rec))
''')
def revert_key(directory=None,report=None):
 f=(m.w if directory is None else directory)/"gce-own-link-state.json"
 report=m.record if report is None else report
 if not f.is_file():return
 q=m.read(f);res=lease(q["pub"],q["until"],remove=True);report("gce-own-revocation",dict(**res,at=time.time()))
 g4('''
import signal
f=loc/"channel-pid.json"
if f.exists():
 pid=json.loads(f.read_text())["pid"];cmd=Path("/proc")/str(pid)/"cmdline"
 if cmd.is_file() and os.fsencode(loc/"l4-channel.py") in cmd.read_bytes().split(bytes(1)):
  assert os.getsid(pid)==pid;os.killpg(pid,signal.SIGTERM)
for n in ("link_ed25519","link_ed25519.pub"):
 (loc/n).unlink(missing_ok=True)
print(json.dumps(True))
''')
def change_route(direct):
 return gce.node(gce.inspect_code+'''
import shlex
before=process();args=before["args"];folder=Path("/etc/systemd/system")/(unit+".d");file=folder/"96-forestcraft-weights.conf"
assert str(file) in subprocess.check_output(["systemctl","show",unit,"-p","DropInPaths","--value"],text=True).split()
assert [args[args.index("--"+k)+1] for k in ("actors","envs","rank0","actor-threads","port","weight-codec")]==["3","10","500","2","47321","zstd"]
if ("--weight-port" in args)==direct:
 if direct:assert args[args.index("--weight-port")+1]=="47324"
 print(json.dumps(dict(pid=before["pid"],prior=before["pid"],already=True)));sys.exit()
old=file.read_text();line,=[x for x in old.splitlines(keepends=True) if x.startswith("ExecStart=") and shlex.split(x[len("ExecStart="):])==args]
if direct:updated=args+["--weight-port","47324"]
else:
 i=args.index("--weight-port");assert args[i+1]=="47324";updated=args[:i]+args[i+2:]
def install(data):
 f=work/"g4-new-own-weight-route.conf";f.write_text(data);tmp=folder/"96-forestcraft-weights.staging"
 subprocess.run(["sudo","-n","install","-m","0644",str(f),str(tmp)],check=True);subprocess.run(["sudo","-n","mv","-f","--",str(tmp),str(file)],check=True)
 subprocess.run(["sudo","-n","systemctl","daemon-reload"],check=True);subprocess.run(["sudo","-n","systemctl","restart",unit],check=True,timeout=95)
try:
 install(old.replace(line,"ExecStart="+shlex.join(updated)+chr(10),1))
 for _ in range(20):
  try:
   after=process()
   if after["args"]==updated and after["config_sha"]==before["config_sha"] and after["dll"]==before["dll"]:break
  except (OSError,ValueError,KeyError):pass
  time.sleep(.5)
 else:raise RuntimeError("The collector did not adopt the single weight port change")
except Exception:install(old);raise
print(json.dumps(dict(pid=after["pid"],prior=before["pid"],boot=stage["boot"],same_config=True,same_dll=True,port=47324 if direct else 47321,at=time.time())))
''',direct=direct)
if __name__=="__main__":
 {"enroll":enroll,"start":lambda:print(start_link()),"revoke":revert_key,"direct":lambda:print(change_route(True)),"cached":lambda:print(change_route(False))}[sys.argv[1]]()
