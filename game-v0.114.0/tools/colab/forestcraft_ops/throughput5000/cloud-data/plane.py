"""Connect one approved donor's existing training port directly to the current G4."""
import datetime
import fcntl
import hashlib
import importlib
import ipaddress
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

here=Path(__file__).resolve().parent
t=here.parent;c=t.parent
sys.path.insert(0,str(t/"tpu-v6e1"))
m=importlib.import_module("tpu-control")
node=sys.argv[1]
assert node in ("gce","aws")
prior=m.read(t/"saved-property-registration"/(node+"-admission.json"))
conf=c/(node+"-credit")/(node+".conf")
receiver_host=next(line.split()[1] for line in conf.read_text().splitlines() if line.strip().startswith("HostName "))
assert ipaddress.ip_address(receiver_host).is_global
cutoff_file=c/"gce-west4/budget.json" if node=="gce" else c/"aws-credit/estimate.json"
end=int(datetime.datetime.fromisoformat(m.read(cutoff_file)["termination_utc"]).timestamp())
run=m.root/"python/runs/forestcraft_colab"
public=run/"performance_5000/cloud-data"
roles={"gce":("500","501","502"),"aws":("600","601")}


def write(name,q):
    for directory in (here,public):
        m.save(directory/(name+".json"),q)
    return q


def private(path,value):
    with tempfile.NamedTemporaryFile(mode="w",dir=path.parent,prefix=path.name+".",delete=False) as stream:
        tmp=Path(stream.name)
        try:
            json.dump(value,stream)
            stream.flush()
            os.fsync(stream.fileno())
            os.replace(tmp,path)
        finally:
            tmp.unlink(missing_ok=True)


def guest(which,code,timeout=35,**values):
    prefix="\n".join(k+"="+repr(v) for k,v in values.items())
    imports="from pathlib import Path\nimport os,subprocess,json,time,hashlib"
    return json.loads(m.remote(which,prefix+"\n"+imports+"\n"+code,timeout=timeout))


def binding():
    owner=m.read(c/"campaign-ownership.json")
    name=owner["learner_session"];boot=owner["colab"][name]["boot"]
    return dict(source=name,boot=boot,donor=prior["boot"],tag=owner["tag"],node=node,
                marker="forestcraft-cloud-"+node+"-"+boot[:8]+"-"+prior["boot"][:8])


def source(b,code,timeout=35,**values):
    return guest(b["source"],"""
assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==binding['boot']
assert Path('/content/sv_rl/.forestcraft-campaign-id').read_text().strip()==binding['tag']
d=Path('/dev/shm')/binding['marker']
d.mkdir(mode=0o700,exist_ok=True)
assert d.stat().st_uid==os.getuid() and not d.stat().st_mode&0o077
"""+code,timeout=timeout,binding=b,**values)


def donor(b,code,timeout=35,**values):
    return guest(node,"""
assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==binding['donor']
root=Path('/content/sv_rl');unit='forestcraft-'+binding['node']+'-collector.service'
"""+code,timeout=timeout,binding=b,**values)


def receiver(b):
    return donor(b,"""
import getpass
pid=int(subprocess.check_output(['systemctl','show',unit,'-p','MainPID','--value']))
cmd=(Path('/proc')/str(pid)/'cmdline').read_bytes().split(bytes(1))
assert any(arg.endswith(b'/tools/remote/remote_actors.py') for arg in cmd)
assert cmd[cmd.index(b'--port')+1]==b'47321'
key=Path('/etc/ssh/ssh_host_ed25519_key.pub').read_text().split()[:2]
assert len(key)==2 and key[0]=='ssh-ed25519'
print(json.dumps(dict(user=getpass.getuser(),key=' '.join(key),pid=pid,rank=int(cmd[cmd.index(b'--rank0')+1]),actors=int(cmd[cmd.index(b'--actors')+1]))))
""")


def put_key(b,pub,until,peer=None,*,remove=False):
    if peer is not None:peer=str(ipaddress.ip_address(peer))
    assert pub.startswith("ssh-ed25519 ") and pub.split()[-1]==b["marker"] and len(pub.split())==3
    expires=datetime.datetime.fromtimestamp(until,datetime.timezone.utc).strftime("%Y%m%d%H%M%SZ")
    if peer is None:
        options='restrict,command="/usr/bin/printenv SSH_CONNECTION",expiry-time="'+expires+'"'
    else:
        options=('from="'+peer+'",restrict,port-forwarding,permitopen="127.0.0.1:1",'
                 'permitlisten="127.0.0.1:47321",command="/usr/bin/false",expiry-time="'+expires+'"')
    return donor(b,"""
import fcntl,tempfile
ssh=Path.home()/'.ssh';p=ssh/'authorized_keys2'
assert ssh.is_dir() and ssh.stat().st_uid==os.getuid() and not p.is_symlink()
with (ssh/'.forestcraft-data-keys.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX);raw=p.read_bytes() if p.is_file() else b''
 lines=raw.splitlines(keepends=True);suffix=(' '+binding['marker']).encode()
 matching=[l for l in lines if l.rstrip().endswith(suffix)]
 assert len(matching)<=1
 if remove and matching:assert matching[0].rstrip().endswith((' '+pub).encode())
 keep=b''.join(l for l in lines if l not in matching)
 if keep and not keep.endswith(bytes([10])):keep+=bytes([10])
 result=keep if remove else keep+(options+' '+pub).encode()+bytes([10])
 if result!=raw:
  fd,tmp=tempfile.mkstemp(dir=ssh);os.fchmod(fd,0o600)
  with os.fdopen(fd,'wb') as f:f.write(result)
  os.replace(tmp,p)
print(json.dumps(dict(installed=not remove,restricted=peer is not None)))
""",pub=pub,peer=peer,options=options,remove=remove)


def g4_probe(b,receiver):
    return source(b,"""
before=time.monotonic()
z=subprocess.run(['ssh-keyscan','-4','-T','6','-t','ed25519',host],capture_output=True,timeout=9)
keys=[' '.join(v.split()[1:]) for v in z.stdout.decode().splitlines() if len(v.split())==3]
print(json.dumps(dict(matched=keys==[key],seconds=time.monotonic()-before)))
""",host=receiver_host,key=receiver["key"])


def enroll(b,r):
    deadline=min(end,int(time.time()+7200))
    if deadline<=time.time()+120:return None
    work=here/(node+"-"+b["boot"][:8]);work.mkdir(exist_ok=True,mode=0o700)
    private(work/"intent.json",dict(binding=b,at=time.time(),until=deadline))
    if node=="aws":
        import aws_ingress
        address=source(b,"""
import ipaddress,urllib.request
with urllib.request.urlopen('https://checkip.amazonaws.com/',timeout=8) as response:
 print(json.dumps(str(ipaddress.IPv4Address(response.read(80).decode().strip()))))
""")
        ingress=here/("aws-ingress-"+b["boot"][:8]+".json")
        if ingress.is_file() and m.read(ingress)["cidr"]!=address+"/32":
            aws_ingress.revoke(m.read(ingress))
        private(ingress,aws_ingress.ensure(b["boot"],address))
    probe=g4_probe(b,r)
    if not probe["matched"]:return None
    cut=m.native(2**31,node=b["source"])
    cfg=dict(source_boot=b["boot"],receiver_boot=b["donor"],host=receiver_host,user=r["user"],
             alias="forestcraft-"+node,until=deadline)
    pub=source(b,"""
def put(name,data):
 f=d/(name+'.pending');f.write_text(data);f.chmod(0o600);os.replace(f,d/name)
put('known_hosts',cfg['alias']+' '+pin+chr(10));put('link.json',json.dumps(cfg));put('cloud_link.py',program)
p=d/'id_ed25519'
if not p.is_file():subprocess.run(['ssh-keygen','-q','-t','ed25519','-N','','-C',binding['marker'],'-f',str(p)],check=True)
assert p.stat().st_mode&0o077==0
print(json.dumps(p.with_suffix('.pub').read_text().strip()))
""",cfg=cfg,pin=r["key"],program=(here/"cloud_link.py").read_text())
    private(work/"lease.json",dict(pub=pub,peer=None,until=deadline))
    put_key(b,pub,min(deadline,int(time.time()+180)))
    peer=source(b,"""
args=['ssh','-4','-F','/dev/null','-o','BatchMode=yes','-o','IdentitiesOnly=yes','-o','ConnectTimeout=8','-o','StrictHostKeyChecking=yes',
      '-o','UserKnownHostsFile='+str(d/'known_hosts'),'-o','HostKeyAlias='+cfg['alias'],'-i',str(d/'id_ed25519'),cfg['user']+'@'+cfg['host'],'identify']
res=subprocess.run(args,capture_output=True,text=True,timeout=15,check=True)
print(json.dumps(res.stdout.split()[0]))
""",cfg=cfg)
    assert ipaddress.ip_address(peer).is_global
    if node=="aws":assert peer==address
    put_key(b,pub,deadline,peer)
    private(work/"lease.json",dict(pub=pub,peer=peer,until=deadline))
    process=supervisor(b,start=True)
    return write(node+"-route",dict(binding=b,pid=process["pid"],receiver_pid=r["pid"],cut=cut["version"],until=deadline,
                destination_port=47321,source_port=47325,pinned_host_sha=hashlib.sha256(r["key"].encode()).hexdigest(),time=time.time()))


def supervisor(b,*,start=False,stop=False):
    return source(b,"""
import signal,sys
entry=d/'cloud_link.py'
def owned(name,arg):
 f=d/name
 state=json.loads(f.read_bytes()) if f.is_file() else {}
 pid=state.get('pid',-1);cmd=Path('/proc')/str(pid)/'cmdline'
 return pid if cmd.is_file() and os.fsencode(arg) in cmd.read_bytes().split(bytes(1)) else None
def drain(name,arg):
 pid=owned(name,arg)
 if pid is None:return
 os.kill(pid,signal.SIGTERM)
 for _ in range(100):
  if owned(name,arg) is None:return
  time.sleep(.2)
 raise RuntimeError('Cloud channel is still draining')
pid=owned('owner.json',entry)
if stop:
 drain('owner.json',entry)
 drain('ssh.json',d/'id_ed25519')
 for name in ('id_ed25519','id_ed25519.pub'):
  (d/name).unlink(missing_ok=True)
 pid=None
elif start and pid is None:
 # A killed supervisor can leave its SSH child behind. Match the unique campaign key argument.
 drain('ssh.json',d/'id_ed25519')
 assert (d/'id_ed25519').is_file() and json.loads((d/'link.json').read_bytes())['until']>time.time()
 with (d/'link.log').open('ab') as log:
  p=subprocess.Popen([sys.executable,'-I','-u',str(entry)],cwd=d,stdin=subprocess.DEVNULL,
    stdout=log,stderr=log,start_new_session=True)
 pid=p.pid;tmp=d/'owner.next';tmp.write_text(json.dumps(dict(pid=pid,time=time.time())));os.replace(tmp,d/'owner.json')
job=Path('/content/sv_rl/forestcraft-job.pid')
print(json.dumps(dict(pid=pid,has_key=(d/'id_ed25519').is_file(),learner=int(job.read_text()) if job.is_file() else None)))
""",start=start,stop=stop,timeout=55)


def prove(b,z):
    deadline=time.monotonic()+420
    while time.monotonic()<deadline:
        learner=m.current_learner()
        cutoff=max(z["cut"],learner["version"])
        state=donor(b,"""
pid=int(subprocess.check_output(['systemctl','show',unit,'-p','MainPID','--value']))
s=json.loads((root/'runs/collector/collector.json').read_bytes())
sock=subprocess.check_output(['ss','-lntH','sport = :47321'],text=True)
print(json.dumps(dict(pid=pid,loopback='127.0.0.1:47321' in sock and '0.0.0.0:47321' not in sock and '[::]:47321' not in sock,
 alive=s.get('alive'),connected=s.get('connected'),version=s.get('version'),sent=s.get('sent'),stamp=s.get('time'))))
""")
        path=source(b,"""
f=d/'ssh.json';q=json.loads(f.read_bytes()) if f.is_file() else {};cmd=Path('/proc')/str(q.get('pid',-1))/'cmdline'
expected=b'127.0.0.1:47321:127.0.0.1:47325'
print(json.dumps(dict(ssh_pid=q.get('pid'),correct=cmd.is_file() and expected in cmd.read_bytes().split(bytes(1)))))
""")
        if (state["loopback"] and state["pid"]==z["receiver_pid"] and state["alive"]==len(roles[node])
                and state["connected"] and path["correct"] and state["version"]>cutoff):
            data=m.native(cutoff+1,node=b["source"]);rows={}
            for row in data["records"]:
                if not row["epochs"] or row["skipped"]:continue
                for rank in roles[node]:
                    count,lo,hi=row["ranks"].get(rank,(0,-1,-1))
                    if count>0 and lo>cutoff:
                        rows.setdefault(rank,dict(version=row["version"],rows=count,min_policy=lo,max_policy=hi))
            if len(rows)==len(roles[node]) and data["pid"]==learner["pid"]:
                return write(node+"-admission",dict(binding=b,collector=state,cloud_ssh=path,learner=data["pid"],cut=cutoff,ranks=rows,at=time.time()))
        time.sleep(5)
    raise RuntimeError("Cloud donor has not produced freshly committed PPO samples.")


def retire(b):
    """Retire this specific pair before binding its receiver port to a successor."""
    work=here/(node+"-"+b["boot"][:8]);lease=work/"lease.json"
    record=work/"retired.json";intent=work/"intent.json"
    if record.is_file() and not intent.is_file():return
    owner=m.read(c/"campaign-ownership.json")
    finished=run/"mastery-release.json"
    released=m.read(finished).get("released",[]) if finished.is_file() else []
    registered=owner["colab"].get(b["source"],{})
    errors=[]
    if registered.get("boot")==b["boot"] and b["source"] not in released:
        try:supervisor(b,stop=True)
        except (OSError,RuntimeError,subprocess.SubprocessError):
            try:
                if b["source"] in m.list_now():errors.append("source")
            except (OSError,RuntimeError,subprocess.SubprocessError):
                errors.append("source inventory")
    if lease.is_file() and node not in released:
        old=m.read(lease)
        try:put_key(b,old["pub"],old["until"],remove=True)
        except (OSError,RuntimeError,subprocess.SubprocessError):
            # A terminated donor's key has no surviving authority past its absolute expiry.
            if time.time()<old["until"]:errors.append("receiver")
    if node=="aws":
        import aws_ingress
        ingress=here/("aws-ingress-"+b["boot"][:8]+".json")
        try:
            if ingress.is_file():aws_ingress.revoke(m.read(ingress))
        except (OSError,RuntimeError,subprocess.SubprocessError):
            errors.append("campaign ingress")
    if errors:raise RuntimeError("Pending cloud route retirement: "+", ".join(errors))
    private(record,dict(binding=b,at=time.time()))
    intent.unlink(missing_ok=True)


def prior_bindings():
    used={}
    f=here/(node+"-route.json")
    if f.is_file():
        b=m.read(f)["binding"];used[b["marker"]]=b
    for intent in here.glob(node+"-*/intent.json"):
        b=m.read(intent)["binding"];used[b["marker"]]=b
    return used.values()


def main(cleanup=False):
    with (here/(node+".lock")).open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while not cleanup and time.time()<end and not m.read(run/"archetypes_state.json")["mastered"]:
            b=binding();work=here/(node+"-"+b["boot"][:8]);route=here/(node+"-route.json")
            try:
                for old in prior_bindings():
                    if old!=b:retire(old)
                r=receiver(b)
                assert r["rank"]==int(roles[node][0]) and r["actors"]==len(roles[node])
                z=m.read(route) if route.is_file() else {}
                same=z.get("binding")==b and time.time()<z.get("until",0)
                live=supervisor(b) if same else {}
                if not same or not live.get("has_key"):
                    z=enroll(b,r)
                    if z is None:
                        time.sleep(40);continue
                elif (not live["pid"] or r["pid"]!=z["receiver_pid"] or live["pid"]!=z["pid"]
                      or (z.get("learner") is not None and live["learner"]!=z["learner"])):
                    cut=m.native(2**31,node=b["source"])["version"]
                    pid=live["pid"] or supervisor(b,start=True)["pid"]
                    z=write(node+"-route",dict(z,cut=cut,pid=pid,receiver_pid=r["pid"],learner=live["learner"],time=time.time()))
                if time.time()>z["until"]-1800 and z["until"]<end:
                    state=m.read(work/"lease.json");fresh=min(end,int(time.time()+7200))
                    put_key(b,state["pub"],fresh,state["peer"])
                    source(b,"""p=d/'link.json';q=json.loads(p.read_bytes());q['until']=until;tmp=p.with_suffix('.next');tmp.write_text(json.dumps(q));os.replace(tmp,p);print(json.dumps(True))""",until=fresh)
                    private(work/"lease.json",dict(state,until=fresh))
                    z=write(node+"-route",dict(z,until=fresh))
                proof=here/(node+"-admission.json")
                accepted=m.read(proof) if proof.is_file() else {}
                learner=m.current_learner()
                if (accepted.get("binding")!=b or accepted.get("learner")!=learner["pid"] or accepted["at"]<z["time"]
                    or any(row["min_policy"]<=learner["version"] for row in accepted["ranks"].values())):
                    prove(b,z)
                if z.get("learner") is None:
                    z=write(node+"-route",dict(z,learner=m.read(proof)["learner"]))
            except (OSError,RuntimeError,ValueError,subprocess.SubprocessError) as exc:
                print(time.time(),node,type(exc).__name__,str(exc)[-200:],flush=True)
            time.sleep(35)
        for old in prior_bindings():
            retire(old)
if __name__=="__main__":main(cleanup=sys.argv[2:]==["cleanup"])
