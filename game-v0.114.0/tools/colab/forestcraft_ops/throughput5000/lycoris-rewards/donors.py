"""Roll native engines on existing collectors and attribute their fresh data to completed optimizer updates."""
import concurrent.futures,fcntl
from roll_common import *
def credit_switch(role,provider=credit,dropin="99-forestcraft-lycoris-victory.conf"):
 return provider(role,'''
import shlex
pid,args,env=state();new=work/"engine/Sts2Headless.dll";assert digest(new)==newsha
dest=Path("/etc/systemd/system")/(unit+".d")/dropin
text="[Service]"+chr(10)+'Environment="STS2_DLL='+str(new)+'"'+chr(10)
before=env["STS2_DLL"];assert before in (inc["env"]["STS2_DLL"],str(new));assert not dest.is_file() or dest.read_text()==text
if before!=str(new):
 source=work/"service.conf";source.write_text(text);tmp=dest.with_suffix(".staged")
 if not dest.parent.exists():subprocess.run(["sudo","-n","install","-d","-m","0755",str(dest.parent)],check=True)
 subprocess.run(["sudo","-n","install","-m","0644",str(source),str(tmp)],check=True)
 subprocess.run(["sudo","-n","mv","-f","--",str(tmp),str(dest)],check=True)
 try:
  subprocess.run(["sudo","-n","systemctl","daemon-reload"],check=True)
  subprocess.run(["sudo","-n","systemctl","restart",unit],check=True,timeout=100)
  until=time.monotonic()+32
  while time.monotonic()<until:
   try:
    other,argv,environ=state()
    if other!=pid and argv==args and environ["STS2_DLL"]==str(new):break
   except (OSError,AssertionError,ValueError):pass
   time.sleep(.4)
  else:raise RuntimeError("Collector did not adopt its verified native runtime")
 except BaseException:
  if dest.is_file() and dest.read_text()==text:
   subprocess.run(["sudo","-n","rm","--",str(dest)],check=True)
   subprocess.run(["sudo","-n","systemctl","daemon-reload"],check=True);subprocess.run(["sudo","-n","systemctl","restart",unit],check=True,timeout=100)
  raise
else:other=pid
print(json.dumps(dict(pid=other,prior=pid,boot=inc["boot"],service=unit,argv_preserved=True,config=inc["config_sha"],worlds=inc["worlds"],native=newsha,time=time.time())))
''',timeout=170,dropin=dropin)
def credit_live(role,provider=credit):
 return provider(role,'''
pid,args,env=state();new=work/"engine/Sts2Headless.dll";rt=Path(env["STS2_GAME_DIR"])/"mods/STS2-RitsuLib/compat/0.114.0/STS2-RitsuLib.Runtime.dll"
children={}
for pr in Path("/proc").glob("[0-9]*"):
 try:
  parent=int((pr/"stat").read_text().rsplit(")",1)[1].split()[1]);children.setdefault(parent,[]).append(pr)
 except (FileNotFoundError,PermissionError,ProcessLookupError):pass
eng=[];pending=children.get(pid,[]).copy()
while pending:
 child=pending.pop();pending.extend(children.get(int(child.name),()))
 try:
  argv=(child/"cmdline").read_bytes().split(bytes(1))
  if any(v.endswith(b"/Sts2Headless.dll") for v in argv):eng.append((int(child.name),os.fsencode(new) in argv,(child/"maps").read_text()))
 except (PermissionError,ProcessLookupError,FileNotFoundError):pass
def has(m,p):return any(len(c:=line.split(maxsplit=5))==6 and c[-1]==str(p) and int(c[4])==p.stat().st_ino for line in m.splitlines())
st=json.loads((Path(args[args.index("--run-dir")+1])/"collector.json").read_text())
print(json.dumps(dict(pid=pid,native=digest(new),ritsu=digest(rt),count=len(eng),maps=sum(a and has(l,new) and has(l,rt) for _,a,l in eng),
 alive=st.get("alive"),policy=st.get("version"),route=st.get("weight_route"),restarts=st.get("restarts"),time=time.time())))
''',timeout=25)
def hits(ranks,cut):
 n=m.native(cut+1,node=m.leader);proof={}
 for r in n["records"]:
  if not r["epochs"] or r["skipped"] or r["rows"]!=sum(v[0] for v in r["ranks"].values()):continue
  for k in ranks:
   a=r["ranks"].get(k,[0,-1])
   if k not in proof and a[0] and a[1]>cut:proof[k]=dict(commit=r["version"],count=a[0],oldest=a[1],newest=a[2])
 return proof
def admitted(role,cut,proc,timeout=800):
 if role=="tpu":
  q=pops.live_proof(proc["pid"],cut,timeout);assert q["native_sha"]==meta("tpu")["native"]
  q["rank_rows"]=q["first_ppo"]["ranks"]["900"];return q
 inc=read(w/(role+"-incumbent.json"));ranks=[str(int(inc["rank"])+j) for j in range(3 if role=="gce" else 2)]
 until=time.monotonic()+timeout
 while time.monotonic()<until:
  try:
   st=credit_live(role)
   if st["pid"]==proc["pid"] and st["maps"]==inc["worlds"] and st["count"]==inc["worlds"] and st["policy"]>cut and st["alive"]==len(ranks) and (role!="gce" or st["route"]=="direct"):
    p=hits(ranks,cut)
    if len(p)==len(ranks):return dict(**st,cut=cut,ranks=p)
  except (OSError,ValueError,TypeError,RuntimeError,subprocess.SubprocessError):pass
  time.sleep(7)
 raise RuntimeError("Incomplete fresh rank or native map proof on "+role)
def tpu_switch(cut):
 m.transfer("tpu_host.py",u/"tpu_host.py")
 old=read(w/"tpu-incumbent.json") if (w/"tpu-incumbent.json").is_file() else None
 if old is None:
  q=s.ops.adm.actual();plan=m.call('print((w/"shape.json").read_text())');prof=read(u/"active-collector.json")
  assert plan["release_field"]==prof["release_field"]==meta("tpu")["parent"] and q["native_engines"]>=200 and q["libtpu_mapped"]
  old=dict(shape=plan,profile=prof,actual=q);record("tpu-incumbent",old)
 candidate=dict(old["shape"],baseline_version=cut,time=time.time(),release_field=meta("tpu")["bundle"])
 if not (w/"tpu-drained.json").is_file():
  e="/content/sv_rl/tpu-v6e1/standby-"+old["shape"]["release_field"][:12]+"/game-v0.114.0/tools/remote/remote_actors.py"
  record("tpu-drained",s.ops.wait_empty(old["actual"]["ppid"],e))
 try:return pops.activate(candidate,meta("tpu")["package"])
 except BaseException:pops.activate(old["shape"],old["profile"]["package"]);raise
def roll(role):
 lock=(w/(role+"-roll.lock")).open("a");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 if (w/(role+"-admission.json")).exists():return
 if not (w/(role+"-cut.json")).exists():
  n=m.native(2**31,node=m.leader);record(role+"-cut",dict(version=n["version"],learner=n["pid"],time=time.time()))
 cut=read(w/(role+"-cut.json"))["version"]
 if not (w/(role+"-process.json")).exists():
  proc=tpu_switch(cut) if role=="tpu" else credit_switch(role)
  record(role+"-process",proc)
 p=read(w/(role+"-process.json"));proof=admitted(role,cut,p);record(role+"-admission",proof)
 if role=="tpu":
  prof=read(w/"tpu-incumbent.json")["profile"].copy();prof.update(package=meta("tpu")["package"],release_field=meta("tpu")["bundle"],native=meta("tpu")["native"],
      first_ppo=proof["first_ppo"]["version"],selection_time=time.time())
  m.record("active-collector",prof)
  owner=read(c/"campaign-ownership.json");entry=owner["colab"][m.name];assert entry["rank"]==900 and entry["release"] in (meta("tpu")["parent"],meta("tpu")["bundle"])
  entry["release"]=meta("tpu")["bundle"];m.save(c/"campaign-ownership.json",owner)
 print(role,"verified fresh optimizer samples",flush=True)
if __name__=="__main__":
 checks=ready();assert all((w/(k+"-preflight.json")).is_file() for k in ("g4","tpu","gce","aws"));record("validated-before-roll",checks)
 # The bulk of G4 simulation and the current learner remain available throughout collector maintenance.
 with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(roll,["tpu","aws","gce"]))
