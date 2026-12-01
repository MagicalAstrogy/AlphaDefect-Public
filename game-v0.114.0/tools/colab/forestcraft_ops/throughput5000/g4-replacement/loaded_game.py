"""Check the runtime mapped by each physical game after restoring the learner and its collectors."""
import concurrent.futures
import json
import subprocess
import time
from prepare import here, old, record, read, spec
from roles import m

library = "mods/STS2-RitsuLib/compat/0.114.0/STS2-RitsuLib.Runtime.dll"
probe = r"""
import collections,hashlib,json,os,time
from pathlib import Path
proc=Path("/proc")
assert Path("/proc/sys/kernel/random/boot_id").read_text().strip()==expected_boot
if len((proc/str(parent)/"cmdline").read_bytes())==0:raise RuntimeError("The recorded process is no longer running")
parents={};kids=collections.defaultdict(list)
for p in proc.iterdir():
 if not p.name.isdigit():continue
 try:
  body=(p/"stat").read_text().rsplit(")",1)[1].split()
  if body[0]=="Z":continue
  pid=int(p.name);ppid=int(body[1]);kids[ppid].append(pid);parents[pid]=ppid
 except (FileNotFoundError,ProcessLookupError):pass
todo=[parent];groups=collections.Counter();games=collections.Counter();paths={};invalid=0;libtpu=False
while todo:
 pid=todo.pop();todo.extend(kids.get(pid,()))
 p=proc/str(pid)
 try:
  argv=[os.fsdecode(x) for x in (p/"cmdline").read_bytes().split(bytes([0])) if x]
  native=next((Path(a) for a in argv if a.endswith("/Sts2Headless.dll")),None)
  if native is None:
   if role=="tpu" and any("python" in arg for arg in argv[:1]):
    libtpu=libtpu or any("libtpu.so" in l for l in (p/"maps").read_text().splitlines())
   continue
  env=next((os.fsdecode(x.partition(b"=")[2]) for x in (p/"environ").read_bytes().split(bytes([0])) if x.startswith(b"STS2_GAME_DIR=")),None)
  if not env:
   invalid+=1;continue
  target=Path(env)/library
  required=[]
  for path,goal in ((native,expected_native),(target,expected_library)):
   resolved=path.resolve();name=str(resolved)
   if name not in paths:
    with resolved.open("rb") as f:h=hashlib.file_digest(f,"sha256").hexdigest()
    if h!=goal:raise RuntimeError("Loaded engine or mod differs from the pinned release")
    stat=resolved.stat();paths[name]=(stat.st_ino,h)
   required.append((name,paths[name][0]))
  wanted=set(required);loaded=set()
  for line in (p/"maps").read_text().splitlines():
   parts=line.split(maxsplit=5)
   if len(parts)==6 and (parts[5],int(parts[4])) in wanted:loaded.add((parts[5],int(parts[4])))
  if loaded!=wanted:invalid+=1;continue
  groups[str(parents[pid])]+=1;games[env]+=1
 except (FileNotFoundError,ProcessLookupError):pass
print(json.dumps(dict(boot=expected_boot,supervisor=parent,groups=groups,game_dirs=games,mapped=sum(groups.values()),
    incomplete=invalid,files={p:v[1] for p,v in paths.items()},xla_library_mapped=libtpu,at=time.time())))
"""

def check(role):
    tag="loaded-game-"+role
    if (here/(tag+".json")).exists():return True
    if role=="g4":
        q=read(here/"g4-started.json");node=m.leader;pid=q["pid"];boot=q["boot"];count=244
    elif role=="tpu":
        q=read(here/"tpu-resumed.json");node=m.name;pid=q["pid"];boot=read(here/"tpu-before.json")["boot"];count=240
    else:
        q=read(here/(role+"-resumed.json"));node=role;pid=q["now"];boot=q["boot"];count=30 if role=="gce" else 20
    prior=read(old/"gce-admission.json")
    params=dict(expected_boot=boot,role=role,parent=pid,library=library,
           expected_native=spec["native"],expected_library=prior["ritsu"])
    code="\n".join(k+"="+repr(v) for k,v in params.items())+"\n"+probe
    data=json.loads(m.remote(node,code,timeout=55))
    if data["mapped"]!=count or data["incomplete"] or (role=="tpu" and not data["xla_library_mapped"]):return False
    if role=="g4" and sorted(data["groups"].values())!=[2,2]+[30]*8:return False
    data["assembly_version"]="0.6.16.1"
    data["runtime_sha256"]=prior["ritsu"]
    record(tag,data)
    return True


if __name__=="__main__":
    roles=["gce","aws","tpu","g4"]
    while roles:
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(roles)) as pool:
            pending={role:pool.submit(check,role) for role in roles}
            for role,job in pending.items():
                try:
                    if job.result():roles.remove(role)
                except (OSError,RuntimeError,subprocess.SubprocessError) as e:print(role,type(e).__name__,flush=True)
        if roles:time.sleep(14)
