"""Switch one campaign service to its staged sampler without changing its resource or transport arguments."""
from pathlib import Path
import hashlib,json,os,subprocess,time

def digest(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
unit="forestcraft-"+role+"-collector.service"
assert Path("/proc/sys/kernel/random/boot_id").read_text().strip()==pre["boot"]==inc["boot"]
work=Path(pre["directory"]).parent
old=Path(inc["project"])/"tools/remote/remote_actors.py"
new=Path(pre["project"])/"tools/remote/remote_actors.py"
native=Path(pre["directory"])/"Sts2Headless.dll"
assert digest(native)==pre["native"] and digest(old)==digest(new)==inc["entry_sha"]
assert Path(dropin).name==dropin and dropin.endswith(".conf")
override=Path("/etc/systemd/system")/(unit+".d")/dropin
intent=work/"systemd-intent.json"
def state():
    pid=int(subprocess.check_output(["systemctl","show",unit,"-p","MainPID","--value"]))
    proc=Path("/proc")/str(pid);args=[os.fsdecode(v) for v in (proc/"cmdline").read_bytes().split(bytes(1)) if v]
    env=dict(v.split("=",1) for v in os.fsdecode((proc/"environ").read_bytes()).split(chr(0)) if "=" in v)
    assert digest(Path(args[args.index("--config")+1]))==inc["config"]
    assert args[args.index("--rank0")+1]==("500" if role=="gce" else "600") and args[args.index("--port")+1]=="47321"
    assert int(args[args.index("--actors")+1])*int(args[args.index("--envs")+1])==inc["worlds"]
    return pid,args,env
def control(*args):
    subprocess.run(["sudo","-n","systemctl",*args],check=True,timeout=125,stdout=subprocess.DEVNULL)
def restore(spec):
    if override.is_file():
        assert override.read_text()==spec["text"]
        subprocess.run(["sudo","-n","rm","--",str(override)],check=True)
        control("daemon-reload");control("restart",unit)
    pid,args,env=state()
    assert str(old) in args and digest(Path(env["STS2_DLL"]))==inc["native"]
    return dict(boot=pre["boot"],pid=pid,restored=True,at=time.time())
if action=="switch":
    if not intent.is_file():
        pid,args,env=state()
        assert pid==inc["pid"] and args.count(str(old))==1 and digest(Path(env["STS2_DLL"]))==inc["native"]
        lines=subprocess.check_output(["systemctl","cat",unit],text=True).splitlines()
        previous=[line[len("ExecStart="):] for line in lines if line.startswith("ExecStart=") and line.strip()!="ExecStart="][-1]
        assert previous.count(str(old))==1 and not previous.endswith(chr(92))
        desired=args.copy();desired[desired.index(str(old))]=str(new)
        directive="[Service]\nEnvironment=STS2_DLL="+str(native)+"\nExecStart=\nExecStart="+previous.replace(str(old),str(new))+"\n"
        tmp=intent.with_suffix(".new");tmp.write_text(json.dumps(dict(args=desired,text=directive)));tmp.chmod(0o600);tmp.replace(intent)
    spec=json.loads(intent.read_bytes())
    if not override.exists():
        f=work/"boss-course.conf";f.write_text(spec["text"])
        temporary=override.with_suffix(".pending")
        subprocess.run(["sudo","-n","install","-m","0644",str(f),str(temporary)],check=True)
        subprocess.run(["sudo","-n","mv","--",str(temporary),str(override)],check=True)
    assert override.read_text()==spec["text"]
    try:
        pid,args,env=state()
        if str(new) not in args:
            control("daemon-reload");control("restart",unit)
        limit=time.monotonic()+60
        while time.monotonic()<limit:
            try:
                pid,args,env=state()
                if args==spec["args"] and env["STS2_DLL"]==str(native):break
            except (FileNotFoundError,ValueError,ProcessLookupError):pass
            time.sleep(1)
        else:raise RuntimeError("The prepared CPU actor did not start")
    except BaseException:
        restore(spec);raise
    print(json.dumps(dict(pid=pid,prior=inc["pid"],boot=pre["boot"],sampler_directory=str(new.parents[2]),
      native=pre["native"],config=inc["config"],worlds=inc["worlds"],verified_other_argv=True,at=time.time())))
elif action=="restore":
    print(json.dumps(restore(json.loads(intent.read_bytes()))))
elif action=="observe":
    pid,args,env=state()
    assert str(new) in args and Path(env["STS2_DLL"])==native
    ritsu=Path(env["STS2_GAME_DIR"])/"mods/STS2-RitsuLib/compat/0.114.0/STS2-RitsuLib.Runtime.dll"
    wanted={(str(path),path.stat().st_ino) for path in (native,ritsu)}
    count=both=0
    pending=[pid];seen=set()
    while pending:
        child=pending.pop()
        if child in seen:continue
        seen.add(child);proc=Path("/proc")/str(child)
        try:
            for children in (proc/"task").glob("*/children"):
                pending.extend(int(n) for n in children.read_text().split())
            if os.fsencode(native) not in (proc/"cmdline").read_bytes().split(bytes(1)):continue
            count+=1
            maps={(z[5],int(z[4])) for line in (proc/"maps").read_text().splitlines()
                  if len(z:=line.split(maxsplit=5))==6 and z[5] in (str(native),str(ritsu))}
            both+=int(wanted<=maps)
        except (ProcessLookupError,FileNotFoundError):continue
    stats_path=Path(args[args.index("--run-dir")+1])/"collector.json"
    stats=json.loads(stats_path.read_bytes()) if stats_path.is_file() else {}
    ticks=int((Path("/proc")/str(pid)/"stat").read_text().rsplit(")",1)[1].split()[19])
    born=time.time()-time.clock_gettime(time.CLOCK_BOOTTIME)+ticks/os.sysconf("SC_CLK_TCK")
    if stats.get("time",0)<born:
        stats={}
    print(json.dumps(dict(pid=pid,boot=pre["boot"],maps=both,count=count,alive=stats.get("alive",0),sent=stats.get("sent",0),
        version=stats.get("version",-1),connected=stats.get("connected",False),route=stats.get("weight_route"),port=stats.get("weight_port"),
        ritsu=digest(ritsu),native=digest(native),config=inc["config"],time=stats.get("time",0))))
else:raise ValueError(action)
