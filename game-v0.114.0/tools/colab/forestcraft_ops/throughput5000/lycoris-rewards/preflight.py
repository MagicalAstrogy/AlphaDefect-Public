import concurrent.futures
from roll_common import *
probe=(w/"provider_case.py").read_text();incident=read(w/"incident.json")
def one(role):
 stage=read(w/(role+"-staged.json"))
 check='''
script=Path(folder)/"native-reward-preflight.py";script.write_text(probe)
env=dict(os.environ,STS2_DOTNET=dotnet,STS2_GAME_DIR=game_dir,DOTNET_EnableWriteXorExecute="0",DOTNET_TieredPGO="1",OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1")
p=subprocess.run([py,"-I",str(script),project,dll],env=env,input=json.dumps(incident).encode(),capture_output=True,timeout=100)
if p.returncode:raise RuntimeError(p.stderr.decode(errors="replace")[-650:])
v=json.loads(p.stdout);v.update(boot=Path("/proc/sys/kernel/random/boot_id").read_text().strip(),time=time.time())
print(json.dumps(v))
'''
 if role in ("g4","tpu"):
  pr=Path(stage["directory"])/"game-v0.114.0";dll=pr/binpath/"Sts2Headless.dll";conf=dict(folder=str(pr.parent.parent),probe=probe,project=str(pr),dll=str(dll),game_dir=str(pr/"game/v0.114.0"),dotnet=str(pr.parent/"dotnet/dotnet"),incident=incident)
  conf["py"]="/usr/bin/python3" if role=="g4" else "/content/sv_rl/tpu-v6e1/xla-env312/bin/python"
  res=json.loads(m.remote(m.leader if role=="g4" else m.name,g4.remote_program(check,**conf) if role=="g4" else m.code(check,**conf),timeout=120))
 else:
  res=credit(role,'''
pid,args,cur=state();py=args[0];project=inc["role_dir"];folder=str(work);dll=str(work/"engine/Sts2Headless.dll");dotnet=cur["STS2_DOTNET"];game_dir=cur["STS2_GAME_DIR"]
'''+check,timeout=120,probe=probe,incident=incident)
 assert res["native"]==meta("g4")["native"] and res["ritsu"]=="4ea213c4eb6c77966ec784a6b6c02d2e34d720f7f6ebc5cb6264b9013a529ac2"
 record(role+"-preflight",res);print(role,res["flow"],flush=True)
if __name__=="__main__":
 with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(one,["g4","tpu","gce","aws"]))
