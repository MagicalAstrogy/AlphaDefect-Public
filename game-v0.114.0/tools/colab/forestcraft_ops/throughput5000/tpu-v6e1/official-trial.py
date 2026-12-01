"""One consented G4-to-TPU trial. Keep the current games running and restore their desktop link on all exits."""
import fcntl
import hashlib
import importlib
import json
import os
import re
import secrets
import signal
import subprocess
import sys
import time
from pathlib import Path

TRAINING_PYTHON = os.path.expanduser(os.environ.get("FORESTCRAFT_PYTHON") or sys.executable)

m=importlib.import_module("tpu-control")
s=importlib.import_module("field-stream")
import controller as g4

peer=m.name
leader=m.leader
unit="forestcraft-zone-tpu-control.service" if peer=="sv-elf-tpu-zone" else "forestcraft-colab-tunnels-tpu-v6e1.service"
assert m.name==peer and m.leader==leader
local=m.w/"official-single-use"
remote_base="/content/sv_rl/throughput5000/tpu-official-ssh"
bound_source_boot=None
def command(node,op):
    return subprocess.run(["ssh","-S",str(m.c/(node+".sock")),"-o","ProxyCommand=false","-O",op,"root@colab-runtime"],
                          stdin=subprocess.DEVNULL,capture_output=True,timeout=10)
def master(node):
    rep=command(node,"check")
    found=re.search(rb"Master running \(pid=(\d+)\)",rep.stderr)
    if rep.returncode or not found:raise RuntimeError("Owned management master is unavailable")
    return int(found.group(1))
def birth(pid):
    return (Path("/proc")/str(pid)/"stat").read_text().rsplit(")",1)[1].split()[19]
def same(pid,start):
    try:return birth(pid)==start
    except (ProcessLookupError,FileNotFoundError):return False
def resume(cfg):
    pid=cfg["supervisor"]
    if same(pid,cfg["supervisor_birth"]):
        fd=os.pidfd_open(pid)
        try:
            if same(pid,cfg["supervisor_birth"]):signal.pidfd_send_signal(fd,signal.SIGCONT)
        finally:os.close(fd)
def call(pair,script,payload=b"",timeout=32,**opts):
    assert re.fullmatch(r"one-[0-9a-f]{16}",pair)
    assert re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*",peer)
    prefix=g4.remote_program("""
import resource
os.umask(0o077);resource.setrlimit(resource.RLIMIT_CORE,(0,0))
trial=Path(directory)/peer/pair
assert trial.parent.parent==Path("/content/sv_rl/throughput5000/tpu-official-ssh")
"""+script,assignment_boot=bound_source_boot,directory=remote_base,peer=peer,pair=pair,**opts)
    return json.loads(m.remote(leader,prefix,payload,timeout=timeout))
def stage(pair):
    result=subprocess.run(["ssh-keygen","-F","forestcraft-"+peer,"-f",str(m.c/"tunnel_hosts")],capture_output=True,check=True,timeout=8)
    pins=[l for l in result.stdout.splitlines() if l and not l.startswith(b"#")]
    assert pins and all(len(l.split())>=3 for l in pins)
    program=(m.w/"official-ssh-channel.py").read_bytes()
    return call(pair,'''
import socket,websocket
assert str(Path("/proc/self/cgroup").read_text().strip())=="0::/"
for port in [47321,47325]:
 with socket.create_connection(("127.0.0.1",port),timeout=4):pass
assert not trial.exists()
trial.mkdir(parents=True,mode=0o700);(trial/"known_hosts").write_text(pins)
raw=sys.stdin.buffer.read();assert hashlib.sha256(raw).hexdigest()==digest
compile(raw,"channel.py","exec");(trial/"channel.py").write_bytes(raw)
print(json.dumps(dict(sha=digest,boot=boot,learner=int((b/"forestcraft-job.pid").read_text()),at=time.time())))
''',program,pins=b"\n".join(pins).decode()+"\n",digest=hashlib.sha256(program).hexdigest())
def stop(pair):
    return call(pair,'''
import signal,select
record=trial/"process.json";proc=json.loads(record.read_text()) if record.is_file() else {}
pid=proc.get("pid");ready_file=trial/"ready.json";ready=json.loads(ready_file.read_text()) if ready_file.is_file() else {}
def argv(pid):
 try:return (Path("/proc")/str(pid)/"cmdline").read_bytes().split(bytes(1))
 except FileNotFoundError:return []
def terminate(pid,needle):
 if not pid or needle not in argv(pid):return
 try:fd=os.pidfd_open(pid)
 except ProcessLookupError:return
 try:
  if needle not in argv(pid):return
  signal.pidfd_send_signal(fd,signal.SIGTERM)
  watch=select.poll();watch.register(fd,select.POLLIN)
  if not watch.poll(7000) and needle in argv(pid):
   signal.pidfd_send_signal(fd,signal.SIGKILL);assert watch.poll(3000)
 finally:os.close(fd)
terminate(pid,os.fsencode(trial/"channel.py"))
child=ready.get("ssh_pid");alias=os.fsencode("HostKeyAlias=forestcraft-"+peer)
pin=os.fsencode("UserKnownHostsFile="+str(trial/"known_hosts"))
if child and alias in argv(child) and pin in argv(child):terminate(child,pin)
for path in Path("/dev/shm").glob("forestcraft-tpu-field-"+pair+"-*"):
 assert path.is_dir() and not path.is_symlink() and all(p.name in ("identity","identity.pub","control") for p in path.iterdir())
 for p in path.iterdir():p.unlink(missing_ok=True)
 path.rmdir()
gone=not pid or os.fsencode(trial/"channel.py") not in argv(pid)
child_gone=not child or pin not in argv(child)
files=sorted(f.name for f in trial.iterdir())
assert gone and child_gone and set(files)<={"channel.py","known_hosts","process.json","channel.log","ssh.log","ready.json","handshake.json","closed.json","counters.json"}
print(json.dumps(dict(broker_gone=gone,ssh_gone=child_gone,ephemeral_material_left=len(list(Path("/dev/shm").glob("forestcraft-tpu-field-"+pair+"-*"))),remaining_files=files,time=time.time())))
''')
def guard(pair):
    parent=int(subprocess.check_output(["systemctl","--user","show","-p","MainPID","--value",unit]))
    master_pid=master(peer);g4pid=master(leader)
    assert master_pid!=g4pid and os.fsencode(m.c/"tunnels.py") in Path(f"/proc/{parent}/cmdline").read_bytes().split(bytes(1))
    assert peer.encode() in Path(f"/proc/{parent}/cmdline").read_bytes().split(bytes(1))
    assert f"127.0.0.1:47327:127.0.0.1:{m.read(s.override)['local_port']}".encode() in Path(f"/proc/{master_pid}/cmdline").read_bytes().split(bytes(1))
    assert any(line.split()==["PPid:",str(parent)] for line in Path(f"/proc/{master_pid}/status").read_text().splitlines())
    cfg=dict(pair=pair,master=master_pid,supervisor=parent,supervisor_birth=birth(parent),g4=g4pid,g4_birth=birth(g4pid),
             driver=os.getpid(),driver_birth=birth(os.getpid()),deadline=time.time()+33*60)
    m.save(local/"guard.json",cfg)
    subprocess.run(["systemd-run","--user","--collect","--unit=forestcraft-tpu-official-recovery","/usr/bin/python3","-u",str(Path(__file__)),"watch"],
                   capture_output=True,check=True,timeout=15)
    assert subprocess.run(["systemctl","--user","is-active","--quiet","forestcraft-tpu-official-recovery"]).returncode==0
    return cfg
def watch():
    cfg=m.read(local/"guard.json")
    while time.time()<cfg["deadline"] and not (local/"returned").exists():
        if not all(same(cfg[k],cfg[k+"_birth"]) for k in ("driver","g4")):break
        time.sleep(.5)
    if not (local/"returned").exists():
        try:stop(cfg["pair"])
        finally:resume(cfg)
def release(cfg):
    assert master(peer)==cfg["master"] and master(leader)==cfg["g4"] and same(cfg["supervisor"],cfg["supervisor_birth"])
    fd=os.pidfd_open(cfg["supervisor"])
    try:
        if not same(cfg["supervisor"],cfg["supervisor_birth"]):raise RuntimeError("Unrelated management supervisor")
        signal.pidfd_send_signal(fd,signal.SIGSTOP)
        if command(peer,"exit").returncode:raise RuntimeError("Provider slot did not close")
    finally:os.close(fd)
    until=time.monotonic()+12
    while time.monotonic()<until and (m.c/(peer+".sock")).exists():time.sleep(.2)
    assert not (m.c/(peer+".sock")).exists() and master(leader)==cfg["g4"]
    time.sleep(3)
def launch(pair,deadline):
    # Only the local official Colab client touches ADC. Its single-use response feeds the connection owner on stdin.
    entry=Path.home()/".local/share/uv/tools/google-colab-cli/bin/python"
    fetch="""
import contextlib,ctypes,io,json,logging,resource,sys,time,urllib.parse
from colab_cli.auth import AuthProvider
from colab_cli.common import state
from colab_cli.commands.ssh import _build_ws_url
from colab_cli.client import COLAB_CLIENT_AGENT_HEADER
logging.disable(logging.CRITICAL);resource.setrlimit(resource.RLIMIT_CORE,(0,0));ctypes.CDLL(None).prctl(4,0,0,0,0)
peer,boot=sys.argv[1:3];assert peer=="sv-elf-tpu-v6e1"
with contextlib.redirect_stdout(io.StringIO()):
 state.auth_provider=AuthProvider.ADC;s=state.get_session(peer,ignore_missing_session=True)
assert s and s.name==peer and s.token_expires_at and s.token
url=_build_ws_url(s,"proxy");host=urllib.parse.urlsplit(s.url).hostname;now=time.time()
assert urllib.parse.urlsplit(url).hostname==host and s.url.startswith("https://")
end=min(float(sys.argv[3]),s.token_expires_at.timestamp()-2)
assert 60<end-now<=33*60
sys.stdout.buffer.write(json.dumps(dict(node=peer,boot=boot,issued_at=now,deadline=end,url=url,expected_host=host,expiry=s.token_expires_at.timestamp(),
 agent_key=COLAB_CLIENT_AGENT_HEADER["key"],agent_value=COLAB_CLIENT_AGENT_HEADER["value"])).encode())
"""
    with (local/"single-use-attempt").open("x") as mark:mark.write(str(time.time()))
    proc=subprocess.run([str(entry),"-I","-c",fetch,peer,m.current_learner()["boot"],str(deadline)],stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,timeout=30)
    if proc.returncode:raise RuntimeError("Official runtime ticket unavailable or expiring")
    try:
        return call(pair,'''
import ctypes
ctypes.CDLL(None).prctl(4,0,0,0,0)
payload=sys.stdin.buffer.read(65536);assert 0<len(payload)<65536 and not (trial/"process.json").exists()
with (trial/"channel.log").open("ab") as log:
 child=subprocess.Popen([sys.executable,"-I","-u",str(trial/"channel.py"),peer,str(trial)],stdin=subprocess.PIPE,stdout=log,stderr=log,start_new_session=True)
 try:child.stdin.write(payload);child.stdin.close()
 finally:del payload
rec=dict(pid=child.pid,at=time.time());(trial/"process.json").write_text(json.dumps(rec));print(json.dumps(rec))
''',proc.stdout)
    finally:del proc
def info(pair):
    return call(pair,'''
def read(n):return json.loads((trial/n).read_text()) if (trial/n).is_file() else None
rec=read("process.json") or {};pid=rec.get("pid",-1)
path=Path("/proc")/str(pid)/"cmdline"
live=path.is_file() and os.fsencode(trial/"channel.py") in path.read_bytes().split(bytes(1))
events=[]
if (trial/"channel.log").is_file():
 decoder=json.JSONDecoder()
 for line in (trial/"channel.log").read_text().splitlines():
  tail=line.lstrip()
  while tail:
   try:item,end=decoder.raw_decode(tail)
   except ValueError:break
   if item.get("event") in ("weight_frame","collector_ack","authenticated_role"):events.append(item)
   tail=tail[end:].lstrip()
acks=[q for q in events if q["event"]=="collector_ack"];weights=[q for q in events if q["event"]=="weight_frame"]
roles=sorted({q["role"] for q in events if q["event"]=="authenticated_role"})
print(json.dumps(dict(live=live,ready=read("ready.json"),handshake=read("handshake.json"),counters=read("counters.json"),roles=roles,
 ack_count=len(acks),frame_count=len(weights),last_ack=acks[-1] if acks else None,first_weight=weights[0] if weights else None,at=time.time())))
''')
def fresh_row(cut):
    n=m.native(cut+1,node=leader)
    assert n["pid"]==m.current_learner()["pid"]
    return next((r for r in n["records"] if r["epochs"] and not r["skipped"] and r["rows"]==sum(x[0] for x in r["ranks"].values()) and r["ranks"].get("900",[0,-1])[0] and r["ranks"]["900"][1]>cut),None)
def restored(before,original_master):
    due=time.monotonic()+170
    last=None
    while time.monotonic()<due:
        try:
            current=master(peer)
            if current==original_master:time.sleep(1);continue
            tp=s.ops.adm.actual()
            assert all(tp[k]==before[k] for k in ("boot","ppid","actor","native_sha")) and tp["native_engines"]==240 and not tp["restarts"]
            if not tp["connected"]:time.sleep(3);continue
            course=s.guest_course(47327)
            if last is None:last=m.native(2**31,node=leader)["version"]
            row=fresh_row(last)
            if row:
                m.record("official-restored",dict(master=current,course=course,actor=tp,fresh_ppo=row,cut=last,time=time.time()));return
        except (OSError,RuntimeError,ValueError,subprocess.SubprocessError):pass
        time.sleep(4)
    raise RuntimeError("The desktop route has not yet proved fresh TPU rows")
def main():
    local.mkdir(mode=0o700,exist_ok=True)
    lock=(local/"lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (local/"single-use-attempt").exists():raise RuntimeError("This authorized slot was already used")
    if not (local/"staged.json").exists():
        pair="one-"+secrets.token_hex(8)
        result=stage(pair);assert result["learner"]==m.current_learner()["pid"]
        m.save(local/"staged.json",dict(pair=pair,**result))
    if "stage" in sys.argv:return
    while not (m.w/"gce-own-result.json").exists():time.sleep(5)
    if m.read(m.root/"python/runs/forestcraft_colab/archetypes_state.json")["mastered"]:return
    pair=m.read(local/"staged.json")["pair"]
    before=s.ops.adm.actual()
    assert before["libtpu_mapped"] and before["native_engines"]==240 and not before["restarts"]
    assert s.guest_course(47327)==s.guest_course(47321)
    cut=m.native(2**31,node=leader)["version"]
    m.record("official-cutoff",dict(version=cut,pid=before["ppid"],actor=before["actor"],at=time.time()))
    cfg=guard(pair);proc=None;moved=False;admitted=None
    try:
        moved=True;release(cfg);started=launch(pair,cfg["deadline"]-90)
        due=time.monotonic()+120
        while time.monotonic()<due:
            q=info(pair)
            if not q["live"]:
                m.record("official-handshake-outcome",q);raise RuntimeError("Official connection ended before weight verification")
            if q["ready"] and q["ack_count"]>=1 and "T" in q["roles"]:
                row=fresh_row(cut)
                if row:
                    admitted=dict(cut=cut,fresh_ppo=row,connection=q,process=started,pair=pair,at=time.time());m.record("official-first-ppo",admitted);break
            time.sleep(4)
        if not admitted:raise RuntimeError("No verified installed weight and committed PPO row before the admission deadline")
        proc=subprocess.Popen([TRAINING_PYTHON,"-u",str(m.w/"measure.py"),"official240"],cwd=m.w)
        while proc.poll() is None:
            if time.time()>=min(cfg["deadline"]-135,admitted["connection"]["ready"]["trial_ends"]-25):raise RuntimeError("Measurement reached the ticket deadline")
            q=info(pair)
            if not q["live"]:raise RuntimeError("Official connection closed during measurement")
            time.sleep(8)
        if proc.returncode:raise RuntimeError("The full training measurement did not finish")
        m.record("official-evidence",info(pair))
    finally:
        if proc and proc.poll() is None:proc.terminate();proc.wait(timeout=16)
        try:m.record("official-closed",stop(pair))
        finally:
            resume(cfg);(local/"returned").touch()
        if moved:restored(before,cfg["master"])
    doc=m.read(m.report/"two-core-official240.json");assert doc["wall_seconds"]>=600
    s.fresh.audit("two-core-official240.json","wide240-official")
    s.probe.capture("wide240-official","g4-240-tpu-official-single-session",before["ppid"])
    m.record("official-result",dict(versions=doc["versions"],valid_sps=doc["valid_sps"],tpu_sps=doc["tpu_sps"],gain=doc["group_gain"],time=time.time()))
if __name__=="__main__":
    if sys.argv[1:]==["watch"]:watch()
    else:main()
