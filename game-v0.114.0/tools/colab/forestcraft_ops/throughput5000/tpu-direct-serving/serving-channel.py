"""Spend one short-lived, named Colab session capability on a single official SSH-over-WebSocket handshake."""
import contextlib
import ctypes
import hashlib
import hmac
import json
import os
import resource
import re
import selectors
import signal
import socket
import subprocess
import struct
import sys
import tempfile
import threading
import time
from pathlib import Path

resource.setrlimit(resource.RLIMIT_CORE,(0,0))
ctypes.CDLL(None).prctl(4,0,0,0,0)
os.umask(0o077)
import websocket
websocket.enableTrace(False)
node=sys.argv[1]
assert re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*",node)
work=Path(sys.argv[2]).resolve()
base=Path("/content/sv_rl/throughput5000/tpu-official-ssh")
assert work.parent==base/node and (work/"known_hosts").is_file()
camp=Path("/content/sv_rl");token=bytes.fromhex((camp/".bridge-token").read_text().strip())
assert len(token)==32
def record(name,data):
    p=work/name;t=p.with_suffix(".new");t.write_text(json.dumps(data));os.replace(t,p)
event_lock=threading.Lock()
def emit(event,**data):
    with event_lock:
        sys.stdout.write(json.dumps(dict(event=event,at=time.time(),**data))+"\n")
        sys.stdout.flush()
def exact(sock,length):
    data=bytearray(length);view=memoryview(data);used=0
    while used<length:
        got=sock.recv_into(view[used:])
        if not got:raise EOFError
        used+=got
    return data
def transfer_policies(receiver,source,role,serving):
    last=None
    while True:
        req=exact(receiver,40);have,digest=struct.unpack("<q32s",req)
        if last==(have,digest):emit("collector_ack",version=have,sha256=digest.hex(),serving=serving)
        source.sendall(req);header=exact(source,57)
        v,delta,size,n,new_digest=struct.unpack("<qBQQ32s",header)
        if delta not in (0,1) or not 0<size<=512<<20 or not 0<n<=512<<20:raise ValueError("invalid weight header")
        receiver.sendall(header);remaining=n
        while remaining:
            block=source.recv(min(256<<10,remaining))
            if not block:raise EOFError
            receiver.sendall(block);remaining-=len(block)
        emit("weight_frame",version=v,base=have,sha256=new_digest.hex(),delta=bool(delta),wire_bytes=n,raw_bytes=size,serving=serving,codec=role.decode())
        last=(v,new_digest)
def pipe_weights(conn):
    try:
        conn.settimeout(6);head=bytearray()
        while len(head)<33:
            data=conn.recv(33-len(head))
            if not data:return
            head.extend(data)
        role=bytes(head[-1:])
        if not hmac.compare_digest(head[:32],token) or role not in (b"D",b"Z",b"W",b"C",b"T"):return
        target=47321 if role in (b"C",b"T") else 47325
        with socket.create_connection(("127.0.0.1",target),timeout=8) as source:
            source.settimeout(None);conn.settimeout(None)
            source.sendall(head)
            emit("authenticated_role",role=role.decode(),source_port=target,serving=True)
            if role in (b"D",b"Z"):
                source.settimeout(140);conn.settimeout(140)
                transfer_policies(conn,source,role,True)
                return
            with selectors.DefaultSelector() as sel:
                sel.register(conn,selectors.EVENT_READ);sel.register(source,selectors.EVENT_READ)
                while events:=sel.select(140):
                    for key,_ in events:
                        first=key.fileobj;second=conn if first is source else source
                        data=first.recv(256<<10)
                        if not data:return
                        second.sendall(data)
    except (OSError,ValueError,EOFError):pass
    finally:conn.close()
def accept_weights(gate):
    while True:
        try:client,_=gate.accept()
        except OSError:return
        threading.Thread(target=pipe_weights,args=(client,),daemon=True).start()
def main():
    # Auth is piped once. The learner receives no ADC, refresh token, or management SSH key.
    auth=json.load(sys.stdin);sys.stdin.close()
    if auth["node"]!=node or auth["expiry"]<=time.time()+20:raise ValueError("invalid ticket interval")
    if Path("/proc/sys/kernel/random/boot_id").read_text().strip()!=auth["boot"]:raise RuntimeError("learner boot changed")
    if auth["agent_key"]!="X-Colab-Client-Agent" or auth["agent_value"]!="colab-cli":raise ValueError("unknown provider client")
    import urllib.parse
    url=auth.pop("url");u=urllib.parse.urlsplit(url)
    if u.scheme!="wss" or u.path!="/colab/ssh" or u.hostname!=auth["expected_host"] or u.username or u.password:raise ValueError("unexpected provider endpoint")
    expiry=auth["expiry"]
    began_at=auth["issued_at"]
    duration=min(float(auth["deadline"])-time.time(),expiry-time.time())
    if auth.get("purpose")!="current-pair-training" or auth.get("connection")!=work.name or not time.time()-90 < began_at <= time.time()+3 or not 40 < duration <= 2*3600:
        raise ValueError("Invalid single-use trial deadline")
    until=time.time()+duration
    signal.setitimer(signal.ITIMER_REAL, duration)
    del u
    with tempfile.TemporaryDirectory(dir="/dev/shm",prefix="forestcraft-tpu-field-"+work.name+"-") as memory:
        ephemeral=Path(memory);identity=ephemeral/"identity";ctl=ephemeral/"control"
        subprocess.run(["ssh-keygen","-q","-t","ed25519","-N","","-C","forestcraft-weight-trial","-f",str(identity)],check=True,stdin=subprocess.DEVNULL)
        pub=identity.with_suffix(".pub").read_text().strip()
        busy=0
        try:
            while True:
                ws=websocket.WebSocket(enable_multithread=True)
                try:
                    ws.connect(url,header=["X-Colab-Ssh-Pubkey: "+pub,auth["agent_key"]+": "+auth["agent_value"]],timeout=15,redirect_limit=0)
                    break
                except Exception as exc:
                    # A provider close can outlast the previous desktop SSH process. Wait for that same slot.
                    reason=None;limit=None
                    try:
                        response=json.loads(getattr(exc,"resp_body",None) or b"{}")
                        if response.get("error")=="already-active-session":
                            reason="already-active-session";n=response.get("limit")
                            if type(n) is int and 1<=n<=5:limit=n
                    except (TypeError,ValueError,AttributeError):pass
                    status=getattr(exc,"status_code",None)
                    record("handshake.json",dict(connected=False,error_type=type(exc).__name__,http=status,reason=reason,advertised_limit=limit,at=time.time()))
                    ws.close()
                    headers=getattr(exc,"resp_headers",None) or {}
                    hint=str(headers.get("retry-after","")).strip()
                    delay=max(12*(busy+1),int(hint) if hint.isdecimal() else 0)
                    if status!=429 or reason!="already-active-session" or busy>=2 or delay>45 or time.time()+delay+60>=until:
                        raise RuntimeError("provider SSH handshake refused") from None
                    busy+=1;time.sleep(delay)
        finally:
            del url,auth
        ws.settimeout(None)
        record("handshake.json",dict(connected=True,at=time.time(),ticket_expires_at=expiry,credential_input="anonymous pipe",reused=False,busy_responses=busy))
        with contextlib.ExitStack() as stack:
            stack.callback(ws.close)
            gate=stack.enter_context(socket.socket());gate.bind(("127.0.0.1",0));gate.listen(4)
            threading.Thread(target=accept_weights,args=(gate,),daemon=True).start()
            bridge=stack.enter_context(socket.socket());bridge.bind(("127.0.0.1",0));bridge.listen(1);bridge.settimeout(12)
            args=["ssh","-F","/dev/null","-nNT","-p",str(bridge.getsockname()[1]),"-i",str(identity),
                "-o","IdentitiesOnly=yes","-o","BatchMode=yes","-o","PasswordAuthentication=no","-o","KbdInteractiveAuthentication=no",
                "-o","StrictHostKeyChecking=yes","-o","HostKeyAlias=forestcraft-"+node,"-o","UserKnownHostsFile="+str(work/"known_hosts"),
                "-o","ExitOnForwardFailure=yes","-o","ServerAliveInterval=12","-o","ServerAliveCountMax=3","-o","ControlMaster=yes","-o","ControlPath="+str(ctl),
                "-R","127.0.0.1:47327:127.0.0.1:"+str(gate.getsockname()[1])]
            args+=["root@127.0.0.1"]
            sshlog=stack.enter_context((work/"ssh.log").open("ab"))
            child=subprocess.Popen(args,stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=sshlog)
            def close_child():
                if child.poll() is None:
                    child.terminate()
                    try:child.wait(timeout=6)
                    except subprocess.TimeoutExpired:child.kill();child.wait()
            stack.callback(close_child)
            conn,peer=bridge.accept();stack.enter_context(conn);conn.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1);bridge.close()
            stop=threading.Event();counts=[0,0]
            def sender():
                try:
                    while data:=conn.recv(128<<10):
                        ws.send_binary(data);counts[0]+=len(data)
                except (OSError,websocket.WebSocketException):pass
                finally:stop.set()
            def receiver():
                try:
                    while not stop.is_set():
                        op,data=ws.recv_data()
                        if op==websocket.ABNF.OPCODE_CLOSE:return
                        if op in (websocket.ABNF.OPCODE_BINARY,websocket.ABNF.OPCODE_TEXT):
                            conn.sendall(data);counts[1]+=len(data)
                except (OSError,websocket.WebSocketException):pass
                finally:stop.set()
            for fn in (sender,receiver):threading.Thread(target=fn,daemon=True).start()
            end=time.monotonic()+25
            while not ctl.is_socket() and child.poll() is None and not stop.wait(.1) and time.monotonic()<end:pass
            if not ctl.is_socket() or child.poll() is not None:raise RuntimeError("SSH did not authenticate and establish the remote loopback forward")
            check=subprocess.run(["ssh","-F","/dev/null","-S",str(ctl),"-O","check","root@127.0.0.1"],stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=6)
            if check.returncode:raise RuntimeError("SSH control check failed")
            identity.unlink(missing_ok=True);identity.with_suffix(".pub").unlink(missing_ok=True)
            began=time.time()
            record("ready.json",dict(at=began,pid=os.getpid(),ssh_pid=child.pid,trial_ends=until,ticket_expires_at=expiry,
                host_key_alias="forestcraft-"+node,collector_loopback=47327,trajectory_source_loopback=47321,serving_weight_route="origin47325",provider_transport="official Colab SSH WebSocket",ephemeral_ssh_private_key_removed=True))
            while child.poll() is None and time.time()<until and not stop.wait(3):
                record("counters.json",dict(time=time.time(),ssh_bytes_from_learner=counts[0],ssh_bytes_to_learner=counts[1]))
            record("closed.json",dict(time=time.time(),child_code=child.poll(),bounded_trial_ended=time.time()>=until))
if __name__=="__main__":
    def terminate(*_):raise SystemExit
    signal.signal(signal.SIGTERM,terminate)
    signal.signal(signal.SIGALRM,terminate)
    try:main()
    except BaseException as exc:
        emit("terminated",error_type=type(exc).__name__)
        raise SystemExit(1)
