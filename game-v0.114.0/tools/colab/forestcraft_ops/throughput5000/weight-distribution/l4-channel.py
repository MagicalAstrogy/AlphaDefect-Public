"""Serve only authenticated weight reads over a host-key-pinned outbound SSH connection."""
import fcntl,hmac,json,os,selectors,signal,socket,subprocess,sys,time
from pathlib import Path
work=Path(__file__).resolve().parent;cfg=json.loads((work/"link.json").read_text());node=cfg["node"]
assert Path("/proc/sys/kernel/random/boot_id").read_text().strip()==cfg["learner_boot"]
def ssh(command):
    return ["ssh","-F","/dev/null","-T","-o","BatchMode=yes","-o","IdentitiesOnly=yes","-o","PasswordAuthentication=no",
            "-o","KbdInteractiveAuthentication=no","-o","StrictHostKeyChecking=yes","-o","ClearAllForwardings=yes","-o","ConnectTimeout=8",
            "-o","ServerAliveInterval=10","-o","ServerAliveCountMax=3","-o","HostKeyAlias="+cfg["alias"],
            "-o","UserKnownHostsFile="+str(work/"known_hosts"),"-i",str(work/"link_ed25519"),cfg["user"]+"@"+cfg["host"],command]
def run():
    lock=(work/"run.lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    token=bytes.fromhex((Path("/content/sv_rl")/".bridge-token").read_text().strip())
    until=cfg["expires_at"];assert len(token)==32
    def stop(*_):raise SystemExit
    signal.signal(signal.SIGTERM,stop)
    while time.time()<until:
        client=None;source=None
        try:
            client=subprocess.Popen(ssh("weights"),stdin=subprocess.PIPE,stdout=subprocess.PIPE,bufsize=0)
            with selectors.DefaultSelector() as sel:
                sel.register(client.stdout,selectors.EVENT_READ)
                if not sel.select(75):raise TimeoutError("No receiver opened the private weight port")
            head=bytearray()
            while len(head)<33:
                data=os.read(client.stdout.fileno(),33-len(head))
                if not data:raise EOFError("receiver closed")
                head.extend(data)
            if not hmac.compare_digest(head[:32],token) or head[-1:] not in (b"D",b"W",b"Z"):raise ValueError("unknown weight channel")
            source=socket.create_connection(("127.0.0.1",cfg["source_port"]),timeout=8);source.settimeout(None);source.sendall(head)
            print("Opened verified weight request",head[-1:].decode(),round(time.time()),flush=True)
            with selectors.DefaultSelector() as sel:
                sel.register(client.stdout,selectors.EVENT_READ);sel.register(source,selectors.EVENT_READ)
                while True:
                    events=sel.select(120)
                    if not events:raise TimeoutError("No weight activity")
                    for key,_ in events:
                        if key.fileobj is source:
                            data=source.recv(256<<10)
                            if not data:raise EOFError("learner source closed")
                            view=memoryview(data)
                            while view:view=view[os.write(client.stdin.fileno(),view):]
                        else:
                            data=os.read(client.stdout.fileno(),64<<10)
                            if not data:raise EOFError("collector disconnected")
                            source.sendall(data)
        except (OSError,ValueError,EOFError) as exc:
            print(type(exc).__name__,str(exc)[:90],flush=True)
        finally:
            if source:source.close()
            if client:
                if client.poll() is None:client.terminate()
                try:client.wait(timeout=6)
                except subprocess.TimeoutExpired:client.kill();client.wait()
                client.stdout.close();client.stdin.close()
        time.sleep(1)
if __name__=="__main__":run()
