"""Fixed SSH commands for the Forestcraft weight trial on the collector."""
import hashlib,hmac,ipaddress,json,os,select,socket,sys,tempfile,time,zlib
from pathlib import Path

WORK=Path(__file__).resolve().parent
CAMP=Path("/content/sv_rl")
CONFIG=json.loads((WORK/"endpoint.json").read_text())
assert Path("/proc/sys/kernel/random/boot_id").read_text().strip()==CONFIG["boot"]
def exact(file,n):
    out=bytearray()
    while len(out)<n:
        data=file.read(n-len(out))
        if not data:raise EOFError("incomplete transfer")
        out.extend(data)
    return bytes(out)
def benchmark():
    # Only a predeclared file length and the exact frozen weight pair are accepted.
    manifest=json.loads((WORK/"fixture.json").read_text());remaining=manifest["wire_bytes"]
    print("READY",flush=True);started=time.monotonic();sha=hashlib.sha256()
    with tempfile.TemporaryFile(dir=WORK) as wire:
        while remaining:
            chunk=exact(sys.stdin.buffer,min(remaining,256<<10))
            sha.update(chunk);wire.write(chunk);remaining-=len(chunk)
        arrived=time.monotonic();assert sha.hexdigest()==manifest["wire_sha256"]
        wire.seek(0);decoder=zlib.decompressobj();rawhash=hashlib.sha256();size=0
        with (WORK/"base.pt").open("rb") as old:
            while chunk:=wire.read(64<<10):
                while True:
                    delta=decoder.decompress(chunk,256<<10);base=old.read(len(delta));assert len(base)==len(delta)
                    rawhash.update((int.from_bytes(delta,"little")^int.from_bytes(base,"little")).to_bytes(len(delta),"little"))
                    size+=len(delta);chunk=decoder.unconsumed_tail
                    if not chunk and len(delta)<256<<10:break
            assert decoder.eof and not decoder.unused_data and not old.read(1)
        assert rawhash.hexdigest()==manifest["target_sha256"] and size==manifest["raw_bytes"]
    print(json.dumps(dict(receive_s=arrived-started,decode_and_verify_s=time.monotonic()-arrived,raw_bytes=size,wire_bytes=manifest["wire_bytes"],
                          target_sha256=rawhash.hexdigest(),peer=os.environ.get("SSH_CONNECTION","").split()[:1])))
def channel():
    token=bytes.fromhex((CAMP/".bridge-token").read_text().strip())
    assert len(token)==32
    with socket.socket(socket.AF_INET,socket.SOCK_STREAM) as server:
        server.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
        server.bind(("127.0.0.1",CONFIG["port"]));server.listen(3);server.settimeout(60)
        while True:
            conn,_=server.accept()
            with conn:
                conn.settimeout(8);head=bytearray()
                while len(head)<33:
                    data=conn.recv(33-len(head))
                    if not data:break
                    head.extend(data)
                if not hmac.compare_digest(head[:32],token) or head[-1:] not in (b"D",b"W",b"Z"):continue
                conn.settimeout(None);conn.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1)
                sys.stdout.buffer.write(head);sys.stdout.buffer.flush()
                while True:
                    readable,_,_=select.select([0,conn],[],[],120)
                    if not readable:return
                    for fd in readable:
                        if fd==0:
                            data=os.read(0,256<<10)
                            if not data:return
                            conn.sendall(data)
                        else:
                            data=conn.recv(64<<10)
                            if not data:return
                            sys.stdout.buffer.write(data);sys.stdout.buffer.flush()
                return
if __name__=="__main__":
    command=os.environ.get("SSH_ORIGINAL_COMMAND",sys.argv[1] if len(sys.argv)==2 else "")
    if command=="identify":print(ipaddress.ip_address(os.environ["SSH_CONNECTION"].split()[0]))
    elif command=="sample":benchmark()
    elif command=="weights":channel()
    else:raise SystemExit(2)
