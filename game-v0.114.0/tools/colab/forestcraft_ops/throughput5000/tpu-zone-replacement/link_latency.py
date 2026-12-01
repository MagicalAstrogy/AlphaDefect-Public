"""Measure the active actor's course-response latency through its existing Forestcraft connection."""
import importlib
import json
from pathlib import Path
import statistics
import sys
import time
from locate import here,t,read,record
sys.path.insert(0,str(t/"tpu-v6e1"))
m=importlib.import_module("tpu-control")

request=r"""
import socket,struct,zlib
def exact(sock,size):
    data=bytearray()
    while len(data)<size:
        block=sock.recv(size-len(data))
        if not block:raise EOFError
        data.extend(block)
    return data
with socket.create_connection(('127.0.0.1',port),timeout=5) as sock:
    assert token_file.stat().st_mode & 0o077 == 0
    data=bytes.fromhex(token_file.read_text().strip())
    assert len(data)==32
    sock.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1)
    sock.sendall(data+b'C')
    del data
    times=[]
    for _ in range(7):
        began=time.monotonic()
        sock.sendall(b'?')
        prefix=exact(sock,20)
        assert prefix[:4]==b'SLS2'
        header,body=struct.unpack_from('<QQ',prefix,4)
        assert 8<header<8192 and 0<body<1024
        obj=exact(sock,header);extra=exact(sock,body)
        elapsed=time.monotonic()-began
        size,=struct.unpack_from('<Q',obj)
        assert json.loads(obj[8:8+size])==[] and zlib.decompress(extra)==b''
        course=dict(json.loads(obj[8+size:])["__d"])
        assert course['character'].endswith('CHARACTER_FORESTCRAFT_CHARACTER') and course['nostalgic_cards'] and course['full_card_pool']
        times.append(elapsed)
        time.sleep(.2)
    print(json.dumps(dict(pid=pid,port=port,seconds=times,epoch=course['epoch'],phase=course['phase'],at=time.time())))
"""


def main():
    binding=read(m.c/"active-direct-state.json");path=Path(binding["directory"]);auth=read(path/"serving.json")
    active=read(path/"active.json")
    assert not (path/"maintenance").exists() and active["pair"]==auth["pair"]
    source=m.current_learner()
    assert (source["boot"],auth["device"]["boot"])==(binding["g4_boot"],binding["tpu_boot"])
    body=r"""
p=json.loads((w/'collector-start.json').read_bytes());pid=p['pid']
args=[os.fsdecode(a) for a in (Path('/proc')/str(pid)/'cmdline').read_bytes().split(bytes(1)) if a]
assert args[args.index('--rank0')+1]=='900' and args[args.index('--host')+1]=='127.0.0.1' and args[args.index('--device')+1]=='tpu'
port=int(args[args.index('--port')+1]);token_file=Path(args[args.index('--token-file')+1])
assert token_file==b/'.bridge-token' and pid==expected_pid
"""
    remote=m.inspect_direct(body+request,expected_pid=auth["device"]["pid"])
    body=r"""
import json,time
from pathlib import Path
b=Path('/content/sv_rl')
assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==boot and int((b/'forestcraft-job.pid').read_text())==pid
cfg=json.loads((b/'memory-update/train-config.json').read_bytes())
port=cfg['bridge_port'];token_file=Path(cfg['bridge_token_file'])
assert token_file==b/'.bridge-token'
"""
    local=json.loads(m.remote(m.leader,'boot='+repr(source['boot'])+'\npid='+repr(source['pid'])+'\n'+body+request,timeout=35))
    assert read(path/"active.json")["pair"]==active["pair"] and local["epoch"]==remote["epoch"]
    record("course-link-"+source["boot"][:8],dict(g4=local,tpu=remote,source_boot=source["boot"],peer_boot=auth["device"]["boot"],
             pair=active["pair"],median_ms={role:round(statistics.median(q["seconds"])*1000,2) for role,q in (("g4",local),("tpu",remote))},at=time.time()))
    print("Median milliseconds",round(statistics.median(local["seconds"])*1000,2),round(statistics.median(remote["seconds"])*1000,2))


if __name__=="__main__":
    main()
