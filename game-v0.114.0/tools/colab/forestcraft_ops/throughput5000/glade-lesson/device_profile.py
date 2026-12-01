"""Read aggregate counters from the assigned TPU collector and its XLA cache."""
def _profile_forestcraft_tpu():
    import collections
    import json
    import time
    from pathlib import Path
    import psutil

    base=Path("/content/sv_rl")
    folder=base/"tpu-v6e1"
    run=base/"runs/collector"
    read=lambda path:json.loads(path.read_text())
    boot=Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    rec=read(folder/"collector-start.json")
    assert boot==read(folder/"host.json")["boot"]==rec["boot"] and rec["rank"]==900
    process=psutil.Process(rec["pid"])
    assert any(arg.endswith("/tools/remote/remote_actors.py") for arg in process.cmdline())
    span=time.time()-3300
    points=[]
    with (folder/"field-telemetry.jsonl").open("rb") as f:
        f.seek(max(0,f.seek(0,2)-1_000_000))
        for line in f:
            try:x=json.loads(line)
            except ValueError:continue
            if x["time"]>=span and x["boot"]==boot:
                keys=("time","pid","cpu","envs","actors","sent","version","restarts","available_gib","tpu_duty_percent","weight_transfer_s")
                points.append({k:x.get(k) for k in keys})
    compile_files=[]
    for p in (run/"xla-cache").rglob("*"):
        info=p.stat()
        if p.is_file() and info.st_size and info.st_mtime>=span:
            compile_files.append([info.st_mtime,info.st_size])
    repack=[]
    with (folder/"trajectory-relay-47321.jsonl").open("rb") as f:
        f.seek(max(0,f.seek(0,2)-850000))
        for line in f:
            try:x=json.loads(line)
            except ValueError:continue
            if x["time"]>=span:
                repack.append({k:x.get(k) for k in ("time","frames","input_bytes","output_bytes","encode_wall")})
    signals=collections.Counter()
    with (folder/"collect.log").open("rb") as f:
        f.seek(rec["log_offset"])
        for row in f:
            if b"Compiled TPU policy for the " in row or b"Using lazy TPU policy for the " in row:
                signals[row.decode(errors="replace").strip()[-90:]]+=1
            elif b"recompile_limit" in row:signals["dynamo_recompile_limit"]+=1
    packets=[]
    for line in Path("/proc/net/tcp").read_text().splitlines()[1:]:
        c=line.split()
        left=int(c[1].split(":")[-1],16);right=int(c[2].split(":")[-1],16)
        if c[3]=="01" and (left in (47321,47327) or right in (47321,47327)):
            tx,rx=[int(v,16) for v in c[4].split(":")]
            packets.append([left if left in (47321,47327) else 0,right if right in (47321,47327) else 0,tx,rx])
    print("FORESTCRAFT_PROFILE "+json.dumps(dict(boot=boot,pid=process.pid,bundle=rec["release"],points=points,
          cache_writes=compile_files,repack=repack,compile_messages=signals,loopback_queue_bytes=packets,time=time.time()),separators=(",",":")))
_profile_forestcraft_tpu()
del _profile_forestcraft_tpu
