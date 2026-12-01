"""Sample bounded kernel wait counters on the currently registered TPU actor."""
def _measure_forestcraft_waits():
    import collections
    import json
    import os
    import time
    from pathlib import Path
    import psutil

    home=Path("/content/sv_rl/tpu-v6e1")
    reg=json.loads((home/"collector-start.json").read_text())
    assert reg["boot"]==Path("/proc/sys/kernel/random/boot_id").read_text().strip() and reg["rank"]==900
    parent=psutil.Process(reg["pid"]);workers=[p for p in parent.children() if any("spawn_main" in a for a in p.cmdline())]
    assert len(workers)==1
    actor=workers[0];proc=Path("/proc")/str(actor.pid)
    waits=collections.Counter();groups=collections.Counter();buckets=[];native_writes=[]
    native_pipes={}
    def identify():
        for sim in actor.children():
            try:
                if sim.name()!="dotnet":continue
                ends=Path("/proc")/str(sim.pid)/"fd"
                for fd,role in ((0,"native_input"),(1,"native_output")):
                    link=os.readlink(ends/str(fd))
                    if link.startswith("pipe:"):native_pipes[link]=(role,sim.create_time())
            except (psutil.Error,OSError):continue
    identify()
    start=time.monotonic();at=time.time();interval=collections.Counter()
    while time.monotonic()-start<38:
        wait=(proc/"wchan").read_text().strip()
        try:
            call=(proc/"syscall").read_text().split()
        except (OSError,PermissionError):call=[]
        role=""
        if call and call[0] in ("0","1","19","20") and len(call)>1:
            fd=int(call[1],0)
            try:
                link=os.readlink(proc/"fd"/str(fd))
                # Classify pipe endpoints without logging their inode or unrelated filenames.
                if wait=="pipe_write" and link.startswith("pipe:") and link not in native_pipes:
                    identify()
                if link in native_pipes:
                    role,birth=native_pipes[link]
                    if wait=="pipe_write" and role=="native_input":
                        native_writes.append([round(time.time()-birth,2),int(call[3],0)])
                else:
                    role="other_pipe" if link.startswith("pipe:") else "socket" if link.startswith("socket:") else "other"
            except OSError:pass
        waits[wait]+=1;groups[role or (call[0] if call else "unavailable")]+=1;interval[wait+" "+role]+=1
        if time.monotonic()-start>=len(buckets)*5+5:
            buckets.append(dict(seconds=round(time.monotonic()-start,1),waits=dict(interval)));interval.clear()
        time.sleep(.08)
    print("FORESTCRAFT_WAITS "+json.dumps(dict(pid=actor.pid,collector=parent.pid,boot=reg["boot"],bundle=reg["release"],
          time=at,seconds=time.monotonic()-start,waits=waits,syscall_groups=groups,buckets=buckets,pipes=len(native_pipes),
          native_input_age_seconds_and_request_bytes=native_writes)))
_measure_forestcraft_waits()
del _measure_forestcraft_waits
