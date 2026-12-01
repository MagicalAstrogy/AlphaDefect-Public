"""Measure CPU and CUDA rollout inference on one candidate using identical frozen weights and seeds."""
import argparse
import hashlib
import json
import os
import signal
import socket
import statistics
import struct
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import psutil
import pynvml


def write(path,obj):
    tmp=path.with_suffix(".pending");tmp.write_text(json.dumps(obj,indent=2)+"\n");os.replace(tmp,path)


def recvn(sock,size):
    chunks=bytearray()
    while len(chunks)<size:
        data=sock.recv(min(256<<10,size-len(chunks)))
        if not data:raise ConnectionError("Peer closed before the frame was complete")
        chunks.extend(data)
    return bytes(chunks)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--release",type=Path,required=True);ap.add_argument("--config",type=Path,required=True)
    ap.add_argument("--token-file",type=Path,required=True);ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--port",type=int,default=47321);ap.add_argument("--measure-s",type=int,default=240);ap.add_argument("--warm-s",type=int,default=80)
    a=ap.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    assert Path("/proc/self/cgroup").read_text().strip()=="0::/"
    sys.path.insert(0,str(a.release/"python"))
    import numpy as np
    import torch
    from sts2rl.bridge import BridgeServer,load_token,recv_frame
    assert torch.cuda.is_available()
    pynvml.nvmlInit();gpu=pynvml.nvmlDeviceGetHandleByIndex(0)
    token=load_token(a.token_file)
    frozen=a.output/"frozen-actor.pt";course=a.output/"frozen-course.json"
    if not frozen.exists():
        with socket.create_connection(("127.0.0.1",a.port),20) as s:
            s.settimeout(120);s.sendall(token+b"W"+struct.pack("<q",-1))
            version,size=struct.unpack("<qQ",recvn(s,16))
            assert 0<size<180_000_000
            tmp=frozen.with_suffix(".part")
            with tmp.open("wb") as f:
                left=size
                while left:
                    block=recvn(s,min(256<<10,left));f.write(block);left-=len(block)
            os.replace(tmp,frozen)
        snap=torch.load(frozen,map_location="cpu",mmap=True,weights_only=False);assert int(snap["version"])==version
        del snap
    else:version=int(torch.load(frozen,map_location="cpu",mmap=True,weights_only=False)["version"])
    if not course.exists():
        with socket.create_connection(("127.0.0.1",a.port),20) as s:
            s.settimeout(30);s.sendall(token+b"C?");arch,_=recv_frame(s)
        assert arch["epoch"]>=0 and arch["nostalgic_cards"] and arch["full_card_pool"]
        write(course,arch)
    config=json.loads(a.config.read_text());assert config["full_card_pool"] and config["nostalgic_cards"]
    with frozen.open("rb") as f:hash_weights=hashlib.file_digest(f,"sha256").hexdigest()
    shape=dict(vcpu=psutil.cpu_count(),ram_bytes=psutil.virtual_memory().total,gpu=torch.cuda.get_device_name(0),
               gpu_bytes=int(pynvml.nvmlDeviceGetMemoryInfo(gpu).total),torch=torch.__version__,version=version,sha256=hash_weights,epoch=json.loads(course.read_text())["epoch"])
    write(a.output/"hardware.json",shape)
    secret=os.urandom(32)
    priv=a.output/".local-only-token"
    with os.fdopen(os.open(priv,os.O_CREAT|os.O_TRUNC|os.O_WRONLY,0o600),"w") as f:f.write(secret.hex())
    actor=a.release/"tools/remote/remote_actors.py"
    def trial(device,envs):
        dest=a.output/f"{device}-2x{envs}";dest.mkdir(exist_ok=True)
        if (dest/"measured.json").exists():
            old=json.loads((dest/"measured.json").read_text());assert old["weights_sha256"]==hash_weights;return old
        lock=threading.Lock();count={700:0,701:0};modes={};bad=[]
        def received(item):
            kind,rank,trajectory=item
            try:
                valid=(kind=="traj" and rank in count and len(trajectory["ragged"])==trajectory["len"]
                       and np.all(trajectory["ragged"].header[:,0]==30) and np.all(trajectory["vers"]==version))
                with lock:
                    if not valid:bad.append("Invalid frozen trajectory");return
                    count[rank]+=int(trajectory["len"])
                    key=str(trajectory["mode"]);modes[key]=modes.get(key,0)+int(trajectory["len"])
            except (KeyError,TypeError,AttributeError) as exc:bad.append(type(exc).__name__)
        server=BridgeServer("127.0.0.1",0,secret,received,frozen,archetype_path=course)
        server.set_version(version);port=server.sock.getsockname()[1]
        args=[sys.executable,"-I","-u",str(actor),"--config",str(a.config),"--run-dir",str(dest),
              "--host","127.0.0.1","--port",str(port),"--token-file",str(priv),"--weights",str(dest/"weights.pt"),
              "--actors","2","--envs",str(envs),"--actor-threads","2","--rank0","700","--device",device]
        env=dict(os.environ,OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
        with (dest/"actor.log").open("ab") as log:
            proc=subprocess.Popen(args,env=env,cwd=a.release,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
        launched=time.monotonic()
        try:
            warm_since=None
            while warm_since is None or time.monotonic()-warm_since<a.warm_s:
                assert proc.poll() is None and not bad
                if time.monotonic()-launched>600:raise TimeoutError("Both real actors must deliver frozen trajectories")
                if min(count.values())>0 and warm_since is None:warm_since=time.monotonic()
                time.sleep(1)
            with lock:base=dict(count);base_mode=dict(modes)
            start=time.monotonic();cpu=[];used_gpu=[];vram=[];ram_available=[];psutil.cpu_percent()
            while time.monotonic()-start<a.measure_s:
                assert proc.poll() is None and not bad
                cpu.append(psutil.cpu_percent(interval=1))
                used_gpu.append(int(pynvml.nvmlDeviceGetUtilizationRates(gpu).gpu));vram.append(int(pynvml.nvmlDeviceGetMemoryInfo(gpu).used))
                ram_available.append(psutil.virtual_memory().available)
                if vram[-1]>=19_000_000_000:raise RuntimeError("Candidate exceeded the VRAM limit")
            end=time.monotonic()
            with lock:rows={k:count[k]-base[k] for k in base};mode={k:modes[k]-base_mode.get(k,0) for k in modes}
            gpu_pids={int(x.pid) for x in pynvml.nvmlDeviceGetComputeRunningProcesses(gpu)}
            descendants=psutil.Process(proc.pid).children(recursive=True)
            actor_gpu_pids=sorted(p.pid for p in descendants if p.pid in gpu_pids)
            engines=[p for p in descendants if p.name()=="dotnet"]
            max_engine_private=max((p.memory_full_info().uss for p in engines),default=0)
            st=json.loads((dest/"collector.json").read_text())
            assert st["alive"]==2 and st["restarts"]==0 and st["archetype_epoch"]==shape["epoch"] and st["version"]==version
            assert (len(actor_gpu_pids)>=2 if device=="cuda" else not actor_gpu_pids)
            receipt=dict(device=device,actors=2,envs_per_actor=envs,actor_threads=2,actual_env_processes=len(engines),
                         weights_sha256=hash_weights,policy=version,epoch=shape["epoch"],rows_by_rank=rows,rows_by_mode=mode,
                         elapsed=end-start,generated_decisions_per_second=sum(rows.values())/(end-start),cpu_mean=statistics.mean(cpu),
                         min_available_ram_bytes=min(ram_available),max_engine_private_bytes=max_engine_private,
                         gpu_mean=statistics.mean(used_gpu),gpu_peak_bytes=max(vram),gpu_actor_pids=actor_gpu_pids,
                         invalid_frames=server.stats()["remote_bad"],warm_seconds=a.warm_s,seed=config["seed"])
            assert receipt["actual_env_processes"]==2*envs and min(rows.values())>0 and receipt["invalid_frames"]==0
            write(dest/"measured.json",receipt);print(json.dumps(receipt),flush=True)
            return receipt
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:proc.wait(55)
                except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
            server.set_version(version+1,b"")
            try:server.sock.shutdown(socket.SHUT_RDWR)
            except OSError:pass
            server.sock.close()
    try:
        cpu=trial("cpu",10);cuda=trial("cuda",10)
        best=max((cpu,cuda),key=lambda v:v["generated_decisions_per_second"])
        pilots=[best]
        # Bracket the original concurrency on the same faster device.
        for envs in (6,16):
            pilots.append(trial(best["device"],envs))
        chosen=max(pilots,key=lambda v:v["generated_decisions_per_second"])
        # Extend a rising curve while the measured host still has CPU and RAM for more simulations.
        stopped="The bracket contains the highest measured throughput."
        for envs,previous in ((24,16),(32,24)):
            if chosen["envs_per_actor"]!=previous:break
            incremental_ram=2*(envs-previous)*chosen["max_engine_private_bytes"]
            if chosen["cpu_mean"]>=95 or chosen["min_available_ram_bytes"]<=incremental_ram+1_000_000_000:
                stopped="The highest measured concurrency reached the CPU target or used the RAM needed by the next group."
                break
            expanded=trial(chosen["device"],envs);pilots.append(expanded)
            chosen=max(pilots,key=lambda v:v["generated_decisions_per_second"])
        write(a.output/"calibration.json",dict(hardware=shape,cpu_2x10=cpu,cuda_2x10=cuda,pilots=pilots,chosen=chosen,bracket=stopped))
    finally:
        priv.unlink(missing_ok=True)


if __name__=="__main__":
    main()
