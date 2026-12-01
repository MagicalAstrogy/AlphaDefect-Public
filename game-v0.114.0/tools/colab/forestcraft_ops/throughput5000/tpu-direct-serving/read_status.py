def _read_forestcraft_training_status():
    import json,time
    from pathlib import Path
    root=Path("/content/sv_rl")
    runtime=root/"tpu-v6e1"
    boot=Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    expected=json.loads((runtime/"host.json").read_text())
    assert boot==expected["boot"]
    started=json.loads((runtime/"collector-start.json").read_text())
    status_path=root/"runs/collector/collector.json"
    status=json.loads(status_path.read_text()) if status_path.exists() else {}
    if (status.get("started") or 0)<started["time"]:
        status={}
    resources={}
    resource_path=root/"runs/collector/resource.jsonl"
    if resource_path.is_file():
        with resource_path.open("rb") as stream:
            stream.seek(max(0,stream.seek(0,2)-8192))
            for line in reversed(stream.read().splitlines()):
                try:sample=json.loads(line)
                except (ValueError,UnicodeError):continue
                observed=sample.get("time",0)
                if started["time"]<=observed and 0<=time.time()-observed<=120:
                    resources=sample
                break
    row=None
    with (runtime/"field-telemetry.jsonl").open("rb") as stream:
        size=stream.seek(0,2);stream.seek(max(0,size-30000))
        for line in reversed(stream.read().splitlines()):
            try:sample=json.loads(line)
            except (ValueError,UnicodeError):continue
            if sample.get("pid")==started["pid"] and sample["boot"]==boot:row=sample;break
    parent=Path("/proc")/str(started["pid"])
    argv=parent.joinpath("cmdline").read_bytes().split(bytes(1))
    entry=next(arg.decode() for arg in argv if arg.endswith(b"/tools/remote/remote_actors.py"))
    shape={}
    for flag in (b"--actors", b"--envs", b"--rank0", b"--actor-threads", b"--device"):
        if flag in argv:
            shape[flag[2:].decode()]=argv[argv.index(flag)+1].decode()
    shape["weight_deltas"]=b"--weight-deltas" in argv
    cap=next((s.partition(b"=")[2] for s in parent.joinpath("environ").read_bytes().split(bytes(1))
              if s.startswith(b"STS2_ACTOR_ENGINE_RECYCLE_MIB=")),b"0")
    remote=dict(actor_compression=int(argv[argv.index(b"--trajectory-compression-level")+1]),recycle_mib=int(cap))
    relay=runtime/"trajectory-relay-47321.jsonl"
    if relay.is_file():
        with relay.open("rb") as stream:
            stream.seek(max(0,relay.stat().st_size-8192))
            for line in reversed(stream.read().splitlines()):
                try:row_relay=json.loads(line)
                except ValueError:continue
                if time.time()-row_relay.get("time",0)<60:
                    remote["repack"]={k:row_relay[k] for k in ("pid","time","started","frames","input_bytes","output_bytes","encode_wall","verified","clients")}
                break
    packet=dict(boot=boot,role=(runtime/"session-name").read_text().strip() if (runtime/"session-name").exists() else "sv-elf-tpu-v6e1",pid=started["pid"],bundle=started["release"],rank=started["rank"],worlds=started["envs"],runtime=remote,
                entrypoint=entry,actual_shape=shape,registered_at=started["time"],measured=row,resources=resources,
                status={k:status.get(k) for k in ("version","sent","sent_mb","connected","device","weights_t","weight_transfer_s","weight_wire_bytes","weight_file_bytes","weight_codec","weight_route","weight_port","archetype_epoch","archetype_phase","alive","restarts","time","started")},at=time.time())
    print("FORESTCRAFT_DEVICE "+json.dumps(packet,separators=(",",":")))
_read_forestcraft_training_status()
del _read_forestcraft_training_status
