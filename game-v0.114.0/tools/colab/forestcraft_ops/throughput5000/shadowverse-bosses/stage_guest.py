"""Place the candidate beside the registered runtime and exercise its real game library on this host."""
def stage(plan):
    import shutil
    home = Path("/content/sv_rl")
    boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    assert boot == plan["boot"]
    role = plan["role"]
    with tarfile.open(fileobj=sys.stdin.buffer, mode="r|gz") as arc:
        data = {item.name:arc.extractfile(item).read() for item in arc if item.isfile()}
    assert {n:hashlib.sha256(v).hexdigest() for n,v in data.items()} == plan["payload"]
    entry = "game-v0.114.0/engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"
    pid = None
    if role in ("g4","tpu"):
        assert Path("/proc/self/cgroup").read_text().strip()=="0::/"
        assert (home/".forestcraft-campaign-id").read_text().strip()==plan["campaign"]
        if role=="g4":
            old = home/plan["source_stage"]
            pid = int((home/"forestcraft-job.pid").read_text())
            assert pid==plan["pid"] and read(old/"manifest.json")["bundle"]==plan["parent"]
            assert os.fsencode(old/"release/game-v0.114.0/python/train_defect.py") in (Path("/proc")/str(pid)/"cmdline").read_bytes().split(bytes(1))
            lab=home/plan["runtime_stage"];src=old/"release";dest=lab/"release"
        else:
            lab=home/"tpu-v6e1";src=lab/("standby-"+plan["parent"][:12]);dest=lab/plan["runtime_stage"]
            assert read(lab/"adaptive-release.json")["bundle"]==plan["parent"]
        assert digest(src/entry)==plan["previous"]
        index=json.loads(data["file-hashes.json"])
        assert len(index)==plan["count"] and json.loads(data["manifest.json"])["bundle"]==plan["bundle"]
        stage_tree(src,dest,index,plan["changes"],data)
        work=lab/("boss-course-test-"+plan["bundle"][:12])
        project=dest/"game-v0.114.0";dotnet=dest/"dotnet/dotnet";game=project/"game/v0.114.0";native=dest/entry
        if role=="g4":
            for name in ("file-hashes.json","manifest.json"):install_file(lab/name,data[name])
            install_file(lab/"ppo-audit.py",(old/"ppo-audit.py").read_bytes())
            assert digest(dest/plan["config_member"])==plan["config_hash"]
            python="/usr/bin/python3"
        else:
            python=str(lab/"xla-env312/bin/python")
    else:
        unit="forestcraft-"+role+"-collector.service";inc=plan["incumbent"]
        pid=int(subprocess.check_output(["systemctl","show",unit,"-p","MainPID","--value"]))
        proc=Path("/proc")/str(pid);args=[os.fsdecode(x) for x in (proc/"cmdline").read_bytes().split(bytes(1)) if x]
        env=dict(s.split("=",1) for s in os.fsdecode((proc/"environ").read_bytes()).split(chr(0)) if "=" in s)
        original=Path(inc["project"]);old_entry=original/"tools/remote/remote_actors.py"
        assert str(old_entry) in args and digest(old_entry)==inc["entry_sha"] and pid==inc["pid"]
        assert inc["config"]==digest(Path(args[args.index("--config")+1]))
        assert int(args[args.index("--envs")+1])*int(args[args.index("--actors")+1])==inc["worlds"]
        prev=Path(env["STS2_DLL"]);assert digest(prev)==plan["previous"] and str(prev.parent)==inc["native_dir"]
        work=home/"throughput5000"/("forestcraft-bosses-"+plan["native"][:12])
        work.mkdir(mode=0o700,parents=True,exist_ok=True)
        native=work/"engine/Sts2Headless.dll"
        index={str(p.relative_to(prev.parent)):[digest(p),p.stat().st_mode&0o777] for p in prev.parent.rglob("*") if p.is_file()}
        changes={n:plan["payload"][n] for n in ("Sts2Headless.dll","Sts2Headless.pdb")}
        for n,h in changes.items():index[n][0]=h
        stage_tree(prev.parent,native.parent,index,changes,data)
        project=work/"game-v0.114.0"
        if not project.exists():
            with tempfile.TemporaryDirectory(dir=work) as tmp:
                tree=Path(tmp)/"game-v0.114.0"
                shutil.copytree(original,tree,copy_function=os.link,symlinks=True,
                                ignore=shutil.ignore_patterns("__pycache__","runs",".pytest_cache",".git"))
                for rel,h in plan["changes"].items():
                    assert digest(original/rel)==h["before"] and hashlib.sha256(data[rel]).hexdigest()==h["after"]
                    (tree/rel).unlink()
                    (tree/rel).write_bytes(data[rel])
                tree.rename(project)
        for rel,h in plan["changes"].items():
            assert digest(original/rel)==h["before"] and digest(project/rel)==h["after"]
        dotnet=Path(env["STS2_DOTNET"]);game=Path(env["STS2_GAME_DIR"]);python=args[0]
    assert digest(native)==plan["native"]
    work.mkdir(mode=0o700,exist_ok=True)
    probe=work/"boss-panel-probe.py";install_file(probe,data["runtime_probe.py"])
    environment=dict(os.environ,STS2_DOTNET=str(dotnet),STS2_DLL=str(native),STS2_GAME_DIR=str(game),
                     STS2_VOCAB=str(project/"engine/catalog/vocab.txt"),STS2_NO_DOWNSIDE_RELICS=str(project/"engine/catalog/no_downside_relics.txt"),
                     STS2_USER_DIR=str(work/"probe-user"),OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",
                     DOTNET_TieredPGO="1",DOTNET_EnableWriteXorExecute="0",PYTHONDONTWRITEBYTECODE="1")
    test=subprocess.run(["nice","-n","12",python,"-I",str(probe),str(project)],env=environment,cwd=project,
                        capture_output=True,text=True,timeout=220)
    if test.returncode:
        raise RuntimeError("Boss probe failed: "+test.stderr[-600:])
    check=json.loads(test.stdout)
    assert check==plan["expected"],(check,plan["expected"])
    print(json.dumps(dict(role=role,boot=boot,source_pid=pid,project=str(project),directory=str(native.parent),
                          native=plan["native"],bundle=plan.get("bundle"),probe=dict(check,ritsu=digest(game/"mods/STS2-RitsuLib/compat/0.114.0/STS2-RitsuLib.Runtime.dll")),at=time.time())))

stage(plan)
