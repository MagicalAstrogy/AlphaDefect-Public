"""Update the verified source manifest from the admitted boss-course runtime and its direct descendants."""
import collections,hashlib,json,os,re,sys,time
from pathlib import Path
from package_course import here,t,root,run,package,read,sha,prior,student,record
from integrate_course import atom

ops=root/"tools/colab/forestcraft_ops"

def sync(panel=None,action=None,reward=None):
    sys.path.insert(0,str(t/"finite-continuation"))
    from package_limit import incumbent
    active,release=incumbent()
    evidence=reward or action or panel or here
    initial=read(here/"g4-release.json")
    first=read(evidence/"g4-release.json");tpu=read(evidence/"tpu-release.json")
    gpu_admit=read(evidence/"g4-admission.json");tpu_admit=read(evidence/"tpu-admission.json")
    assert first["native"]==gpu_admit["native_sha"]==tpu_admit["native_mappings"]["native"]==release["native"]
    assert len(gpu_admit["ranks"])==14 and tpu_admit["native_mappings"]["both_mapped"]==tpu_admit["shape"]["envs"]
    all_releases={q["bundle"]:q for path in (run/"performance_5000").glob("*/g4-release.json") if (q:=read(path)).get("bundle")}
    ancestor=release;seen=set()
    while ancestor["bundle"]!=first["bundle"]:
        assert ancestor["bundle"] not in seen
        seen.add(ancestor["bundle"]);ancestor=all_releases[ancestor["parent"]]
    base=read(here/"source-before.json");core=base["project_sources_sha256"]
    assert base["runtime_release_sha256"]==initial["parent"]
    integrated=read(here/"public-integrated.json")
    core.update(integrated["project"])
    if panel:
        previous=None
        for update in (panel,action,reward):
            if not update:continue
            repair=read(update/"public-integrated.json");stage=read(update/"g4-release.json")
            assert repair["native"]==stage["native"] and read(update/"parents/g4-release.json")["bundle"]==stage["parent"]
            if previous:assert stage["parent"]==previous["bundle"]
            core.update(repair["project"])
            previous=stage
        assert previous["bundle"]==first["bundle"]
    warm=t/"boss-optimizer-resume"
    warm_proof=read(warm/"validated.json") if (warm/"validated.json").is_file() else {}
    active_hash=read(Path(release["directory"])/"file-hashes.json")["game-v0.114.0/python/sts2rl/train.py"][0]
    if warm_proof and active_hash==warm_proof["revised_train"]:
        name="python/sts2rl/train.py"
        assert sha(root/name) in (warm_proof["parent_train"],active_hash) and sha(warm/"candidate"/name)==active_hash
        atom(warm/"candidate"/name,root/name)
        core[name]=active_hash
        regression="python/tests/test_boss_warmup_restore.py"
        core[regression]=sha(root/regression)
    doc="tools/colab/shadowverse_boss_curriculum.md";core[doc]=sha(root/doc)
    assert all(sha(root/path)==digest for path,digest in core.items())
    equivalent={};missing={};indexes={}
    tracked=base["operational_files_sha256"];counts=base["operational_files_by_kind"]
    def put(relative,src,kind="source"):
        dst=ops/relative
        if relative not in tracked:counts[kind]=counts.get(kind,0)+1
        atom(src,dst);tracked[relative]=sha(dst)
    local=t.parent
    programs=["finish-campaign.py","freeze-recovery.py","monitor.py","tunnels.py","direct_routing.py",
       "gce-credit/tunnel.py","aws-credit/tunnel.py","throughput5000/g4-consolidation/primary-links.py",
       "throughput5000/weight-distribution/management/serve.py","throughput5000/g4-replacement/attach.py",
       "throughput5000/tpu-zone-replacement/primary_commit.py","throughput5000/tpu-zone-replacement/primary_stage.py",
       "throughput5000/tpu-zone-replacement/pair_direct.py","throughput5000/arrow-release/package_arrow.py",
       "throughput5000/finite-continuation/next_interval.py","throughput5000/finite-continuation/package_limit.py",
       "throughput5000/lycoris-rewards/primary.py","throughput5000/glade-lesson/lesson_field.py",
       "throughput5000/checkpoint-io/field.py","throughput5000/glade-lesson/tpu_roll.py",
       "throughput5000/tpu-direct-serving/serving.py","throughput5000/tpu-direct-serving/test_intake.py",
       "throughput5000/tpu-direct-serving/upgrade_manager.py",
       "throughput5000/tpu-v6e1/sync-accepted-source.py","throughput5000/tpu-v6e1/update-accepted-modules.py"]
    for name in ("plane.py","cloud_link.py","origin.py","aws_ingress.py","audit_wait_window.py"):
        programs.append("throughput5000/cloud-data/"+name)
    for name in ("package_course.py","suite.py","integrate_course.py","reference.py","runtime_probe.py","stage_course.py",
                 "stage_guest.py","cpu_course.py","cpu_guest.py","roll_course.py","sync_course.py","exercise.py","stress.py","policy_readout.py",
                 "transition_smoke.py","resume_smoke.py","verify_smoke.py","repeat_transition.py","full_run_probe.py","visible_signals.py",
                 "ordinary_trajectories.py","hold_next_exam.py","repair_observer.py","ppo-audit.py","confirm_cluster.py"):
        programs.append("throughput5000/shadowverse-bosses/"+name)
    for path in programs:put(path,local/path)
    zone=t/"tpu-zone-replacement"
    placement_note=None
    if (zone/"source-transfer.json").is_file() and (zone/"observer-handoff-check.json").is_file():
        for name in ("tpu-zone-replacement/primary_move.py","tpu-zone-replacement/finish_source_exam.py",
                     "tpu-zone-replacement/matched_runtime_windows.py","tpu-zone-replacement/preserve_incidents.py",
                     "g4-replacement/bootstrap.py"):
            put("throughput5000/"+name,t/name)
        for name in ("observer-handoff-check.json","same-runtime-before-migration.json","same-runtime-after-migration.json"):
            if (zone/name).is_file():
                put("throughput5000/tpu-zone-replacement/"+name,zone/name,"verification")
        for relative in ("act-three-entry/study.py","act-three-entry/ppo.py","act-three-entry/placement.py","current-student/study.py",
                         "run-prefix-timing/opportunities.py","run-prefix-timing/field_intake.py"):
            if (t/relative).is_file():
                put("throughput5000/"+relative,t/relative,"local diagnostic source")
        after_file=zone/"same-runtime-after-migration.json"
        if after_file.is_file():
            before=read(zone/"same-runtime-before-migration.json");after=read(after_file);locations=read(zone/"matching-zones.json")
            assert before["donor_boot"]==after["donor_boot"]==locations["tpu_boot"]
            assert before["native"]==after["native"] and after["source_boot"]==locations["g4_boot"]
            assert locations["matching_location_codes"] and len(after["windows"])==3
            base["matched_colab_placement"]=dict(checkpoint_version=read(zone/"g4-promoted.json")["version"],
                g4_boot=after["source_boot"],tpu_boot=after["donor_boot"],zone=locations["effective_zone"],
                before_sha256=sha(zone/"same-runtime-before-migration.json"),after_sha256=sha(after_file))
            rates="、".join(f'{w["valid_sps"]:,.0f}' for w in after["windows"])
            link="../../../python/runs/forestcraft_colab/performance_5000/tpu-zone-replacement/"
            placement_note=(f'在 v{base["matched_colab_placement"]["checkpoint_version"]} 把 G4 迁到与 TPU 相同的 '
                f'`{locations["effective_zone"]}`，两台后端的位置码均为 `{locations["g4"]["backend_zone_code"]}`。'
                f'沿用同一引擎和 TPU 采样进程，迁移前 10 分钟的有效采样速度为 {before["windows"][0]["valid_sps"]:,.0f} 步/秒，'
                f'迁移后三个连续 10 分钟窗口分别为 {rates} 步/秒。'
                f'TPU 确认安装新权重的中位间隔从 {before["acknowledgements"]["median_install_interval_s"]:.2f} 秒降到 '
                f'{after["acknowledgements"]["median_install_interval_s"]:.2f} 秒。'
                f'[迁移前记录]({link}same-runtime-before-migration.json) · [迁移后记录]({link}same-runtime-after-migration.json)')
    recycle=t/"tpu-recycle"
    if (recycle/"local-comparison.json").is_file():
        for name in ("observe.py","native_cost.py","roll_memory.py","prior_tpu_host.py","candidate_tpu_host.py","whole_operation.py"):
            put("throughput5000/tpu-recycle/"+name,recycle/name)
        for name in ("launcher.json","local-comparison.json"):
            put("throughput5000/tpu-recycle/"+name,recycle/name,"verification")
        for name in ("tpu-capacity/measure.py","tpu-v6e1/tpu_host.py"):
            put("throughput5000/"+name,t/name)
    if panel:
        prefix="throughput5000/"+panel.name+"/"
        for name in ("package_panel.py","stage_panel.py","panel_public.py","roll_panel.py","sync_panel.py",
                     "runtime_probe.py","test_forestcraft_boss_panel_states.py","mysterian.py","stun.py","full_run_pools.py"):
            put(prefix+name,panel/name)
        if (panel/"remote-transition/verified.json").is_file():
            put(prefix+"remote_transition.py",panel/"remote_transition.py")
            put(prefix+"remote-transition/verified.json",panel/"remote-transition/verified.json","verification")
    if action:
        for n in ("compare_actions.py","policy_continuation.py","runtime_probe.py","test_forestcraft_alberta_action.py",
                  "package_action.py","roll_action.py","sync_action.py"):
            put("throughput5000/"+action.name+"/"+n,action/n)
        if (action/"heldout-incidents.json").is_file():
            put("throughput5000/"+action.name+"/verify_new_incidents.py",action/"verify_new_incidents.py")
            put("throughput5000/"+action.name+"/heldout-incidents.json",action/"heldout-incidents.json","verification")
            put("throughput5000/native-incidents-late/replay.py",t/"native-incidents-late/replay.py")
        if (action/"reference-extension.patch").is_file():
            for n in ("reference-extension.patch","verify_clones.py","release.patch","use_scheduled_slot.py"):
                put("throughput5000/"+action.name+"/"+n,action/n)
            if (action/"backup-slot-grant.json").is_file():
                put("throughput5000/"+action.name+"/backup-slot-grant.json",action/"backup-slot-grant.json","verification")
        diag=t/"native-incidents-late/active-combat-fault"
        put("throughput5000/native-incidents-late/active-combat-fault/trace.py",diag/"trace.py")
        put("throughput5000/native-incidents-late/active-combat-fault/interactive-reference.patch",diag/"interactive-reference.patch")
        organic=action/"organic-finished-card.json"
        if organic.is_file():
            put("throughput5000/"+action.name+"/organic-finished-card.json",organic,"verification")
    if reward:
        for name in ("prepare_reference.py","prepare_candidate.py","inspect_case.py","stock_path.py","exhaust_chain.py",
                     "continuation.py","release.patch","package_fragrantwood.py","runtime_probe.py",
                     "test_forestcraft_fragrantwood_reward.py","roll_reward.py","sync_reward.py","after_transfer.py"):
            put("throughput5000/"+reward.name+"/"+name,reward/name)
        for name in ("stock-executor.json","verified-continuation.json","handoff-backup.json"):
            put("throughput5000/"+reward.name+"/"+name,reward/name,"verification")
        for name in ("lycoris-rewards/verify_primary.py","macro-cuts/roll_cut.py","checkpoint-io/boundary_recovery.py"):
            put("throughput5000/"+name,t/name)
        put("throughput5000/checkpoint-io/boundary-rehearsal.json",t/"checkpoint-io/boundary-rehearsal.json","verification")
    if warm_proof:
        for name in ("warmup_probe.py","test_release.py","candidate/python/sts2rl/train.py"):
            put("throughput5000/boss-optimizer-resume/"+name,warm/name)
        put("throughput5000/boss-optimizer-resume/validated.json",warm/"validated.json","verification")
    for name in ("traffic-policy.json","boss-curriculum.json"):put(name,local/name,"configuration")
    for role,spec in (("learner",release),("tpu",tpu)):
        tree=package.tree("g4" if role=="learner" else "tpu",spec);directory=Path(spec["directory"])
        index=read(directory/"file-hashes.json");indexes[role]=index
        pins=read(Path(first["directory"])/"source-hashes.json")
        overrides={};absent=[]
        for path,h in core.items():
            if path.startswith("engine/Sts2Headless/") and path.removeprefix("engine/Sts2Headless/") in pins:
                assert pins[path.removeprefix("engine/Sts2Headless/")]==h
                continue
            member="game-v0.114.0/"+path
            if member not in index:
                absent.append(path)
            elif index[member][0]!=h:
                source=tree/member
                assert sha(source)==index[member][0];overrides[path]=sha(source)
                put("deployed/"+spec["runtime_stage"]+"/source/"+path,source,"deployed source")
        equivalent[role]=overrides;missing[role]=sorted(absent)
        for name in ("file-hashes.json","manifest.json" if role=="learner" else "release.json"):
            put(spec["runtime_stage"]+"/"+name,directory/name,"release index")
        assert sha(tree/spec["config_member"])==spec["config_sha"]
        put("deployed/"+spec["runtime_stage"]+"/"+spec["config_member"],tree/spec["config_member"],"configuration")
        if role=="learner":put("deployed/memory-update/train-config.json",tree/spec["config_member"],"deployed profile")
    profile=read(t/"tpu-v6e1/active-collector.json")
    assert profile["release_field"]==tpu["bundle"] and profile["native"]==tpu["native"]
    owner=read(local/"campaign-ownership.json");tp=owner["tpu_session"]
    base.update(runtime_release_sha256=release["bundle"],training_config_sha256=release["config_sha"],project_source_count=len(core),
                verified_local_native_sha256=first["native"],learner_source_overrides=equivalent["learner"],project_sources_absent_in_learner=missing["learner"])
    base["tpu_collector"].update(runtime_release_sha256=tpu["bundle"],native_sha256=tpu["native"],project_source_overrides=equivalent["tpu"],
        project_sources_absent=missing["tpu"],concurrent_games=profile["envs"],session=tp,boot=owner["colab"][tp]["boot"],pid=tpu_admit["ppid"],
        physical_first_commit=tpu_admit["first_ppo"]["version"],runtime_first_commit=tpu_admit["first_ppo"]["version"])
    if "engine_recycle_mib" in tpu_admit["shape"] and profile.get("engine_recycle_mib")==tpu_admit["shape"]["engine_recycle_mib"]:
        base["tpu_collector"]["engine_recycle_mib"]=profile["engine_recycle_mib"]
    result_path=recycle/"field/completed.json"
    experiment=read(result_path) if result_path.is_file() else {}
    if "limit" in experiment and profile.get("engine_recycle_mib")==experiment["limit"] and profile["first_ppo"]==experiment["first_ppo"]:
        active=read(recycle/"field/active.json")
        assert active["release"]==tpu["bundle"] and active["pid"]==experiment["pid"] and active["boot"]==owner["colab"][tp]["boot"]
        assert active["mappings"]["native"]==tpu["native"] and active["mappings"]["both_mapped"]==profile["envs"]
        base["tpu_collector"].update(pid=active["pid"],physical_first_commit=active["first"],engine_recycle_mib=experiment["limit"])
    for role in ("gce","aws"):
        proc=read(evidence/(role+"-process.json"));pre=read(evidence/(role+"-preflight.json"));a=read(evidence/(role+"-admission.json"))
        meta=base[role+"_collector"]
        assert a["pid"]==proc["pid"] and a["maps"]==proc["worlds"] and a["native"]==pre["native"]==first["native"]
        meta.update(native_sha256=pre["native"],native_overlay_directory=pre["directory"],sampler_directory=proc["sampler_directory"],
                    config_sha256=proc["config"],concurrent_games=proc["worlds"],ritsu_sha256=a["ritsu"])
        for path,v in read(here/(role+"-code.json"))["changes"].items():
            src=here/"roles"/role/path;assert sha(src)==v["after"]
            meta["sampler_sources"][path]=v["after"]
            put("deployed/shadowverse-bosses/"+role+"/"+path,src,"deployed source")
    base["workstation_sync_sources_sha256"]={p:sha(root/p) for p in base["workstation_sync_sources_sha256"]}
    published=root/"tools/colab/forestcraft_config.json"
    profile_file=package.tree("g4",release)/release["config_member"]
    preset,live=read(published),read(profile_file)
    updated=dict(preset,total_steps=live["total_steps"],learner_cuda_allocator_mib=live["learner_cuda_allocator_mib"])
    if updated==live:
        if sha(published)!=sha(profile_file) and not (here/"before/public-profile-after-boss.json").is_file():
            atom(published,here/"before/public-profile-after-boss.json")
        atom(profile_file,published)
    base["project_training_config_sha256"]=sha(published)
    base["shadowverse_boss_curriculum"]={"native":first["native"],"g4_release":first["bundle"],"tpu_release":tpu["bundle"],
        "documentation":doc,"reference_sha256":read(here/"reference.json")["visible_sha"],"stage_one":"standard_mastered.pt","stage_two":"mastered.pt"}
    if (here/"initial-observer-issue.json").is_file():
        revision=read(here/"observer-revision.json")
        assert sha(here/"ppo-audit.py")==revision["candidate"]
        base["shadowverse_boss_curriculum"].update(initial_observer_sha256=revision["parent"],accepted_observer_sha256=revision["candidate"],
            accepted_learner_pid=gpu_admit["pid"],accepted_learner_release=gpu_admit.get("admitted_release",first["bundle"]))
    if warm_proof and active_hash==warm_proof["revised_train"]:
        base["shadowverse_boss_curriculum"]["resumed_learner_source_sha256"]=active_hash
    if panel:
        base["shadowverse_boss_curriculum"].update(initial_g4_release=initial["bundle"],
            panel_reference_sha256=read(panel/"reference.json")["visible_sha"])
    if action:
        base["alberta_action"]={"native":read(action/"g4-release.json")["native"],"reference_sha256":read(action/"reference.json")["visible_sha"],
            "interactive_comparison":f"performance_5000/{action.name}/comparison.json","comparison_sha256":sha(action/"comparison.json")}
    if reward:
        base["fragrantwood_reward"]={"native":first["native"],"probe_sha256":read(reward/"reference.json")["visible_sha"],
            "comparison":f"performance_5000/{reward.name}/verified-continuation.json","comparison_sha256":sha(reward/"verified-continuation.json")}
    assert all(sha(ops/path)==digest for path,digest in tracked.items())
    path=ops/"source_manifest.json";tmp=path.with_suffix(".next");tmp.write_text(json.dumps(base,indent=2,ensure_ascii=False)+"\n");os.replace(tmp,path)
    readme=ops/"README.md";txt=readme.read_text()
    note="妖精先在通常首领模式下达标，再从同一份参评权重开启影之诗首领。两个阶段都按全部 210 种四体系组合评测。[首领课程与观测](../shadowverse_boss_curriculum.md)"
    if note not in txt:
        pos=txt.index("\n\n",txt.index("G4 与 TPU 通过 Colab SSH 直连传输权重和采样轨迹。"))
        readme.write_text(txt[:pos]+"\n\n"+note+txt[pos:])
    txt=readme.read_text()
    start=txt.find("GCE 的 3 个 CPU 采集进程")
    if start>=0:
        end=txt.index("\n\n",start)
        topology=("TPU 以 rank 900 运行 240 个环境。GCE 在 `europe-west4-a` 运行三个采集进程，"
            "rank 500、501、502 各负责 10 个环境。AWS 在新加坡运行 rank 600 和 601，各负责 10 个环境。"
            "[云端连接与实际 PPO 贡献](../../../python/runs/forestcraft_colab/performance_5000/shadowverse-bosses/cluster-direct.json)")
        readme.write_text(txt[:start]+topology+txt[end:])
    if placement_note:
        txt=readme.read_text()
        if placement_note not in txt:
            pos=txt.index("\n\n",txt.index("G4 与 TPU 通过 Colab SSH 直连传输权重和采样轨迹。"))
            readme.write_text(txt[:pos]+"\n\n"+placement_note+txt[pos:])
    result=dict(project=len(core),operational=len(tracked),bundle=release["bundle"],native=first["native"],
       current_pid=active["pid"],source_manifest=sha(path),at=time.time())
    if panel:
        for folder in (evidence,run/"performance_5000"/evidence.name):package.save(folder/"source-verification.json",result)
    else:record("source-verification",result)
    print("Verified",len(core),"project sources and",len(tracked),"operational files, boss course",release["bundle"])
if __name__=="__main__":sync()
