"""At the configured sample limit, resume the very same funded G4 model if it still has archetypes to learn."""
import datetime,fcntl,subprocess,sys
from stage_continuation import call,read,save,sha,record,w,c,t,l,m,g4,run,Path,time,os,shutil
import primary

def resolved_checkpoint(current,spec,invoke=call):
    return invoke("""
import fcntl,psutil
r=b/'runs/forestcraft';course=read(r/'archetypes_state.json');st=read(r/'status.json')
if course['mastered']:
 print(json.dumps(dict(state='mastered')));sys.exit()
pidfile=int((b/'forestcraft-job.pid').read_text());new=control/'started.json'
if new.exists():
 print(json.dumps(dict(state='started',record=read(new))));sys.exit()
assert pidfile==oldpid and st['pid']==oldpid
p=Path('/proc')/str(oldpid)/'cmdline'
if p.is_file() and any(s.endswith(b'/train_defect.py') for s in p.read_bytes().split(bytes(1))):
 print(json.dumps(dict(state='running',version=st['version'],steps=st['total_steps'])));sys.exit()
if st['total_steps']<cap:
 print(json.dumps(dict(state='stopped-before-limit',version=st['version'],steps=st['total_steps'])));sys.exit()
hold=(b/'forestcraft-job.lock').open('a')
try:fcntl.flock(hold,fcntl.LOCK_EX|fcntl.LOCK_NB)
except BlockingIOError:print(json.dumps(dict(state='finishing')));sys.exit()
assert not (r/'eval_error.txt').is_file()
sys.path.insert(0,str(src/'release/game-v0.114.0/python'))
import torch,threading
from sts2rl.config import TrainConfig
from sts2rl.evaluator import _eval_journal,_finish_round
cfg=TrainConfig.from_args(['--config',str(b/'memory-update/train-config.json')])
assert cfg.total_steps==cap and cfg.stop_on_archetype_mastery
journal=r/'eval.jsonl';logged,tail=_eval_journal(journal);snapshot=r/'.eval_snapshot.pt';stop=threading.Event()
if tail:_finish_round(cfg,r,tail,str(snapshot),logged,stop)
pending=r/'.eval_pending.json'
if pending.is_file():
 _finish_round(cfg,r,read(pending),str(snapshot),logged,stop);pending.unlink()
course=read(r/'archetypes_state.json')
if course['mastered']:
 assert (r/'mastered.pt').is_file();print(json.dumps(dict(state='mastered')));sys.exit()
ck=r/'latest.pt';pin=control/'natural-limit.pt'
if not pin.exists():os.link(ck,pin)
assert ck.samefile(pin)
lastlog=r/'log.jsonl'
with lastlog.open('rb') as f:
 f.seek(max(0,lastlog.stat().st_size-1024*1024));row=json.loads(f.read().splitlines()[-1])
blob=torch.load(pin,map_location='cpu',weights_only=False,mmap=True)
assert blob['version']==row['version']==st['version'] and blob['total_steps']==row['total_steps']==st['total_steps']
assert blob['total_steps']>=cap and blob['obs_format']==30 and blob['config']['total_steps']==cap
assert (len(blob['state']),len(blob['opt']['state']),len(blob['muon']['buf']),len(blob['ema']))==(163,124,38,162)
proof=dict(pid=oldpid,boot=boot,source=read(src/'manifest.json')['bundle'],version=blob['version'],steps=blob['total_steps'],sha=sha(pin),
 course=course,last_exam=read(r/'archetypes_state.json').get('last_eval_version'),observed_natural_limit=cap,at=time.time())
put(control/'final-checkpoint.json',proof);print(json.dumps(dict(state='checkpoint',record=proof)))
""",timeout=100,oldpid=current["pid"],cap=spec["prior_cap"])

def backup(proof,directory=w,write_receipt=record):
    sys.path.insert(0,str(m.root/"tools/colab"));from sync_forestcraft import sync_once
    sync_once(m.leader,run,force=True,control_socket=c/(m.leader+".sock"))
    subprocess.run([sys.executable,str(c/"freeze-recovery.py")],timeout=150,check=True)
    generation=read(run.parent/".forestcraft_recovery/current/recovery.json")
    assert (generation["version"],generation["total_steps"],generation["sha256"],generation["runtime_release"])==(proof["version"],proof["steps"],proof["sha"],proof["source"])
    subprocess.run([sys.executable,str(c/"recover-primary/prepare.py")],timeout=175,check=True)
    idx=read(c/"recover-primary/index.json");assert idx["version"]==proof["version"] and idx["checkpoint_sha256"]==proof["sha"] and idx["archive_sha256"]==proof["source"]
    backup_dir=directory/"source-generation";backup_dir.mkdir(exist_ok=True);state=backup_dir/"state.tar"
    if not state.exists():os.link(c/"recover-primary/state.tar",state)
    assert sha(state)==idx["state_sha256"];save(backup_dir/"index.json",idx);write_receipt("backup",idx)
    return idx

def funds(proof,spec,write_receipt=record,measured_sps=None):
    sys.path.insert(0,str(m.g));from provision import live_rates
    q=live_rates();assert q["count"]>=1 and q["rate"]>0 and time.time()-q["time"]<180
    known=read(t/"tpu-direct-serving/live-560-result.json")
    # Recheck the existing paid assignments before taking another finite block of samples. No allocation is made here.
    speed=known["valid_sps"] if measured_sps is None else measured_sps
    assert speed>0
    estimate=(spec["next_cap"]-proof["steps"])/speed/3600*q["rate"]
    doc=dict(official=q,additional_steps=spec["next_cap"]-proof["steps"],estimated_cu=estimate,basis_sps=speed,headroom=q["balance"]-estimate,time=time.time())
    write_receipt("funding",doc)
    if q["balance"]<=estimate:raise RuntimeError("The remaining funded Colab balance needs review before this interval")
    return doc

def launch(proof,spec,idx,invoke=call):
    return invoke("""
import fcntl
r=b/'runs/forestcraft';started=control/'started.json'
if started.exists():print(started.read_text());sys.exit()
guard=(control/'launch.lock').open('a');fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
lock=(b/'forestcraft-job.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
assert Path('/proc/self/cgroup').read_text().strip()=='0::/' and int((b/'forestcraft-job.pid').read_text())==proof['pid']
assert not read(r/'archetypes_state.json')['mastered'] and not (r/'.eval_pending.json').exists()
assert read(r/'archetypes_state.json')==proof['course'] and read(r/'status.json')['total_steps']==proof['steps']
ck=r/'latest.pt';assert ck.samefile(control/'natural-limit.pt') and sha(ck)==proof['sha']
held=(r/'.learner-gpu-sampler.lock').open('a')
try:fcntl.flock(held,fcntl.LOCK_EX|fcntl.LOCK_NB)
except BlockingIOError:print(json.dumps(dict(wait_sampler=True)));sys.exit()
book=b/'recovery/profile.json';restored=b/'recovery/restored.json';cfg=b/'memory-update/train-config.json'
if not (control/'previous-profile.json').is_file():put(control/'previous-profile.json',read(book))
if not (control/'previous-generation.json').is_file():put(control/'previous-generation.json',read(restored))
old=read(control/'previous-profile.json');assert old['audit_directory']==source_stage and old['config_sha256']==prior_cfg and old['reserved_physical_cores']==2
new=json.loads(json.dumps(old).replace(str(src),str(dst)));new.update(config_sha256=config_sha,audit_directory=target_stage)
next_cfg=dst/'release'/config_member
assert sha(next_cfg)==config_sha and read(next_cfg)['total_steps']==limit and read(dst/'staged.json')['native']==native_sha
assert sha(cfg) in (prior_cfg,config_sha)
generation=read(control/'previous-generation.json');generation['generation'].update(version=proof['version'],total_steps=proof['steps'],checkpoint_sha256=proof['sha'],
 runtime_stage=target_stage,archive_sha256=release,state_sha256=state_sha,state_archive_format='verified-local-pre-switch-checkpoint')
generation.update(runtime=dict(files=files),last_eval_version=proof['last_exam'])
sw=dict(version=proof['version'],total_steps=proof['steps'],sha256=proof['sha'],release=release,config_sha256=config_sha,source_pid=proof['pid'],
 last_eval_version=proof['last_exam'],epoch=proof['course']['epoch'],phase=proof['course']['phase'],boot=boot,time=time.time())
put(dst/'course-at-handoff.json',proof['course'])
put(dst/'checkpoint-file.json',dict(version=proof['version'],total_steps=proof['steps'],sha256=proof['sha'],net=163,adam=124,muon=38,ema=162,obs_format=30))
tmp=cfg.with_suffix('.handoff');tmp.write_bytes(next_cfg.read_bytes());os.replace(tmp,cfg)
put(book,new);put(restored,generation);put(dst/'learner-switch.json',sw)
(dst/'memory-log-offset').write_text(str((r/'train.log').stat().st_size))
fcntl.flock(held,fcntl.LOCK_UN);held.close();fcntl.flock(lock,fcntl.LOCK_UN);lock.close()
with (dst/'resume.log').open('ab') as log:
 child=subprocess.Popen([sys.executable,'-I','-u',str(b/'recovery/resume.py')],cwd=b,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
res=dict(pid=child.pid,boot=boot,source_pid=proof['pid'],version=proof['version'],steps=proof['steps'],sha=proof['sha'],stage=target_stage,release=release,native=native_sha,
 recycle_mib=int(new['env']['STS2_ACTOR_ENGINE_RECYCLE_MIB']),cores=new['reserved_physical_cores'],
 worlds=read(next_cfg)['actors']*read(next_cfg)['envs_per_actor'],cap=limit,profile_sha=sha(book),at=time.time())
put(started,res);print(json.dumps(res))
""",timeout=100,proof=proof,prior_cfg=spec["previous_config"],config_sha=spec["config_sha"],config_member=spec["config_path"],limit=spec["next_cap"],
        native_sha=spec["native"],release=spec["release"],state_sha=idx["state_sha256"],files=spec["total_files"])

def main():
    lock=(w/"advance.lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    spec=read(w/"release.json");current=read(l/"g4-started.json");assert read(w/"staging.json")["release"]==spec["release"]
    while not (w/"started.json").is_file():
        course=read(run/"archetypes_state.json")
        if course["mastered"]:return
        source=read(run/"status.json")
        if source["pid"]==current["pid"] and source["total_steps"]<spec["prior_cap"]-1_000_000:
            time.sleep(50);continue
        check=resolved_checkpoint(current,spec)
        if check["state"]=="mastered":return
        if check["state"]=="started":
            record("started",check["record"]);break
        if check["state"]=="stopped-before-limit":raise RuntimeError("The learner ended before its configured limit")
        if check["state"]!="checkpoint":time.sleep(9);continue
        proof=check["record"];record("natural-limit",proof)
        idx=read(w/"backup.json") if (w/"backup.json").is_file() else backup(proof)
        assert idx["checkpoint_sha256"]==proof["sha"] and idx["version"]==proof["version"]
        funds(proof,spec)
        result=launch(proof,spec,idx)
        if result.get("wait_sampler"):time.sleep(3);continue
        record("started",result)
    start=read(w/"started.json");profile=m.remote(m.leader,g4.remote_program("sys.stdout.buffer.write((b/'recovery/profile.json').read_bytes())"))
    import hashlib
    assert hashlib.sha256(profile).hexdigest()==start["profile_sha"]
    file=c/"recover-primary"/("profile-"+Path(start["stage"]).name+".json");tmp=file.with_suffix(".new");tmp.write_bytes(profile);tmp.replace(file)
    if not (w/"admission.json").is_file():
        for _ in range(70):
            try:
                n=m.native(2**31,node=m.leader)
                if n["pid"]==start["pid"] and n["native"]:break
            except (OSError,RuntimeError,subprocess.SubprocessError):pass
            time.sleep(3)
        else:raise RuntimeError("No continued canonical learner was observed")
        record("guard",primary.monitor(start))
        primary.admit(start,dict(native=spec["native"],runtime_stage=spec["stage"]),lambda proof:record("admission",proof))
    subprocess.run(["systemctl","--user","restart","forestcraft-colab-monitor.service"],check=True,timeout=45)
if __name__=="__main__":main()
