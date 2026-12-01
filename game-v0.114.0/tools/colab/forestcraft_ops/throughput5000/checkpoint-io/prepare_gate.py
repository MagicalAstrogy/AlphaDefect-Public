"""Derive the checked single-learner handoff from the previous exact, physically exercised procedure."""
from pathlib import Path
import hashlib
here=Path(__file__).resolve().parent
old=here.parent/'lycoris-rewards/primary_guest.py'

def replace_once(text, old, new):
    assert text.count(old)==1,old
    return text.replace(old,new,1)


def prepare():
    source=old.read_text()
    source=replace_once(source,'p.environ()["STS2_ACTOR_ENGINE_RECYCLE_MIB"]=="520"','p.environ()["STS2_ACTOR_ENGINE_RECYCLE_MIB"]==str(plan["source_recycle_mib"])')
    source=replace_once(source,'old["env"]["STS2_ACTOR_ENGINE_RECYCLE_MIB"]=="520"','old["env"]["STS2_ACTOR_ENGINE_RECYCLE_MIB"]==str(plan["source_recycle_mib"])')
    source=replace_once(source,'put(w/"prior-profile.json",old);put(w/"prior-generation.json",old_state)', '''profile_path=b/"memory-update/train-config.json";next_cfg=dst/"release"/plan["config_member"]
 assert sha(profile)==plan["source_profile_sha"] and sha(profile_path)==old["config_sha256"]==plan["cfg_sha"]
 assert sha(next_cfg)==plan["next_cfg_sha"] and read(next_cfg)==dict(cfg,checkpoint_write_ahead=8)
 assert cfg["save_every"]==5 and cfg["total_steps"]==plan["cap"] and not cfg.get("checkpoint_write_ahead",0)
 assert plan["source_recycle_mib"]==plan["recycle_mib"]
 for source,backup in ((profile,"old-profile.json"),(state,"old-generation.json"),(profile_path,"old-config.json")):
  dest=w/backup
  if dest.exists():assert sha(dest)==sha(source)
  else:shutil.copyfile(source,dest)
 put(w/"prior-profile.json",old);put(w/"prior-generation.json",old_state)''')
    source=replace_once(source,'assert all(not str(src) in z for z in next_profile["argv"])','next_profile["config_sha256"]=plan["next_cfg_sha"]\n assert all(not str(src) in z for z in next_profile["argv"])')
    source=replace_once(source,'config_sha256=plan["cfg_sha"]','config_sha256=plan["next_cfg_sha"]')
    source=replace_once(source,'put(profile,next_profile);put(state,new_state)','''assert sha(next_cfg)==plan["next_cfg_sha"] and sha(profile_path)==plan["cfg_sha"]
  cfg_tmp=profile_path.with_suffix(".handoff");shutil.copyfile(next_cfg,cfg_tmp);os.replace(cfg_tmp,profile_path)
  put(profile,next_profile);put(state,new_state)''')
    source=replace_once(source,'worlds=240,profile_sha=sha(profile)','worlds=240,cap=plan["cap"],write_ahead=8,config_sha=sha(profile_path),profile_sha=sha(profile)')
    compile(source,'primary_guest.py','exec')
    (here/'primary_guest.py').write_text(source)
    return hashlib.sha256(source.encode()).hexdigest()
if __name__=='__main__':print(prepare())
