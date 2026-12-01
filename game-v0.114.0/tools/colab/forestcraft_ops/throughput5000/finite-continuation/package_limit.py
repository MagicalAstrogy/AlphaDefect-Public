"""Build a complete G4 restore image whose sole change is the next finite sample limit."""
import argparse
import fcntl
import gzip
import hashlib
import importlib
import io
import json
from pathlib import Path
import shutil
import sys
import tarfile
import tempfile
import time

here=Path(__file__).resolve().parent
t=here.parent
sys.path.insert(0,str(t/"tpu-v6e1"))
m=importlib.import_module("tpu-control")
sys.path.insert(0,str(t/"glade-lesson"))
from build_roles import member_hashes

run=m.root/"python/runs/forestcraft_colab"
public=run/"performance_5000"
native_path="game-v0.114.0/engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"


def incumbent():
    start=m.current_learner()
    specs=[m.read(path) for path in public.glob("*/g4-release.json")]
    previous=next(s for s in specs if s["bundle"]==start["release"])
    assert previous["native"]==start["native"] and previous["next_cap"]==start["cap"]
    assert previous["runtime_stage"]==start["stage"] and previous["config_sha"]==start["config_sha"]
    return start,previous


def work_dir(start,limit):
    return here/f"from-{start['release'][:12]}-to-{limit}"


def archive(src,dst,replacements):
    with dst.open("wb") as raw,gzip.GzipFile(fileobj=raw,filename="",mode="wb",mtime=0,compresslevel=3) as compressed:
        with tarfile.open(fileobj=compressed,mode="w") as out,tarfile.open(src) as source:
            found=set()
            for item in source:
                if item.isdir():
                    out.addfile(item)
                elif item.name in replacements:
                    assert item.isfile() and item.name not in found
                    found.add(item.name)
                    data=replacements[item.name]
                    item.size=len(data)
                    out.addfile(item,io.BytesIO(data))
                else:
                    assert item.isfile()
                    out.addfile(item,source.extractfile(item))
            assert found==set(replacements)


def build(start,previous,limit):
    assert limit>start["cap"]
    source=Path(previous["directory"])
    work=work_dir(start,limit);work.mkdir(exist_ok=True)
    with (work/"package.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        name=previous["source_archive"];member=previous["config_member"]
        cfgfile=source/"extracted"/member
        assert m.sha(source/name)==previous["bundle"] and m.sha(cfgfile)==start["config_sha"]
        cfg=m.read(cfgfile)
        assert cfg["total_steps"]==start["cap"] and cfg["rolling_archetypes"] and cfg["stop_on_archetype_mastery"]
        assert cfg["nostalgic_cards"] and cfg["full_card_pool"] and cfg["save_every"]==5
        assert cfg["actors"]*cfg["envs_per_actor"]==start["worlds"] and cfg["checkpoint_write_ahead"]==start["write_ahead"]
        revised=dict(cfg,total_steps=limit)
        raw=(json.dumps(revised,ensure_ascii=False,indent=2)+"\n").encode()
        cfg_hash=hashlib.sha256(raw).hexdigest()
        before=m.read(source/"file-hashes.json")
        index=dict(before);assert index[member][0]==start["config_sha"]
        replacements={member:raw}
        recovery=t/"boss-optimizer-resume"
        tested=m.read(recovery/"validated.json") if (recovery/"validated.json").is_file() else {}
        if tested.get("ordinary_parent")==start["release"]:
            key="game-v0.114.0/python/sts2rl/train.py"
            code=recovery/"candidate/python/sts2rl/train.py"
            assert start["native"]==tested["native"] and before[key][0]==tested["parent_train"]
            assert m.sha(code)==tested["revised_train"] and tested["results"]["resume"]["loaded"]["muon_equal"]
            assert tested["results"]["shorter"]["remaining"]==0 and tested["zero_duration_verified"]
            replacements[key]=code.read_bytes()
        changes={key:hashlib.sha256(data).hexdigest() for key,data in replacements.items()}
        for key,h in changes.items():index[key]=[h,index[key][1]]
        assert index[native_path][0]==start["native"] and len(index)==previous["files"]
        desc=work/"g4-release.json"
        if desc.is_file():
            s=m.read(desc);dest=Path(s["directory"])
            assert s["parent"]==start["release"] and s["config_sha"]==cfg_hash
            assert m.sha(dest/name)==s["bundle"] and m.read(dest/"file-hashes.json")==index
            return s
        with tempfile.TemporaryDirectory(dir=work) as temporary:
            folder=Path(temporary)/"package";folder.mkdir()
            archive(source/name,folder/name,replacements)
            digest=m.sha(folder/name)
            destination=t/("native-"+digest[:12])
            with tarfile.open(folder/name) as contents:
                assert member_hashes(contents)==index
            image=folder/"extracted";image.mkdir()
            with tarfile.open(folder/name) as contents:contents.extractall(image,filter="data")
            assert all(m.sha(image/k)==v[0] for k,v in index.items())
            assert m.read(image/member)==revised
            manifest=dict(bundle=digest,base=start["release"],previous_primary=start["release"],files=changes,
                          unchanged=len(index)-len(changes),total_files=len(index),runtime_version="0.6.16.1",previous_total_steps=start["cap"],total_steps=limit)
            m.save(folder/"manifest.json",manifest);m.save(folder/"file-hashes.json",index)
            shutil.copy2(source/"source-hashes.json",folder/"source-hashes.json")
            if destination.exists():
                assert m.sha(destination/name)==digest and m.read(destination/"manifest.json")==manifest
                assert m.read(destination/"file-hashes.json")==index
            else:folder.rename(destination)
        s=dict(role="g4",package=destination.name,directory=str(destination),bundle=digest,parent=start["release"],previous_primary=start["release"],
               native=start["native"],source_native=start["native"],runtime_stage="throughput5000/"+destination.name,
               files=len(index),changed=changes,source_archive=name,config_member=member,config_sha=cfg_hash,
               previous_config=start["config_sha"],prior_cap=start["cap"],next_cap=limit,at=time.time())
        m.save(desc,s)
        return s


def verify(start,s):
    folder=Path(s["directory"]);game=folder/"extracted/game-v0.114.0"
    sys.path.insert(0,str(game/"python"))
    from sts2rl.config import TrainConfig
    parsed=TrainConfig.from_args(["--config",str(folder/"extracted"/s["config_member"])])
    assert parsed.total_steps==s["next_cap"] and parsed.checkpoint_write_ahead==start["write_ahead"]
    assert parsed.archetype_rotate_winrate==.7 and parsed.archetype_mastery_streak==3 and parsed.max_policy_lag==6
    assert parsed.save_every==5 and parsed.eval_use_ema and parsed.learner_compile
    path=work_dir(start,s["next_cap"])
    receipt=dict(parent=start["release"],bundle=s["bundle"],source_cap=start["cap"],candidate_cap=s["next_cap"],
                 unchanged_members=s["files"]-len(s["changed"]),changed_members=s["changed"],native=s["native"],config_loaded=True,at=time.time())
    m.save(path/"packaged.json",receipt)
    return receipt


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("limit",type=int)
    args=parser.parse_args()
    start,previous=incumbent()
    print(json.dumps(verify(start,build(start,previous,args.limit))))
