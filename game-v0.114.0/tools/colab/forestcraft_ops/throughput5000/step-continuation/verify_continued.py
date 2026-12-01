"""Check the reloaded canonical optimizer, first full native exam, and independent cold restoration."""
import subprocess
import sys
import time
from continuation_release import w,l,c,run,read,record

sys.path.insert(0,str(l))
import verify_primary


def main():
    while not (w/"admission.json").is_file():
        if read(run/"archetypes_state.json")["mastered"]:return
        time.sleep(10)
    start=read(w/"started.json");final=read(w/"natural-limit.json");spec=read(w/"release.json");admit=read(w/"admission.json")
    assert start["sha"]==final["sha"] and start["version"]==final["version"] and start["steps"]==final["steps"]>=spec["prior_cap"]
    assert start["release"]==spec["release"] and start["native"]==admit["native_sha"] and start["pid"]==admit["pid"]
    assert len(admit["ranks"])==14 and admit["loaded"]["version"]==final["version"] and admit["loaded"]["optimizer_state_equal"]
    generation=run.parent/".forestcraft_recovery/current/recovery.json"
    forced=False
    while not ((w/"g4-cold-restore.json").is_file() and (w/"g4-first-eval.json").is_file()):
        if not (w/"g4-first-eval.json").is_file():verify_primary.check_eval(start,record)
        if not (w/"g4-cold-restore.json").is_file():
            current=read(generation)
            if current["runtime_release"]==start["release"] and current["version"]>=start["version"]+5:
                verify_primary.freeze_kit(start,w,spec["total_files"],record)
            elif not forced and read(run/"status.json")["version"]>=start["version"]+6:
                sys.path.insert(0,str(verify_primary.m.root/"tools/colab"))
                from sync_forestcraft import sync_once
                sync_once(verify_primary.m.leader,run,force=True,control_socket=c/(verify_primary.m.leader+".sock"))
                subprocess.run([sys.executable,str(c/"freeze-recovery.py")],check=True,timeout=145)
                forced=True
        time.sleep(15)


if __name__=="__main__":main()
