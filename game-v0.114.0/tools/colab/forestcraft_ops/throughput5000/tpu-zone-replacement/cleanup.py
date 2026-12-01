"""Reconcile only Forestcraft's temporary zone candidates when the verified mastery cleanup runs."""
import fcntl
from locate import here,run,read,list_now,ident,provider,candidate,gpu_candidate
from guest import c

def main():
    assert read(run/"archetypes_state.json")["mastered"] and (run/"mastered.pt").is_file()
    with (here/"locate.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        owner=read(c/"campaign-ownership.json")
        for node,kind,files in ((candidate,"V6E1",("matched.json","anchor-tpu.json")),
                                (gpu_candidate,"G4",("matched-g4.json",))):
            if node in owner["colab"] or node not in list_now():continue
            found=next((read(here/f) for f in files if (here/f).is_file()),None)
            if not found:raise RuntimeError("A candidate still requires ownership reconciliation at shutdown")
            actual=ident(node)
            assert actual==found["assigned"] and actual["kind"]==kind and node not in found["active_before"]
            provider.official(["stop","-s",node],timeout=95)
            assert node not in list_now()
if __name__=="__main__":main()
