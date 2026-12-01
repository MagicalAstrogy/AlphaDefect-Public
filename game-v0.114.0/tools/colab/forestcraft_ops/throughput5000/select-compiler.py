"""Select the validated compiler path using actual sustained committed training decisions per second."""
import json
import subprocess
import sys
from pathlib import Path

w=Path(__file__).resolve().parent
sys.path.insert(0,str(w.parent/"ritsu-06161"))
from stage import root,save
p=root/"python/runs/forestcraft_colab/performance_5000"
def read(path):return json.loads(path.read_text())
subprocess.run(["python3",str(w/"compare-compilers.py")],check=True,stdout=subprocess.DEVNULL)
results=read(p/"compiler-windows.json")
assert set(results)=={"control","candidate2","candidate3"}
valid=[]
for key,path in (("candidate2","parity-gpu.json"),("candidate3","parity-gpu-v3.json")):
    g=read(p/path);cpu=read(p/("parity-cpu.json" if key=="candidate2" else "parity-cpu-v3.json"))
    assert g["compile"] and g["device"]=="cuda" and g["checkpoint_sha"]==cpu["checkpoint_sha"]
    assert all(c["gradient_relative_l2"]==c["policy_max"]==c["value_max"]==0 for c in cpu["cases"].values())
    r=results[key]
    if (r["steady"]["elapsed_s"]>=600 and r["steady"]["gpu_peak_gib"]*2**30<19_000_000_000 and not r["skipped_updates"]
            and all(c["gradient_relative_l2"]<=.06 and c["probability_max"]<=.025 and c["value_max"]<=.06 for c in g["cases"].values())):
        valid.append(key)
if not valid:raise RuntimeError("No measured candidate cleared the accuracy/memory checks")
cho=max(valid,key=lambda k:results[k]["steady"]["steps_per_second"])
if results[cho]["steady"]["steps_per_second"]<results["control"]["steady"]["steps_per_second"]:
    raise RuntimeError("Both steady windows underperformed the unmodified learner; inspect before promotion")
st=read(p/(cho+"-runtime.json"))
entry=lambda label:f"/content/sv_rl/throughput5000/optimized-v{label[-1]}/release/game-v0.114.0/python/train_defect.py"
selection=dict(selected=cho,production_entry=entry(cho),handoff_from_entry=entry("candidate3"),
    reason="Highest measured committed training-step delta per wall second over the predefined steady window among accuracy-validated candidates.",
    runtime_release=st["manifest"]["bundle"],after_window_end=results["candidate3"]["steady"]["end_version"],
    steady_comparison_complete=True,gpu_gradient_gate=True,measurements=results,pristine_baseline=read(p/"initial-baseline.json"),
    matched_v30_reproduction=read(p/"paired-dynamo.json"))
save(p/"compiler-comparison.json",selection)
print(cho,results[cho]["steady"]["steps_per_second"],selection["runtime_release"],flush=True)
