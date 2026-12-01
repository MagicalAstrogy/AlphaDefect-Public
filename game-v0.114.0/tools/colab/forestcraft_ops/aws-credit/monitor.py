import os
import datetime as dt,json,subprocess,time
from pathlib import Path
from relay_source import reconcile

PROJECT_ROOT = Path(
    os.environ.get("FORESTCRAFT_PROJECT_ROOT") or Path(__file__).resolve().parents[4]
).expanduser().resolve()

d=Path(__file__).resolve().parent
out=PROJECT_ROOT / "python/runs/forestcraft_colab/collectors/aws-singapore"
out.mkdir(parents=True,exist_ok=True)
end=dt.datetime.fromisoformat(json.loads((d/'estimate.json').read_text())['termination_utc']).timestamp()
failures = 0
last_reconcile = 0
while time.time()<end:
    try:
        cmd=['ssh','-F',str(d/'aws.conf'),'forestcraft-aws','/content/sv_rl/.venv/bin/python','/content/sv_rl/health.py']
        result=subprocess.run(cmd,capture_output=True,check=True,timeout=25)
        r=json.loads(result.stdout)
        tmp=out/'status.tmp';tmp.write_text(json.dumps(r,indent=2));tmp.replace(out/'status.json')
        with (out/'history.jsonl').open('a') as f:f.write(json.dumps(r)+'\n')
        failures = 0
    except (OSError,ValueError,subprocess.SubprocessError) as e:
        print(type(e).__name__, flush=True)
        failures += 1
        if failures >= 2 and time.monotonic() - last_reconcile > 120:
            last_reconcile = time.monotonic()
            try:
                reconcile()
            except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
                print("Relay source check:", type(exc).__name__, flush=True)
    time.sleep(30)
