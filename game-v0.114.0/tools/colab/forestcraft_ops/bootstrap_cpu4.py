"""Run inside the specifically allocated sv-elf-cpu4 SSH root session."""
import hashlib
import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path

b=Path('/content/sv_rl')
bundle_sha=sys.argv[1]
assert Path('/proc/self/cgroup').read_text().strip()=='0::/'
b.mkdir(exist_ok=True)
stamp=b/'.forestcraft-weight-revision'
if stamp.exists() and stamp.read_text().strip()!=bundle_sha:
    raise RuntimeError('A different release is installed on the requested CPU VM')
if not stamp.exists():
    archive=Path('/content/forestcraft-collector.tar.gz.partial')
    with archive.open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==bundle_sha
    with tarfile.open(archive) as t:
        t.extractall(b,filter='data')
    archive.replace('/content/forestcraft-collector.tar.gz')
    (b/'.forestcraft-distributed-revision').write_text(bundle_sha)
    stamp.write_text(bundle_sha)
secret=sys.stdin.buffer.read(64)
assert len(secret)==64 and len(bytes.fromhex(secret.decode()))==32
with os.fdopen(os.open(b/'.bridge-token',os.O_WRONLY|os.O_CREAT|os.O_TRUNC,0o600),'wb') as f:
    f.write(secret)
pid_file=b/'collector.pid'
if pid_file.exists():
    pid=int(pid_file.read_text());cmd=Path(f'/proc/{pid}/cmdline')
    if cmd.exists() and any(x.endswith((b'/remote_actors.py',b'/forestcraft-collector.sh')) for x in cmd.read_bytes().split(bytes(1))):
        print(json.dumps(dict(pid=pid,resumed=True)));sys.exit()
script=b/'forestcraft-collector.sh'
script.write_text("""set -euo pipefail
cd /content/sv_rl
export DOTNET_TieredPGO=1 DOTNET_EnableWriteXorExecute=0 DOTNET_ROOT=/content/sv_rl/dotnet STS2_DOTNET=/content/sv_rl/dotnet/dotnet
export STS2_GAME_DIR=/content/sv_rl/game-v0.114.0/game/v0.114.0 STS2_VOCAB=/content/sv_rl/game-v0.114.0/engine/catalog/vocab.txt STS2_NO_DOWNSIDE_RELICS=/content/sv_rl/game-v0.114.0/engine/catalog/no_downside_relics.txt
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
exec 9>/content/sv_rl/collector.lock
flock -n 9 || exit 0
echo $$ > collector.pid
mkdir -p runs/collector
exec python3 -I -u game-v0.114.0/tools/remote/remote_actors.py --config /content/sv_rl/forestcraft_config.json --run-dir /content/sv_rl/runs/collector --host 127.0.0.1 --port 47321 --token-file /content/sv_rl/.bridge-token --rank0 400 --actors 2 --envs 10 --weight-deltas --device cpu --actor-threads 2
""")
with (b/'collector.log').open('ab') as log:
    worker=subprocess.Popen(['bash',str(script)],cwd=b,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
print(json.dumps(dict(pid=worker.pid,engines=20,rank0=400,sha256=bundle_sha)))
