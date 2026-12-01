"""Wait for the authorized Colab L4, upload the verified bundle and launch calibration/training via SSH."""
import datetime
import fcntl
import hashlib
import json
import os
import shlex
import subprocess
import time
from pathlib import Path

cache = Path(__file__).resolve().parent
lock = (cache / 'launch.lock').open('a')
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
bundle = cache / 'forestcraft.tar.gz'
with bundle.open('rb') as f:
    digest = hashlib.file_digest(f,'sha256').hexdigest()
prefix = [str(Path.home()/'.local/bin/colab'),'--auth=adc']
session = 'sv-elf'
def log(message):
    print(datetime.datetime.now().astimezone().isoformat(timespec='seconds'), message, flush=True)
def command(args, timeout=60, request=30, data=None):
    cli = prefix
    if args[0] == 'new':
        cli = [str(Path.home()/'.local/share/uv/tools/google-colab-cli/bin/python'),str(cache/'allocate.py'),'--auth=adc']
    return subprocess.run(cli + args, input=data, capture_output=True, text=True, timeout=timeout,
                          env=dict(os.environ,COLAB_CLI_REQUEST_TIMEOUT=str(request),COLAB_CLI_ASSIGN_RETRIES='4',
                                   COLAB_CLI_RETRY_BACKOFF='15'))
def ssh(args, data=None, timeout=60):
    r=command(['ssh','-s',session,'--',*args],timeout=timeout,data=data)
    if r.returncode: raise RuntimeError(f"Colab SSH command {args[0]} exited {r.returncode}")
    return r.stdout.strip()
def install():
    if ssh(['cat','/proc/self/cgroup']).splitlines()[-1] != '0::/':
        raise RuntimeError('Expected Colab SSH root cgroup')
    base='/content/sv_rl'
    ssh(['mkdir','-p',base])
    marker=base+'/.forestcraft-release'
    current=ssh(['bash','-c',f'test ! -f {marker} || cat {marker}'])
    if current and current!=digest:
        raise RuntimeError('A different release is present; inspect before replacing it')
    if not current:
        archive='/content/forestcraft-v30.tar.gz'
        remote_hash=ssh(['bash','-c',f'test ! -f {archive} || sha256sum {archive}'])
        if not remote_hash.startswith(digest):
            log('Uploading '+bundle.name)
            with bundle.open('rb') as f:
                r=subprocess.run(prefix+['ssh','-s',session,'--','bash','-ce','cat > '+archive+'.partial'],
                                 stdin=f,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,timeout=660,
                                 env=dict(os.environ,COLAB_CLI_REQUEST_TIMEOUT='60'))
            if r.returncode: raise RuntimeError(f'SSH upload exited {r.returncode}')
            if not ssh(['sha256sum',archive+'.partial']).startswith(digest):
                raise RuntimeError('SSH upload checksum mismatch')
            ssh(['mv',archive+'.partial',archive])
        if not ssh(['sha256sum',archive]).startswith(digest):
            raise RuntimeError('Uploaded bundle checksum mismatch')
        ssh(['tar','-xzf',archive,'-C',base],timeout=180)
        # Preserve an older directory while giving this release a fresh run path.
        ssh(['bash','-ce',f'if test -d {base}/runs/forestcraft; then mv -T {base}/runs/forestcraft {base}/runs/forestcraft-before-v30-$(date +%s); fi\nprintf "%s" {digest} > {marker}'])
    check=ssh(['bash','-ce','python3 -c "import xxhash" >/dev/null 2>&1 || python3 -m pip install -q xxhash\n'
                            'python3 -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name())"\n'
                            '/content/sv_rl/dotnet/dotnet --list-runtimes\n'
                            'nvidia-smi --query-gpu=name,memory.total --format=csv,noheader\nnproc'],timeout=120)
    if 'L4' not in check or '9.0.23' not in check:
        raise RuntimeError('Unexpected hardware or runtime: '+check)
    log(check)
    job='''set -euo pipefail
cd /content/sv_rl
export DOTNET_TieredPGO=1 DOTNET_EnableWriteXorExecute=0 DOTNET_ROOT=/content/sv_rl/dotnet STS2_DOTNET=/content/sv_rl/dotnet/dotnet
export STS2_GAME_DIR=/content/sv_rl/game-v0.114.0/game/v0.114.0
export STS2_VOCAB=/content/sv_rl/game-v0.114.0/engine/catalog/vocab.txt STS2_NO_DOWNSIDE_RELICS=/content/sv_rl/game-v0.114.0/engine/catalog/no_downside_relics.txt
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1 TORCHINDUCTOR_COMPILE_THREADS=2
export TORCHINDUCTOR_CACHE_DIR=/content/sv_rl/inductor
exec 9>/content/sv_rl/forestcraft-job.lock
flock -n 9 || exit 0
echo $$ > /content/sv_rl/forestcraft-job.pid
scale=game-v0.114.0/tools/colab/forestcraft_scale.py
if ! test -s scaling/train_config.json; then
    python3 -u "$scale" forestcraft_config.json scaling && result=0 || result=$?
    if test "$result" = 2; then python3 -u "$scale" forestcraft_config.json scaling --points 30 32; else test "$result" = 0; fi
fi
mkdir -p runs/forestcraft
exec python3 -I -u game-v0.114.0/python/train_defect.py --config /content/sv_rl/scaling/train_config.json >>runs/forestcraft/train.log 2>&1
'''
    ssh(['python3','-c','import sys,pathlib; pathlib.Path("/content/sv_rl/forestcraft-job.sh").write_text(sys.stdin.read())'],data=job)
    # Idempotent after a lost acknowledgement. A second job cannot acquire the training lock.
    ssh(['bash','-c','cd /content/sv_rl && (nohup bash /content/sv_rl/forestcraft-job.sh </dev/null >>forestcraft-job.log 2>&1 & )'])
    ps=ssh(['bash','-ce','cd /content/sv_rl; for n in 1 2 3 4 5; do test -s forestcraft-job.pid && break; sleep 1; done; p=$(cat forestcraft-job.pid); ps -p "$p" -o pid=,etime=,args=; cat /proc/"$p"/cgroup'])
    log('Started '+ps)
    (cache/'launch_receipt.json').write_text(json.dumps(dict(time=time.time(),session=session,sha256=digest,process=ps,hardware=check),indent=2))
def main():
    while True:
        try:
            listing=command(['sessions'])
            if listing.returncode or ('No active sessions' not in listing.stdout and '[' not in listing.stdout):
                log('Unable to verify assignments (CLI status %s)'%listing.returncode)
            elif '['+session+']' in listing.stdout:
                install()
                return
            elif 'No active sessions' in listing.stdout:
                log('Requesting L4')
                r=command(['new','-s',session,'--gpu','L4'],timeout=900,request=160)
                if not r.returncode: continue
                log('Allocation failed: '+(r.stderr or r.stdout).splitlines()[-1][-240:])
            else:
                log('Waiting for named assignment; another assignment is present')
        except (subprocess.TimeoutExpired, RuntimeError) as exc:
            log(str(exc)[-500:])
        time.sleep(240)
if __name__=='__main__':
    main()
