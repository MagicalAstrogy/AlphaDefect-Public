"""Update files in an existing Forestcraft runtime without modifying its run or allocating a VM."""
import hashlib,json,shlex,subprocess,sys,tarfile
from pathlib import Path
c=Path(__file__).resolve().parent
name=sys.argv[1]
assert name in ('sv-elf','sv-elf-cpu','sv-elf-cpu2','sv-elf-cpu3')
m=json.loads((c/'obs-final-manifest.json').read_text())
with tarfile.open(c/'forestcraft-collector.tar.gz') as t:
    m['previous_files']={}
    for path in m['files']:
        try:old=t.extractfile(path)
        except KeyError:continue
        with old:m['previous_files'][path]=hashlib.file_digest(old,'sha256').hexdigest()
program='import hashlib,io,json,os,stat,sys,tarfile\nfrom pathlib import Path\nm='+repr(m)+'''
base=Path('/content/sv_rl')
assert Path('/proc/self/cgroup').read_text().strip()=='0::/'
assert (base/'.forestcraft-weight-revision').read_text().strip()==m['base']
def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
raw=sys.stdin.buffer.read();assert hashlib.sha256(raw).hexdigest()==m['overlay']
with tarfile.open(fileobj=io.BytesIO(raw)) as tar:
    assert set(tar.getnames())==set(m['files'])
    contents={n:tar.extractfile(n).read() for n in m['files']}
for n,content in contents.items():
    assert hashlib.sha256(content).hexdigest()==m['files'][n]
    dest=base/n
    if dest.exists():assert sha(dest) in {m['files'][n],m['previous_files'].get(n)}
    else:assert n not in m['previous_files']
for n,content in contents.items():
    dest=base/n
    if dest.exists() and sha(dest)==m['files'][n]:continue
    if dest.exists():
        backup=base/'obs-update/previous'/n;backup.parent.mkdir(parents=True,exist_ok=True)
        if not backup.exists():os.link(dest,backup)
    dest.parent.mkdir(parents=True,exist_ok=True);temp=dest.with_name(dest.name+'.obs-new')
    temp.write_bytes(content)
    if dest.exists():temp.chmod(stat.S_IMODE(dest.stat().st_mode))
    os.replace(temp,dest)
assert all(sha(base/n)==digest for n,digest in m['files'].items())
d=base/'obs-update';d.mkdir(exist_ok=True)
(d/'manifest.json').write_text(json.dumps(m,indent=2))
marker=base/'.forestcraft-obs-revision';tmp=marker.with_suffix('.tmp');tmp.write_text(m['bundle']);tmp.replace(marker)
print('Verified installed engine',m['bundle'])
'''
ssh=['ssh','-S',str(c/(name+'.sock')),'-o','ProxyCommand=false','root@colab-runtime',shlex.join(['python3','-c',program])]
r=subprocess.run(ssh,input=(c/'obs-final-update.tar.gz').read_bytes(),capture_output=True,timeout=55)
print(name,r.stdout.decode().strip(),r.stderr.decode()[-220:]);r.check_returncode()
