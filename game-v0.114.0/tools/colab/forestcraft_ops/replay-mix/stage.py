"""Materialize the tested release without changing any executing source path or shared game file."""
import argparse,concurrent.futures,hashlib,io,json,os,shlex,subprocess,tarfile
from pathlib import Path
d=Path(__file__).resolve().parent
cache=d.parent
nodes=('sv-elf','sv-elf-cpu','sv-elf-cpu2','sv-elf-cpu3','gce','aws')
m=json.loads((d/'manifest.json').read_text())
target='/content/sv_rl/replay-mix/release'
def cmd(node):
    if node in ('gce','aws'):return ['ssh','-F',str(cache/(node+'-credit')/(node+'.conf')),'forestcraft-'+node]
    return ['ssh','-S',str(cache/(node+'.sock')),'-o','ProxyCommand=false','root@colab-runtime']
def remote(node,code,input=b'',timeout=100):
    r=subprocess.run([*cmd(node),shlex.join(['nice','-n','15','python3','-c',code])],input=input,capture_output=True,timeout=timeout)
    if r.returncode:raise RuntimeError(f'{node}: {r.stderr.decode(errors="replace")[-500:]}')
    return r.stdout
def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def manifest():
    archive=d/'forestcraft-replay.tar.gz'
    assert digest(archive)==m['bundle']
    with tarfile.open(archive) as tar:
        files={x.name:[hashlib.file_digest(tar.extractfile(x),'sha256').hexdigest(),x.mode & 0o777] for x in tar if x.isfile()}
    (d/'file-hashes.json').write_text(json.dumps(files,separators=(',',':')))
    return files
def stage(node,files):
    header=r"""
import hashlib,io,json,os,stat,sys,tarfile,time
from pathlib import Path
base=Path('/content/sv_rl');work=base/'replay-mix';work.mkdir(exist_ok=True)
stage=work/'release';stage.mkdir(exist_ok=True)
def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
"""
    scan=header+"""
spec=json.load(sys.stdin);missing=[]
for name,(h,mode) in spec.items():
    f=stage/name;src=base/name
    if f.exists():
        if digest(f)==h:continue
        raise RuntimeError('Unexpected staged file: '+name)
    if src.is_file() and digest(src)==h and stat.S_IMODE(src.stat().st_mode) & 0o111 == mode & 0o111:
        f.parent.mkdir(parents=True,exist_ok=True);os.link(src,f)
    else:missing.append(name)
print(json.dumps(missing))
"""
    missing=json.loads(remote(node,scan,json.dumps(files).encode()))
    if missing:
        blob=io.BytesIO()
        with tarfile.open(fileobj=blob,mode='w:gz',compresslevel=3) as t:
            for name in missing:t.add(d/'extracted'/name,arcname=name,recursive=False)
        b=blob.getvalue()
        load=header+'expected='+repr({n:files[n] for n in missing})+'\n'+"""
with tarfile.open(fileobj=io.BytesIO(sys.stdin.buffer.read())) as t:
    assert set(t.getnames())==set(expected)
    for mem in t:
        name=mem.name;data=t.extractfile(mem).read()
        assert hashlib.sha256(data).hexdigest()==expected[name][0]
        f=stage/name;f.parent.mkdir(parents=True,exist_ok=True);tmp=f.with_name(f.name+'.installing')
        tmp.write_bytes(data);tmp.chmod(expected[name][1]);os.replace(tmp,f)
"""
        remote(node,load,b)
    final=header+'revision='+repr(m['bundle'])+'\n'+"""
files=json.load(sys.stdin)
for n,(h,mode) in files.items():
    assert digest(stage/n)==h,n
info=dict(bundle=revision,files=len(files),verified_at=time.time())
mark=work/'staged.json';tmp=mark.with_suffix('.tmp');tmp.write_text(json.dumps(info));tmp.replace(mark)
print(json.dumps(info))
"""
    info=json.loads(remote(node,final,json.dumps(files).encode()))
    print(node,info['files'],'verified, transferred files',len(missing),flush=True)
    return node,{**info,'transferred':missing}
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('nodes',nargs='*');a=ap.parse_args()
    files=manifest();requested=a.nodes or nodes
    assert set(requested)<=set(nodes)
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:report=dict(pool.map(lambda n:stage(n,files),requested))
    (d/'staged-hosts.json').write_text(json.dumps(report,indent=2))
