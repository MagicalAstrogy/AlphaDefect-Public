"""Stage a hash-verified native update beside the live release on the six campaign machines."""
import os
import concurrent.futures
import hashlib
import io
import json
import shlex
import subprocess
import tarfile
from pathlib import Path

PROJECT_ROOT = Path(
    os.environ.get("FORESTCRAFT_PROJECT_ROOT") or Path(__file__).resolve().parents[4]
).expanduser().resolve()

d = Path(__file__).resolve().parent
c = d.parent
root = PROJECT_ROOT
reports = root / "python/runs/forestcraft_colab/ritsulib_0.6.16.1"
meta = json.loads((d / "manifest.json").read_text())
native_rel = "game-v0.114.0/engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"
nodes = ("sv-elf", "sv-elf-cpu", "sv-elf-cpu2", "sv-elf-cpu3", "gce", "aws")


def ssh(node):
    if node in ("gce", "aws"):
        return ["ssh", "-F", str(c / (node + "-credit") / (node + ".conf")), "forestcraft-" + node]
    return ["ssh", "-S", str(c / (node + ".sock")), "-o", "ProxyCommand=false", "root@colab-runtime"]


def remote(node, script, data=b"", timeout=45, nice=False):
    cmd = (["nice", "-n", "15"] if nice else []) + ["python3", "-c", script]
    res = subprocess.run(ssh(node) + [shlex.join(cmd)], input=data, capture_output=True, timeout=timeout)
    if res.returncode:
        raise RuntimeError(node + ": " + res.stderr.decode(errors="replace")[-500:])
    return res.stdout


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    t = path.with_suffix(".pending")
    t.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    t.replace(path)


def stage(node, payload):
    code = r"""
from pathlib import Path
import hashlib, io, json, os, stat, sys, tarfile, time
b = Path('/content/sv_rl')
old = b/'reward-fix'
w = b/'ritsu-06161'
s = w/'release'
s.mkdir(exist_ok=True, parents=True)
def sha(p):
    with p.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()
with tarfile.open(fileobj=io.BytesIO(sys.stdin.buffer.read())) as tf:
    manifest = json.load(tf.extractfile('manifest.json'))
    hashes = json.load(tf.extractfile('file-hashes.json'))
    assert manifest['bundle'] == release
    assert json.loads((old/'staged.json').read_text())['bundle'] == manifest['base']
    copied = 0
    for name, (digest, mode) in hashes.items():
        target = s/name
        if not target.is_file():
            target.parent.mkdir(exist_ok=True, parents=True)
            if name in manifest['files']:
                data = tf.extractfile(name).read()
                assert hashlib.sha256(data).hexdigest() == digest
                tmp = target.with_name(target.name+'.new')
                tmp.write_bytes(data)
                tmp.chmod(mode)
                tmp.replace(target)
                copied += 1
            else:
                src = old/'release'/name
                os.link(src, target)
        assert sha(target) == digest, name
        assert stat.S_IMODE(target.stat().st_mode) & 0o111 == mode & 0o111, name
    diagnostics=w/'probe'
    diagnostics.mkdir(exist_ok=True)
    for name,h in json.load(tf.extractfile('probe-hashes.json')).items():
        data=tf.extractfile('probe/'+name).read()
        assert hashlib.sha256(data).hexdigest()==h
        tmp=diagnostics/(name+'.new');tmp.write_bytes(data);tmp.replace(diagnostics/name)
    record = dict(bundle=release, base=manifest['base'], files=len(hashes), transferred=copied,
                  native_sha256=hashes[native_rel][0], verified_at=time.time())
    (w/'manifest.json').write_text(json.dumps(manifest, indent=2))
    t = w/'staged.tmp'
    t.write_text(json.dumps(record,indent=2))
    t.replace(w/'staged.json')
    print(json.dumps(record))
"""
    result = json.loads(remote(node, f"release={meta['bundle']!r}\nnative_rel={native_rel!r}\n" + code,
                               payload, timeout=300, nice=True))
    print(node, result["files"], result["native_sha256"][:12], flush=True)
    return node, result


if __name__ == "__main__":
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz", compresslevel=3) as t:
        probe=d/'probe/bin/Release/net9.0'
        proofs={}
        for name in ('ManagedIdentity.dll','ManagedIdentity.runtimeconfig.json','ManagedIdentity.deps.json'):
            proofs[name]=hashlib.sha256((probe/name).read_bytes()).hexdigest()
            t.add(probe/name,arcname='probe/'+name)
        payload=json.dumps(proofs).encode()
        member=tarfile.TarInfo('probe-hashes.json');member.size=len(payload);t.addfile(member,io.BytesIO(payload))
        for name in ("manifest.json", "file-hashes.json"):
            t.add(d / name, arcname=name)
        for name in meta["files"]:
            t.add(d / "extracted" / name, arcname=name)
    payload = buf.getvalue()
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(nodes)) as pool:
        receipts = dict(pool.map(lambda node: stage(node, payload), nodes))
    save(reports / "staged.json", receipts)
    save(reports / "manifest.json", meta)
