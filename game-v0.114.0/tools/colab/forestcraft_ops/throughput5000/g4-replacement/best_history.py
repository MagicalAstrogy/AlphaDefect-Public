"""Preserve exactly the indexed historical evaluations for a cold learner replacement."""
import gzip
import hashlib
import json
import tarfile
from prepare import here,run,read,record,sha,index
def main():
    base=run/"best";manifest=read(base/"index.json");entries=manifest["best"]
    official={r["version"]:r for line in (run/"eval.jsonl").open() if (r:=json.loads(line))["version"]<=index["version"]}
    files={"index.json":sha(base/"index.json")}
    for e in entries:
        assert e["file"]==f"v{e['version']}.pt" and all(official[e["version"]][k]==e[k] for k in ("win_rate","floor_mean","seed_set")) and round(official[e["version"]]["time"],1)==e["time"]
        files[e["file"]]=sha(base/e["file"])
    archive=here/"best-history.tar.gz"
    if not archive.exists():
        pending=archive.with_suffix(".incoming")
        with pending.open("wb") as dst,gzip.GzipFile(filename="",fileobj=dst,mode="wb",compresslevel=1,mtime=0) as compressed,tarfile.open(fileobj=compressed,mode="w|") as tar:
            for name in files:tar.add(base/name,arcname=name,recursive=False)
        pending.replace(archive)
    with tarfile.open(archive) as tar:
        assert set(tar.getnames())==set(files)
        for name,digest in files.items():
            with tar.extractfile(name) as src:assert hashlib.file_digest(src,"sha256").hexdigest()==digest
    record("best-history",dict(files=files,archive=sha(archive),bytes=archive.stat().st_size,versions=[e["version"] for e in entries]))
if __name__=="__main__":main()
