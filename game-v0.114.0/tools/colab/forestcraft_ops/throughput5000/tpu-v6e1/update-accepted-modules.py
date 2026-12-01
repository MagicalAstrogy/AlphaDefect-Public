"""Copy measured inference changes only, retaining independent project changes and per-release identity."""
import hashlib,importlib,json,os,tempfile
from pathlib import Path
m=importlib.import_module("tpu-control");sync=importlib.import_module("sync-accepted-source")
def main():
 active=m.read(m.w/"active-collector.json");package=active["package"]
 if package in ("shadowverse-boss-release","boss-panel-parity-release","alberta-action-release","alberta-duplicate-hooks-release","fragrantwood-reward-release"):
  sync.sync();return
 lineage=("lycoris-compiled-release","glade-compiled-release","pipe-compiled-release","preview-compiled-release","calamity-compiled-release","puppet-compiled-release","arrow-compiled-release")
 descendants=(*lineage,"pair-practice-release","closed-hand-compiled-release","exhaust-selection-release","saved-property-release")
 supported=("adaptive-release","pipeline-release","compiled-release",*descendants)
 assert package in supported
 latest=m.read(m.w/package/"release.json");assert active["release_field"]==latest["bundle"]
 if package!="adaptive-release":
  label="pipeline" if package=="pipeline-release" else "compiled"
  selected=m.read(m.w/(label+"-selection.json"))
  selection=latest
  if package in descendants:
   if package in ("exhaust-selection-release","saved-property-release"):
    before=m.read(m.w/"closed-hand-compiled-release/release.json")
    assert selection["parent"]==before["bundle"]
    selection=before
   parents=lineage[:lineage.index(package)] if package in lineage else lineage
   for ancestor in reversed(parents):
    previous=m.read(m.w/ancestor/"release.json")
    assert selection["parent"]==previous["bundle"]
    selection=previous
  selection_hash=selection["parent"] if package in descendants else selection["bundle"]
  assert selected["selected"] and selected["sha"]==selection_hash
  names=("python/sts2rl/actor.py","python/sts2rl/tpu_actor.py","python/sts2rl/model.py")
  baseline=[m.read(m.w/p/"file-hashes.json") for p in ("adaptive-release","pipeline-release")]
  target=m.read(m.w/package/"file-hashes.json");src=m.w/package/"verified"/latest["bundle"][:12]
  actions=[]
  for n in names:
   key="game-v0.114.0/"+n;want=target[key][0];existing=sync.file_sha(m.root/n);f=src/key
   assert sync.file_sha(f)==want
   if existing==want:continue
   staged=m.w.parent/"minion-hp/verified.json"
   if n=="python/sts2rl/actor.py" and staged.is_file():
    check=m.read(staged)
    if check["before"][n]==want and check["after"][n]==existing and check["public_tests"]==79:continue
   if existing not in {q[key][0] for q in baseline}:raise RuntimeError("Independent edits require merging in "+n)
   actions.append((m.root/n,f.read_bytes()))
  for f,body in actions:sync.atom(f,body,f.stat().st_mode&0o777)
 sync.sync()
if __name__=="__main__":main()
