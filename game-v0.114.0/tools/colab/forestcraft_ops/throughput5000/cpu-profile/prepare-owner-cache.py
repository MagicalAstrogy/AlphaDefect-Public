import shutil
from pathlib import Path
d=Path(__file__).resolve().parent;w=d.parent/'native-profile';control=w/'identity-reset';target=w/'identity-owner-cache'
shutil.copytree(control/'engine',target/'engine',dirs_exist_ok=True,ignore=shutil.ignore_patterns('obj','bin'))
src=target/'engine/Sts2Headless';p=src/'PerfPatches.cs';s=p.read_text()
a='            Observation.InstallHookListenerMemo(h);';assert s.count(a)==1;p.write_text(s.replace(a,a+'\n            OwnerCandidateFrame.Install(h);'))
p=src/'Server.cs';s=p.read_text();a='                string op = req.GetProperty("op").GetString()!;'
assert s.count(a)==1;p.write_text(s.replace(a,a+'\n                using var ownerCandidates = OwnerCandidateFrame.ForStep(op == "step");'))
