import sys,hashlib,json,shutil,time
from pathlib import Path
from ed_memory_v576 import Watch
from owned_pre_ed_v788 import preflight
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
P=Path('.').resolve()
root=P/'research/artifacts/ed_v1064_dec17'
worker=P/'scripts/check_ed_v1064.py'
w=Watch();w.check(True)
assert worker.is_file()
assert not root.exists()and shutil.disk_usage('.').free>110*2**30
files={str(f):sha(f)for f in [worker,P/'scripts/owned_pre_ed_v788.py',P/'scripts/ed_memory_v576.py',P/'scripts/ed_memory_v512.py',P/'scripts/events_ed_v1033.py',P/'scripts/status_data_ed_v1058.py',P/'scripts/data_ed_v779.py']}
for path,d in [["research/artifacts/ed_v778_dec16/fb374d419588a4632f3f557e76b4b70aebbca790","446a9538cb6c348e3516120d7c08b09f57c36495e2acfffe59a5bf8b0cfb1a2d"],["research/artifacts/ed_v900_dec17/keys.json","92896650ed12646f8906b5e7febc3e7d8e3df868003f01d87c701c249eebc1ad"],["research/artifacts/ed_v898_dec17/semcor.zip","126fa2e829ab63edd5b3fd9de45ef1d60d6880e01e25abc55b5ac7918a824655"],["research/artifacts/ed_v1058_dec17/training.json","ae7ae7797b5accdfa3b481125f69ef799e1a06d6bf200f9d59308db2edd6e20b"],["research/artifacts/ed_v1058_dec17/labels.json","b473bab0593f45aaa27face5ba87df6d42b972ad004af8e39d3e6522046f0f4d"],["research/artifacts/ed_v1053_dec17/input.json","bb0b19825626a5f16dfab57badd2352c7b4220824eccca2e0e7dfc6e7574cf1a"],["research/artifacts/ed_v1053_dec17/labels.json","20d469b09902b1f96007d063134dcbe663423ab770e501fea419168795b32c95"]]:
    assert sha(P/path)==d
    files[str(P/path)]=d
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=0,solve_cap=0,updates=0,deadline_seconds=120,task="New scope and role chains. Distinguish prior challenge and local corpus cue checks from new documents.")
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'])