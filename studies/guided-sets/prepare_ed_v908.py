import sys,hashlib,json,shutil,time
from pathlib import Path
from ed_memory_v576 import Watch
from owned_pre_ed_v788 import preflight
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
P=Path('.').resolve()
root=P/'research/artifacts/ed_v908_dec17'
worker=P/'scripts/export_ed_v908.py'
w=Watch();w.check(True)
assert worker.is_file()
assert not root.exists()and shutil.disk_usage('.').free>110*2**30
files={str(f):sha(f)for f in [worker,P/'scripts/owned_pre_ed_v788.py',P/'scripts/ed_memory_v576.py',P/'scripts/ed_memory_v512.py',P/'scripts/model_ed_v901.py',P/'scripts/semantic_sets_v908.py']}
for path,d in [('runs/ed_v901_dec17/result.json','a08119a81325e28f63ee005ea1efd654e93c2237ef56024394e03d394fe69dea'),('research/artifacts/ed_v900_dec17/split.npz','407057955eab0776820f1351222f806d4edb507c9f2bb28e84e226b45f3eca23'),('research/artifacts/ed_v900_dec17/keys.json','92896650ed12646f8906b5e7febc3e7d8e3df868003f01d87c701c249eebc1ad')]:
    assert sha(P/path)==d
    files[str(P/path)]=d
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=65,solve_cap=0,updates=0,deadline_seconds=120,task='Export stand-alone semantic posterior + TRAIN-derived context clusters and lossless context direction; no eval labels. Replay on CPU. 65 calls.')
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'])