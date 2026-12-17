import sys,hashlib,json,shutil,time
from pathlib import Path
from ed_memory_v576 import Watch
from owned_pre_ed_v788 import preflight
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
P=Path('.').resolve()
root=P/'research/artifacts/ed_v915b_dec17'
worker=P/'scripts/check_ed_v915b.py'
w=Watch();w.check(True)
assert worker.is_file()
assert not root.exists()and shutil.disk_usage('.').free>110*2**30
files={str(f):sha(f)for f in [worker,P/'scripts/owned_pre_ed_v788.py',P/'scripts/ed_memory_v576.py',P/'scripts/ed_memory_v512.py',P/'scripts/growth_ed_v914.py']}
for path,d in [["research/artifacts/ed_v900_dec17/split.npz","407057955eab0776820f1351222f806d4edb507c9f2bb28e84e226b45f3eca23"],["research/artifacts/ed_v900_dec17/keys.json","92896650ed12646f8906b5e7febc3e7d8e3df868003f01d87c701c249eebc1ad"],["research/artifacts/ed_v913_dec17/fit.npz","4671e316ba6a022c69cb6149188160380f3840347bf3e908ea5696e2c49c9bf1"],["research/artifacts/ed_v913_dec17/unlabeled.npz","d1471317ce755b163f7bf516fea7bbc2df78e010fca6980e5b9926a89f3acc96"],["research/artifacts/ed_v914_dec17/tree.npz","f55ecfb4781fbfa5fb3c093bdbe292fcd94e4b26aa578cd29461629807653c78"],["research/artifacts/ed_v914_dec17/train.npz","b322b96d69ada39548d103f93f3adedc656922b4b7c18ee20284a52afe89241e"],["research/artifacts/ed_v914_dec17/held.npz","4e7c119580c4a483ba3d9f91b12a3428fad2ef5133471de7d4e5fa3c46c1483a"],["research/artifacts/ed_v900_dec17/scoring.json","9e9a3754e86756d3585446983f0a60358db9fa417ead363c87311c58f73b6361"],["research/artifacts/ed_v898_dec17/semcor.zip","126fa2e829ab63edd5b3fd9de45ef1d60d6880e01e25abc55b5ac7918a824655"]]:
    assert sha(P/path)==d
    files[str(P/path)]=d
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=0,solve_cap=0,updates=0,deadline_seconds=120,task="V915 diagnostics only, use isolated watchdog variable. Post-fit 3 document matched SemCor contrasts and word resampling.")
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'])