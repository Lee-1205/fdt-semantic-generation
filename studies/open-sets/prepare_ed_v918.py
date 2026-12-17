import sys,hashlib,json,shutil,time
from pathlib import Path
from ed_memory_v576 import Watch
from owned_pre_ed_v788 import preflight
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
P=Path('.').resolve()
root=P/'research/artifacts/ed_v918_dec17'
worker=P/'scripts/check_ed_v918.py'
w=Watch();w.check(True)
assert worker.is_file()
assert not root.exists()and shutil.disk_usage('.').free>110*2**30
files={str(f):sha(f)for f in [worker,P/'scripts/owned_pre_ed_v788.py',P/'scripts/ed_memory_v576.py',P/'scripts/ed_memory_v512.py',P/'scripts/local_ed_v918.py',P/'scripts/theme_ed_v916.py']}
for path,d in [["research/artifacts/ed_v900_dec17/split.npz","407057955eab0776820f1351222f806d4edb507c9f2bb28e84e226b45f3eca23"],["research/artifacts/ed_v900_dec17/keys.json","92896650ed12646f8906b5e7febc3e7d8e3df868003f01d87c701c249eebc1ad"],["research/artifacts/ed_v913_dec17/fit.npz","4671e316ba6a022c69cb6149188160380f3840347bf3e908ea5696e2c49c9bf1"],["research/artifacts/ed_v913_dec17/unlabeled.npz","d1471317ce755b163f7bf516fea7bbc2df78e010fca6980e5b9926a89f3acc96"],["research/artifacts/ed_v916_dec17/natural.npz","c13931ee73242e35bd07cde3ea2ebe65f02d08570953804eb4b4db475a9406ef"],["research/artifacts/ed_v916_dec17/natural_context.npy","59ba74decc6a44a37554eb0af654d7b9bf8a2682e112fada7a60639f1c2544ff"]]:
    assert sha(P/path)==d
    files[str(P/path)]=d
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=0,solve_cap=0,updates=0,deadline_seconds=120,task="Variable number per spelling. Require 16 in parent, 5 per child. Costs .008 and .6. Up to six refinements. All local fuzzy probabilities persisted.")
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'])