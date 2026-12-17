import sys,hashlib,json,shutil,time
from pathlib import Path
from ed_memory_v576 import Watch
from owned_pre_ed_v788 import preflight
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
P=Path('.').resolve()
root=P/'research/artifacts/ed_v950_dec17'
worker=P/'scripts/check_ed_v950.py'
w=Watch();w.check(True)
assert worker.is_file()
assert not root.exists()and shutil.disk_usage('.').free>110*2**30
files={str(f):sha(f)for f in [worker,P/'scripts/owned_pre_ed_v788.py',P/'scripts/ed_memory_v576.py',P/'scripts/ed_memory_v512.py',P/'scripts/substitute_ed_v949b.py']}
for path,d in [["research/artifacts/ed_v915b_dec17/contrasts.npz","cf720f4c8842a0b61bd1fb670214267f86398e376a0424109bbad38c77b0bb00"],["research/artifacts/ed_v900_dec17/split.npz","407057955eab0776820f1351222f806d4edb507c9f2bb28e84e226b45f3eca23"],["research/artifacts/ed_v916_dec17/natural.npz","c13931ee73242e35bd07cde3ea2ebe65f02d08570953804eb4b4db475a9406ef"],["research/artifacts/ed_v949_dec17/stat.npz","56d68f4351d2c002ab70e49ada0c0ad45aa85ee5f69b8da5d759e38d88806491"],["research/artifacts/ed_v949c_dec17/responses.npz","75ea3c37614d09619e91ce60d83ba49e98b5d4a80fd49933946d4c865a844cca"],["research/artifacts/ed_v946c_dec17/margins.npz","22ceff6e9867ead159029b3b3a5bbddee58b0dc04b1f4d5344821580cb66da65"],["research/artifacts/ed_v948_dec17/margins.npz","e84a7ab4fa5d42458799f2783a0aab67b3780ccfce7ceecbb7c844f6de3bf5be"]]:
    assert sha(P/path)==d
    files[str(P/path)]=d
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=0,solve_cap=0,updates=0,deadline_seconds=120,task="Frozen distributional substitutes versus 12 frequency-preserving permutations and preexisting context. No new training.")
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'])