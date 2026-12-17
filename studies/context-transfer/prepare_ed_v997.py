import sys,hashlib,json,shutil,time
from pathlib import Path
from ed_memory_v576 import Watch
from owned_pre_ed_v788 import preflight
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
P=Path('.').resolve()
root=P/'research/artifacts/ed_v997_dec17'
worker=P/'scripts/check_ed_v997.py'
w=Watch();w.check(True)
assert worker.is_file()
assert not root.exists()and shutil.disk_usage('.').free>110*2**30
files={str(f):sha(f)for f in [worker,P/'scripts/owned_pre_ed_v788.py',P/'scripts/ed_memory_v576.py',P/'scripts/ed_memory_v512.py',P/'scripts/model_ed_v996.py']}
for path,d in [["runs/ed_v996_dec17/context_256.pt","5dcd508e062a3f92a7972d96a8534c6bf27870b0b0dd33d49a38b332d02deac2"],["runs/ed_v996_dec17/context_2489.pt","176f81fb728e1c3ae399f59f8ba6c9daabe69530dee43667fdea28ec3bc2f6ef"],["runs/ed_v996_dec17/plan.json","a801031a859fcd474bfe1de51b4693dd4ad025f225f883d28bb4090e97fb37ae"],["research/artifacts/ed_v995_dec17/order.npz","d400ad6225f40c1e50e17c63fa934788c367926a388ba5292f269a244a135571"],["research/artifacts/ed_v995_dec17/encoding.npz","25ba87cc5f7c700addde706575d9856c829d69c7d7d752f89c8628ea5c0397e7"],["research/artifacts/ed_v995_dec17/train.npz","ef83942795e01aafca1925f11cbada65ccc7dc05cd5ccbf639b3264057c73f33"],["research/artifacts/ed_v900_dec17/split.npz","407057955eab0776820f1351222f806d4edb507c9f2bb28e84e226b45f3eca23"]]:
    assert sha(P/path)==d
    files[str(P/path)]=d
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=9,solve_cap=0,updates=0,deadline_seconds=120,task="Independent V996 reconstruction of order, update history, state hashes, frozen word bank, 4096 presampled held center prediction vs rotated input and deterministic repeats.")
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'])