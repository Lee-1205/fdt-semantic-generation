import sys,hashlib,json,shutil,time
from pathlib import Path
from ed_memory_v576 import Watch
from owned_pre_ed_v788 import preflight
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
P=Path('.').resolve()
root=P/'research/artifacts/ed_v1013_dec17'
worker=P/'scripts/check_ed_v1013.py'
w=Watch();w.check(True)
assert worker.is_file()
assert not root.exists()and shutil.disk_usage('.').free>110*2**30
files={str(f):sha(f)for f in [worker,P/'scripts/owned_pre_ed_v788.py',P/'scripts/ed_memory_v576.py',P/'scripts/ed_memory_v512.py',P/'scripts/model_ed_v1010.py']}
for path,d in [["research/artifacts/ed_v1012_dec17/test.npz","168f3376d9c6d9a2cf6e1796c9567f04e3d4186c0d3e5c57c6d4198ce85f65dc"],["research/artifacts/ed_v1012_dec17/test_gate.npy","5cf659342ddfde3d0e3f6177326f0aab7764392e6fb279e044a9f2938aefaa79"],["research/artifacts/ed_v1012_dec17/fresh_gate.npy","726a014dea3d937349a513157888a0489a09569ff454c50e5502b3f91d48d188"],["research/artifacts/ed_v1012_dec17/gate.npy","e9db7fb838816c68841072b73857782bbc8e5fc7f420e08039f8185661b0bd07"],["research/artifacts/ed_v1008_dec17/test.npz","3d64d4a0a843dbe63ff2106542566877479d41649215bd31ec8e1d2b5ef1cda7"],["research/artifacts/ed_v1008_dec17/fresh.npz","0826fbcde9a563e65e7858888951a17144e8c16c7aa6b3a369508351cdc37e61"],["research/artifacts/ed_v1009_dec17/basis.npz","9adcd35b4724f37fda47b88ef27ffa16e1710d45dec55ef1ac0efdd7eecb570a"],["runs/ed_v1010_dec17/graph_1728.pt","74b962bb606b1e8218c26ced9e6671b89522799e8b4e4a810f11461e3b06a317"],["runs/ed_v1010_dec17/joint_1728.pt","1e603bdd9b58ef01208c02538c09c1bc425f37744ecfd8cd99bec187c5c68bbe"]]:
    assert sha(P/path)==d
    files[str(P/path)]=d
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=300,solve_cap=0,updates=0,deadline_seconds=120,task="Fixed CPU 300 calls, no refitting, all vocabulary IDs, no English output strings until independent scoring.")
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'])