import sys,hashlib,json,shutil,time
from pathlib import Path
from ed_memory_v576 import Watch
from owned_pre_ed_v788 import preflight
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
P=Path('.').resolve()
root=P/'research/artifacts/ed_v936_dec17'
worker=P/'scripts/check_ed_v936.py'
w=Watch();w.check(True)
assert worker.is_file()
assert not root.exists()and shutil.disk_usage('.').free>110*2**30
files={str(f):sha(f)for f in [worker,P/'scripts/owned_pre_ed_v788.py',P/'scripts/ed_memory_v576.py',P/'scripts/ed_memory_v512.py',]}
for path,d in [["research/artifacts/ed_v930_dec17/bridge.pt","150b938f452dc27c635004d609c508d0d85696267fb045efd98d8d6e8b4023e0"],["research/artifacts/ed_v931_dec17/syntax.pt","2b5d468bf2d88c142d32a899711459edf69c736db41b475114ffb2844af38313"],["runs/ed_v784_dec16/full_0392/layer_00.pt","1d373c13e900b532de7518c1263b9922cbef3ba999d4fd2036294c64db9a352b"],["runs/ed_v894_dec16/features.npz","31e332efe8b1162f063905dff629520544fa7831fc15dbc788bce6e82909b3fe"],["runs/ed_v911_dec17/features.npz","b191b805a45cfe66927b3c38577884bd520b30a9644415b52d27030673637078"]]:
    assert sha(P/path)==d
    files[str(P/path)]=d
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=400,solve_cap=0,updates=0,deadline_seconds=120,task="Hold emitted ids out. Continuous packet to soft evidence and roles. No decoder token decisions, retrieval or target.")
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'])