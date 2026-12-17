import sys,hashlib,json,shutil,time
from pathlib import Path
from ed_memory_v576 import Watch
from owned_pre_ed_v788 import preflight
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
P=Path('.').resolve()
root=P/'research/artifacts/ed_v1134_dec17'
worker=P/'scripts/check_ed_v1134.py'
w=Watch();w.check(True)
assert worker.is_file()
assert not root.exists()and shutil.disk_usage('.').free>110*2**30
files={str(f):sha(f)for f in [worker,P/'scripts/owned_pre_ed_v788.py',P/'scripts/ed_memory_v576.py',P/'scripts/ed_memory_v512.py',]}
for path,d in [["research/artifacts/ed_v1119_dec17/split.npz","e66209cf63688c4498a46ad512661b19b62ef9e6c4cef87974c4d738b4d5dec6"],["research/artifacts/ed_v1133_dec17/vectors.npz","ca4197e220a6cfc5dcc07738de3720528c268e7c7a8ffbcb1565511c2b520f34"],["research/artifacts/ed_v1133_dec17/positions.npz","53aab87a5627dc3981836fdb54859cbf5aec874be1f8e2fea672b248f8fb5ab0"]]:
    assert sha(P/path)==d
    files[str(P/path)]=d
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=3,solve_cap=0,updates=0,deadline_seconds=120,task="Frozen independent English role realization, latent participant exchange and all-site diagnostic, three passes.")
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'])