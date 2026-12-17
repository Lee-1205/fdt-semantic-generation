import sys,hashlib,json,shutil,time
from pathlib import Path
from ed_memory_v576 import Watch
from owned_pre_ed_v788 import preflight
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
P=Path('.').resolve()
root=P/'research/artifacts/ed_v1035_dec17'
worker=P/'scripts/check_ed_v1035.py'
w=Watch();w.check(True)
assert worker.is_file()
assert not root.exists()and shutil.disk_usage('.').free>110*2**30
files={str(f):sha(f)for f in [worker,P/'scripts/owned_pre_ed_v788.py',P/'scripts/ed_memory_v576.py',P/'scripts/ed_memory_v512.py',P/'scripts/assertion_ed_v1029.py']}
for path,d in [["research/artifacts/ed_v1029_dec17/signed.npz","7c74316b1e6a07b2d90387852de728e616a4ff9aa717b44f89f0ea00e7b56de4"],["research/artifacts/ed_v1034_dec17/base.npy","bb571797152af8227e2a628e8b746e02c4de473fc2aa78b6f93a333d5de1a093"],["research/artifacts/ed_v1034_dec17/scope.npy","5d7dcf2ac6923cc2d78072ac2ef5fff10f91fec6d9f72cd06f38640c515b9b6e"]]:
    assert sha(P/path)==d
    files[str(P/path)]=d
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=2,solve_cap=0,updates=0,deadline_seconds=120,task="Single-scope legacy gate on two input-only matched panels, no labels.")
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'])