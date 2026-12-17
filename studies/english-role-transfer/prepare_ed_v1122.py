import sys,hashlib,json,shutil,time
from pathlib import Path
from ed_memory_v576 import Watch
from owned_pre_ed_v788 import preflight
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
P=Path('.').resolve()
root=P/'research/artifacts/ed_v1122_dec17'
worker=P/'scripts/check_ed_v1122.py'
w=Watch();w.check(True)
assert worker.is_file()
assert not root.exists()and shutil.disk_usage('.').free>110*2**30
files={str(f):sha(f)for f in [worker,P/'scripts/owned_pre_ed_v788.py',P/'scripts/ed_memory_v576.py',P/'scripts/ed_memory_v512.py',P/'scripts/event_ed_v1115.py',P/'scripts/read_ed_v1102.py']}
for path,d in [["research/artifacts/ed_v1121_dec17/held.npz","3a539799f8a289f1b8b75f91c1b398f79a453e875c444a52f44d1b37e9663316"],["research/artifacts/ed_v1113_dec17/bank.npz","829bb942a48c8c50b5bc189b88fc4ad9a67a6c33bf152d63eca32b1d176990ed"],["research/artifacts/ed_v1115_dec17/event.npz","070e7554a1c463aa3d3bde6c20ce070ca73a3b3d3ca7f20958ce043ccfb9719d"]]:
    assert sha(P/path)==d
    files[str(P/path)]=d
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=8,solve_cap=0,updates=0,deadline_seconds=120,task="Frozen event selection for additional transfer panel, all sites. Six approaches and one repeat, one state computation.")
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'])