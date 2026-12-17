import sys,hashlib,json,shutil,time
from pathlib import Path
from ed_memory_v576 import Watch
from owned_pre_ed_v788 import preflight
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
P=Path('.').resolve()
root=P/'research/artifacts/ed_v1026_dec17'
worker=P/'scripts/check_ed_v1026.py'
w=Watch();w.check(True)
assert worker.is_file()
assert not root.exists()and shutil.disk_usage('.').free>110*2**30
files={str(f):sha(f)for f in [worker,P/'scripts/owned_pre_ed_v788.py',P/'scripts/ed_memory_v576.py',P/'scripts/ed_memory_v512.py',P/'scripts/local_polarity_ed_v1026.py']}
for path,d in [["research/artifacts/ed_v1023_dec17/broad.npy","84bcdd88f9f5174c8ff3d538547aaad666c53e4321715b941c14c7584cca8c5d"],["research/artifacts/ed_v1017_dec17/train.npz","02fc4310937f8259be6134cfbed1d1652e9713f90f16bd2a0f85d3392e3f139a"]]:
    assert sha(P/path)==d
    files[str(P/path)]=d
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=0,solve_cap=0,updates=0,deadline_seconds=120,task="Fit local evidence and threshold from 8192 TRAIN events once. No neural forward calls.")
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'])