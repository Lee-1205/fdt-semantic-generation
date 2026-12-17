import sys,hashlib,json,shutil,time
from pathlib import Path
from ed_memory_v576 import Watch
from owned_pre_ed_v788 import preflight
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
P=Path('.').resolve()
root=P/'research/artifacts/ed_v1043_dec17'
worker=P/'scripts/check_ed_v1043.py'
w=Watch();w.check(True)
assert worker.is_file()
assert not root.exists()and shutil.disk_usage('.').free>110*2**30
files={str(f):sha(f)for f in [worker,P/'scripts/owned_pre_ed_v788.py',P/'scripts/ed_memory_v576.py',P/'scripts/ed_memory_v512.py',]}
for path,d in [["research/artifacts/ed_v1034_dec17/fit.npy","84cf40034e0c1b1fadc58e049ba9358ef26029a42a8469a581fcd0b2998b6a26"],["research/artifacts/ed_v1033_dec17/train.npz","e28a01b0d79e4ef2fca95cbe87d01f65c5f1d20f88c973b78587e108453fd761"],["research/artifacts/ed_v1033_dec17/sign.npz","7583251a58eeebe9074915dfdb6a964fb9b9c23831e6b9d2c85c058cb521fb9d"]]:
    assert sha(P/path)==d
    files[str(P/path)]=d
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=0,solve_cap=0,updates=0,deadline_seconds=120,task="Aggregate semantic type prototypes and lowercase quantity representations solely from train tags. Fit unsigned margin on training only.")
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'])