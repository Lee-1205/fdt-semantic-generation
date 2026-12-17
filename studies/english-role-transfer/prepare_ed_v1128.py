import sys,hashlib,json,shutil,time
from pathlib import Path
from ed_memory_v576 import Watch
from owned_pre_ed_v788 import preflight
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
P=Path('.').resolve()
root=P/'research/artifacts/ed_v1128_dec17'
worker=P/'scripts/check_ed_v1128.py'
w=Watch();w.check(True)
assert worker.is_file()
assert not root.exists()and shutil.disk_usage('.').free>110*2**30
files={str(f):sha(f)for f in [worker,P/'scripts/owned_pre_ed_v788.py',P/'scripts/ed_memory_v576.py',P/'scripts/ed_memory_v512.py',P/'scripts/event_ed_v1115.py',P/'scripts/order_ed_v1125.py',P/'scripts/read_ed_v1102.py']}
for path,d in [["research/artifacts/ed_v1125_dec17/weights.npz","f0bc4a8f2005f8d279632119872b07d0719928f859b1ae4061d676d1464d7422"],["research/artifacts/ed_v1113_dec17/train.npz","879ffd112a09aefc090cdedc400b550ad3bd67b2be7a4f4c76ae6e11515ba4b5"],["research/artifacts/ed_v1113_dec17/bank.npz","829bb942a48c8c50b5bc189b88fc4ad9a67a6c33bf152d63eca32b1d176990ed"],["research/artifacts/ed_v1114_dec17/train.npz","4f8b0b2345ced54cee1673da63a59ce3879b02e28c82fc19a550fb510c2c3d78"],["research/artifacts/ed_v1093_dec17/train_docs.json","3c8e0bde352eb877f3f0592269db42e963eccecc18ec5dafcd1e713892b82ea1"]]:
    assert sha(P/path)==d
    files[str(P/path)]=d
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=8,solve_cap=5,updates=0,deadline_seconds=120,task="One new route threshold by five TRAIN document folds, frozen order and role models. No refit of feature bank. One state, one center feature pass, five fold scores, full train audit.")
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'])