import sys,hashlib,json,shutil,time
from pathlib import Path
from ed_memory_v576 import Watch
from owned_pre_ed_v788 import preflight
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
P=Path('.').resolve()
root=P/'research/artifacts/ed_v1140_dec17'
worker=P/'scripts/check_ed_v1140.py'
w=Watch();w.check(True)
assert worker.is_file()
assert not root.exists() and shutil.disk_usage('.').free>110*2**30
files={str(f):sha(f)for f in [worker,P/'scripts/owned_pre_ed_v788.py',P/'scripts/ed_memory_v576.py',P/'scripts/ed_memory_v512.py',P/'scripts/pool_ed_v1139.py',P/'scripts/morph_ed_v1094.py']}
for path,d in [["research/artifacts/ed_v1113_dec17/train.npz", "879ffd112a09aefc090cdedc400b550ad3bd67b2be7a4f4c76ae6e11515ba4b5"], ["research/artifacts/ed_v1094_dec17/grammar.json", "2c3989ac1111e6ac8f223ff88f1e32212e6c42c2128a51a7dddb91a9d397a4d7"], ["research/artifacts/ed_v1113_dec17/bank.npz", "829bb942a48c8c50b5bc189b88fc4ad9a67a6c33bf152d63eca32b1d176990ed"], ["research/artifacts/ed_v1093_dec17/train_words.json", "746913f85df0b9a84d5d11f9f99d3cd85f9e895cad731dcb8f26f895d24338fb"], ["research/artifacts/ed_v1093_dec17/train_docs.json", "3c8e0bde352eb877f3f0592269db42e963eccecc18ec5dafcd1e713892b82ea1"], ["research/artifacts/ed_v1114_dec17/train.npz", "4f8b0b2345ced54cee1673da63a59ce3879b02e28c82fc19a550fb510c2c3d78"]]:
    assert sha(P/path)==d
    files[str(P/path)]=d
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=2,solve_cap=0,updates=0,deadline_seconds=120,task="Save memberships with distinct count field. Recover missing vectors on TRAIN only with 3-document minimum, check order twice.")
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'],t.get('actual',{}).get('identity_verified',False))
