import sys,hashlib,json,shutil,time
from pathlib import Path
from ed_memory_v576 import Watch
from owned_pre_ed_v788 import preflight
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
P=Path('.').resolve()
root=P/'research/artifacts/ed_v1119_dec17'
worker=P/'scripts/check_ed_v1119.py'
w=Watch();w.check(True)
assert worker.is_file()
assert not root.exists()and shutil.disk_usage('.').free>110*2**30
files={str(f):sha(f)for f in [worker,P/'scripts/owned_pre_ed_v788.py',P/'scripts/ed_memory_v576.py',P/'scripts/ed_memory_v512.py',P/'scripts/event_ed_v1115.py',P/'scripts/read_ed_v1102.py']}
for path,d in [["research/artifacts/ed_v1113_dec17/train.npz","879ffd112a09aefc090cdedc400b550ad3bd67b2be7a4f4c76ae6e11515ba4b5"],["research/artifacts/ed_v1113_dec17/bank.npz","829bb942a48c8c50b5bc189b88fc4ad9a67a6c33bf152d63eca32b1d176990ed"],["research/artifacts/ed_v1114_dec17/train.npz","4f8b0b2345ced54cee1673da63a59ce3879b02e28c82fc19a550fb510c2c3d78"],["research/artifacts/ed_v1093_dec17/train_tags.json","8e1a595613c7c7cdbd10c24c0136da74bc9789fdf97457e8447563471f72f76e"],["research/artifacts/ed_v1114_dec17/vocab.json","c67e364fe1a3cedf6255a27e5886db785d733710f71fc101f71963900ab39062"]]:
    assert sha(P/path)==d
    files[str(P/path)]=d
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=1,solve_cap=0,updates=0,deadline_seconds=120,task="Fix save keyword conflict from V1118 before its first output. Train-only grammar conditional class weights plus shared morphology. No evaluation data.")
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'])