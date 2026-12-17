import sys,hashlib,json,shutil,time
from pathlib import Path
from ed_memory_v576 import Watch
from owned_pre_ed_v788 import preflight
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
P=Path('.').resolve()
root=P/'research/artifacts/ed_v1045_dec17'
worker=P/'scripts/check_ed_v1045.py'
w=Watch();w.check(True)
assert worker.is_file()
assert not root.exists()and shutil.disk_usage('.').free>110*2**30
files={str(f):sha(f)for f in [worker,P/'scripts/owned_pre_ed_v788.py',P/'scripts/ed_memory_v576.py',P/'scripts/ed_memory_v512.py',P/'scripts/model_ed_v1036.py']}
for path,d in [["research/artifacts/ed_v1034_dec17/bpe.npy","8e9a7c401740955494913347546bc9a92e7b2f417b2440099e519526ba317e6d"],["research/artifacts/ed_v1044_dec17/packet.npz","07ce40c2342f37bc897912d993b1474f6c5c9678f7e9e33c2e931f6bdd253afb"],["runs/ed_v1036_dec17/cut_768.pt","bc3637117b967cd31a80f32aeb974cf8e3cf7d46cf3521261384354874eb30a6"]]:
    assert sha(P/path)==d
    files[str(P/path)]=d
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=96,solve_cap=0,updates=0,deadline_seconds=120,task="Same D and 199999-token output space. Read developmental typed event vectors only.")
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'])