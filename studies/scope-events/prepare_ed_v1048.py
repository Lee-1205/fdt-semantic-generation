import sys,hashlib,json,shutil,time
from pathlib import Path
from ed_memory_v576 import Watch
from owned_pre_ed_v788 import preflight
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
P=Path('.').resolve()
root=P/'research/artifacts/ed_v1048_dec17'
worker=P/'scripts/check_ed_v1048.py'
w=Watch();w.check(True)
assert worker.is_file()
assert not root.exists()and shutil.disk_usage('.').free>110*2**30
files={str(f):sha(f)for f in [worker,P/'scripts/owned_pre_ed_v788.py',P/'scripts/ed_memory_v576.py',P/'scripts/ed_memory_v512.py',P/'scripts/model_ed_v1036.py']}
for path,d in [["research/artifacts/ed_v1034_dec17/bpe.npy","8e9a7c401740955494913347546bc9a92e7b2f417b2440099e519526ba317e6d"],["research/artifacts/ed_v1047_dec17/packet.npz","7ead39b3e0472705accb0f3bad8f3378587fc1ecaff2c26298b78fc0d494bdef"],["runs/ed_v1036_dec17/cut_768.pt","bc3637117b967cd31a80f32aeb974cf8e3cf7d46cf3521261384354874eb30a6"]]:
    assert sha(P/path)==d
    files[str(P/path)]=d
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=96,solve_cap=0,updates=0,deadline_seconds=120,task="Independent D on new structured event packets only. No source text, dictionary of answers or evaluation targets.")
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'])