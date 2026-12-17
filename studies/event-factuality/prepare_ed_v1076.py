import sys,hashlib,json,shutil,time
from pathlib import Path
from ed_memory_v576 import Watch
from owned_pre_ed_v788 import preflight
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
P=Path('.').resolve()
root=P/'research/artifacts/ed_v1076_dec17'
worker=P/'scripts/check_ed_v1076.py'
w=Watch();w.check(True)
assert worker.is_file()
assert not root.exists()and shutil.disk_usage('.').free>110*2**30
files={str(f):sha(f)for f in [worker,P/'scripts/owned_pre_ed_v788.py',P/'scripts/ed_memory_v576.py',P/'scripts/ed_memory_v512.py',P/'scripts/model_ed_v1060.py']}
for path,d in [["research/artifacts/ed_v1075_dec17/packet.npz","1272981d0c3286f078087c843940e4a79488380b20b2f02873c33695480a1377"],["research/artifacts/ed_v1034_dec17/bpe.npy","8e9a7c401740955494913347546bc9a92e7b2f417b2440099e519526ba317e6d"],["runs/ed_v1060_dec17/full_768.pt","1beadd6c806ced1d3789306778ac3246c6dc86632b66b6dd46af5f62d5878c10"]]:
    assert sha(P/path)==d
    files[str(P/path)]=d
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=96,solve_cap=0,updates=0,deadline_seconds=120,task="Independent packet-only English realization. No input words, offsets or labels accessible via data contract.")
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'])