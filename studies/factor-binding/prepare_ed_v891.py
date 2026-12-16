import sys,hashlib,json,shutil,time
from pathlib import Path
from ed_memory_v576 import Watch
from owned_pre_ed_v788 import preflight
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
P=Path('.').resolve()
root=P/'research/artifacts/ed_v891_dec16'
worker=P/'scripts/audit_ed_v891.py'
w=Watch();w.check(True)
assert sha(worker)=='63a81928a6f2877318ca9e669201c95a45189abdd117e68d8a0635c95dfc04a3'
assert not root.exists()and shutil.disk_usage('.').free>110*2**30
files={str(f):sha(f)for f in [worker,P/'scripts/owned_pre_ed_v788.py',P/'scripts/ed_memory_v576.py',P/'scripts/ed_memory_v512.py',P/'runs/ed_v890_dec16/result.json',P/'runs/ed_v889_dec16/result.json']}
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=400,solve_cap=0,updates=0,deadline_seconds=120,task='Training audit, independent factor realizer and post-hoc local role pairing with competing first versus recent preference, no evaluation labels.')
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'])