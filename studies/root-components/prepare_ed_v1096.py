import sys,hashlib,json,shutil,time
from pathlib import Path
from ed_memory_v576 import Watch
from owned_pre_ed_v788 import preflight
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
P=Path('.').resolve()
root=P/'research/artifacts/ed_v1096_dec17'
worker=P/'scripts/check_ed_v1096.py'
w=Watch();w.check(True)
assert worker.is_file()
assert not root.exists()and shutil.disk_usage('.').free>110*2**30
files={str(f):sha(f)for f in [worker,P/'scripts/owned_pre_ed_v788.py',P/'scripts/ed_memory_v576.py',P/'scripts/ed_memory_v512.py',P/'scripts/components_ed_v1096.py']}
for path,d in [["research/artifacts/ed_v1092_dec17/shared.npz","b9162a143f7afce3ad59400533f0064c6cd333c7d1dde6f9a543aaf54ecb2eb8"],["research/artifacts/ed_v1094_dec17/roots.json","a26b425e9bf77fd43e827f320b8cf34abafa83749220143aa72b610ea4c81bf9"],["research/artifacts/ed_v900_dec17/keys.json","92896650ed12646f8906b5e7febc3e7d8e3df868003f01d87c701c249eebc1ad"],["research/artifacts/ed_v981_dec17/memory95.npz","9fc855aab3879183560ed66b5969424d1d7b3912bec0e48412be4b70f9167357"]]:
    assert sha(P/path)==d
    files[str(P/path)]=d
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=0,solve_cap=0,updates=0,deadline_seconds=120,task="General input dimension, jointly fit 192 values per root, 1024 shared anchors. 8 dictionary steps. No labels.")
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'])