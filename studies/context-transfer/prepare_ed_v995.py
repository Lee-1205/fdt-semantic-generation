import sys,hashlib,json,shutil,time
from pathlib import Path
from ed_memory_v576 import Watch
from owned_pre_ed_v788 import preflight
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
P=Path('.').resolve()
root=P/'research/artifacts/ed_v995_dec17'
worker=P/'scripts/check_ed_v995.py'
w=Watch();w.check(True)
assert worker.is_file()
assert not root.exists()and shutil.disk_usage('.').free>110*2**30
files={str(f):sha(f)for f in [worker,P/'scripts/owned_pre_ed_v788.py',P/'scripts/ed_memory_v576.py',P/'scripts/ed_memory_v512.py',]}
for path,d in [["research/artifacts/ed_v979_dec17/rows.npz","acc6ad560a96e3e0499133058e6e8e3096d5051b6607e20d6927cf92baefae45"],["research/artifacts/ed_v900_dec17/keys.json","92896650ed12646f8906b5e7febc3e7d8e3df868003f01d87c701c249eebc1ad"],["research/artifacts/ed_v993_dec17/lesson_inputs.json","b357f6102f8df984df704fd383b989f464082c3feb2a6c616af41b81d0ac26fc"],["research/artifacts/ed_v993_dec17/test_inputs.json","15026d708dd672c67efa269d6d5f04ab452fae9e70794f4c0b923444508a341e"]]:
    assert sha(P/path)==d
    files[str(P/path)]=d
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=0,solve_cap=0,updates=0,deadline_seconds=120,task="One deterministic TRAIN permutation of masked center positions, no access to V993 scoring labels or future reserve.")
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'])